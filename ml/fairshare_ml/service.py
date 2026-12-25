"""
The functions the backend calls (one import, stable signatures). Everything else in the package is internal.

    from fairshare_ml import service

    service.analyze(request)                       # POST /teams/{id}/sync  ->  scores JSON (see contract.py)
    service.analyze_weekly(request)                # GET  /teams/{id}/scores?week=
    service.evidence_for(request, "m_1")           # GET  /teams/{id}/members/{mid}/evidence
    service.early_warnings(request)                # GET  /teams/{id}/warnings
    service.gaming_demo(request, "T3", "m_1")      # POST /demo/gaming
    service.cache_key(request)                     # 'cache results per team and last commit'
    service.model_info()                           # what is running: Lite, or which trained model
    service.model_card()                           # the 'how scores are made and their limits' page

Which model runs: if a trained FairShare-Net folder is given (model_dir=..., or the environment variable
FAIRSHARE_MODEL_DIR) it is used; otherwise FairShare-Lite. If the folder is given but cannot be used (missing,
broken, needs an encoder that was not supplied) the result falls back to Lite and carries the warning
'model_unavailable', unless strict=True, which raises instead. The JSON shape is the same either way; only
model_version differs ('lite-0.1', 'lite-0.2', or the trained model's version such as 'net-0.1').

Requests are the dicts of contract.AnalyzeRequest. Errors: ValueError for a bad request or an impossible
operation (message is safe to show), FileNotFoundError / NotADirectoryError for a bad repo_path.
The analysis of a large repository takes minutes: run it in a background job and pass progress=... to feed a
job-progress endpoint. The package needs the `git` program (version 2.23 or newer) on the machine.
"""
import hashlib
import json
import os
import subprocess
import tempfile
from datetime import timedelta
from pathlib import Path

from fairshare_ml.benchmark.gaming import TRANSFORM_INFO, TransformNotApplicable, apply_transform, find_person, load_history
from fairshare_ml.cleaning.read_commits import read_commits
from fairshare_ml.early_warning.alerts import load_forecaster, person_warnings, team_forecast
from fairshare_ml.early_warning.snapshots import _reviews_until, iter_weekly_checkouts, replay_weekly
from fairshare_ml.explain.evidence import repository_evidence
from fairshare_ml.fsutil import remove_tree
from fairshare_ml.inference import FACETS, _check_request, analyze_repository, gini_coefficient, imbalance_label
from fairshare_ml.scoring.lite import MODEL_VERSION, MODEL_VERSION_REVIEWS

_MODELS: dict = {}   # loaded models, one per (folder, file time): loading takes seconds, scoring milliseconds

GAMING_MOVES = [
    {"id": name, "name": text, "languages": "python" if name in ("T2", "T3", "T4", "T5", "T8") else "any",
     "needs": "black" if name == "T2" else None}
    for name, text in TRANSFORM_INFO.items()
]


def _tick(progress, stage, fraction):
    if progress:
        progress(stage, fraction)


# --------------------------------------------------------------------------------------- the model

def _model_dir(model_dir):
    return model_dir or os.environ.get("FAIRSHARE_MODEL_DIR") or None


def _load(model_dir):
    """(model, config dict) for a trained-model folder, cached. Needs torch and torch_geometric."""
    folder = Path(model_dir)
    weights = folder / "model.pt"
    key = (str(folder.resolve()), weights.stat().st_mtime_ns if weights.exists() else None)
    if key not in _MODELS:
        from fairshare_ml.scoring.net import load_model
        _MODELS.clear()
        _MODELS[key] = (load_model(folder), json.loads((folder / "config.json").read_text(encoding="utf-8")))
    return _MODELS[key]


def model_info(model_dir=None) -> dict:
    """
    What would run now: {"kind": "net" | "lite", "model_version", "available": bool, "problem": text or None, ...}.
    For a trained model the saved settings (model type, semantic_dim, training corpus, validation numbers) are included.
    """
    folder = _model_dir(model_dir)
    lite = {"kind": "lite", "model_version": f"{MODEL_VERSION} / {MODEL_VERSION_REVIEWS} (with reviews)", "available": True, "problem": None}
    if not folder:
        return lite
    try:
        _, config = _load(folder)
    except Exception as error:
        return {**lite, "requested_model_dir": str(folder), "problem": f"{type(error).__name__}: {error}"}
    net = config.get("net", {})
    return {"kind": "net", "model_version": config.get("model_version", "net"), "available": True, "problem": None,
            "model_type": config.get("model_type", "hgt"), "semantic_dim": net.get("semantic_dim", 0),
            "n_train": config.get("n_train"), "n_val": config.get("n_val"), "corpus": config.get("corpus"), "model_dir": str(folder),
            "n_train_mined": config.get("n_train_mined", 0),
            "n_real_teams": config.get("n_real_teams", 0)}


def model_card(model_dir=None) -> dict:
    """The model-card content for the running model (see model_card.py)."""
    from fairshare_ml.model_card import build_model_card
    return build_model_card(model_info(model_dir))


# ------------------------------------------------------------------------------------------ scoring

def analyze(request: dict, model_dir=None, progress=None, encoder=None, data_dir="data", strict=False, as_of=None) -> dict:
    """
    Score a team. Returns the response of contract.AnalyzeResponse.

    model_dir - folder of a trained model (default: env FAIRSHARE_MODEL_DIR, else FairShare-Lite)
    progress  - function (stage, fraction) for a job-progress endpoint
    encoder   - encoder spec ('hf:microsoft/unixcoder-base') when the model uses code-change vectors
    data_dir  - where those vectors are cached (<data_dir>/<team_id>/features)
    strict    - raise instead of falling back to Lite when the trained model cannot be used
    as_of     - datetime: ignore reviews, pull requests and issues after it (used by analyze_weekly)

    The trained model replaces the shares and facets; flags, evidence, warnings and as_of come from the same
    cleaning pipeline as Lite, so they are always present.
    """
    folder = _model_dir(model_dir)
    if not folder:
        return analyze_repository(request, progress)
    try:
        model, config = _load(folder)
        need = config.get("net", {}).get("semantic_dim", 0)
        if need and not encoder:
            raise ValueError(f"the model uses {need}-number code-change vectors: pass encoder=...")
    except Exception as error:
        if strict:
            raise
        result = analyze_repository(request, progress)
        result["warnings"].append("model_unavailable")
        return result

    base = analyze_repository(request, (lambda stage, f: _tick(progress, stage, f * 0.6)))
    if "insufficient_data" in base["warnings"]:
        _tick(progress, "done", 1.0)
        return base
    from fairshare_ml.graph.graph_builder import build_graph
    from fairshare_ml.scoring.net import score_graph

    _tick(progress, "graph", 0.65)
    embeddings = None
    if need:
        from fairshare_ml.encoder.embeddings import embed_for_request, make_encoder
        embeddings = embed_for_request(request, make_encoder(encoder), data_dir)
    graph = build_graph(request, embeddings=embeddings, as_of=as_of)
    _tick(progress, "model", 0.9)
    scores = score_graph(model, graph)
    by_id = {m: i for i, m in enumerate(scores["member_ids"])}
    for report in base["members"]:
        i = by_id[report["member_id"]]
        report["share"] = float(scores["share"][i])
        report["facets"] = {name: float(scores["facet_share"][name][i]) for name in FACETS}
    gini = gini_coefficient([m["share"] for m in base["members"]])
    base["imbalance"] = {"gini": gini, "label": imbalance_label(gini)}
    base["model_version"] = config.get("model_version", "net")
    _tick(progress, "done", 1.0)
    return base


def analyze_weekly(request: dict, model_dir=None, progress=None, encoder=None, data_dir="data") -> list[dict]:
    """
    The scores as they stood at the end of each week of the project: a list of analyze() results, each with
    'week' (1 = the first 7 days). Every week is analysed on a checkout of the history up to that week and with
    only the reviews / pull requests that had happened by then, so nothing from the future leaks in.
    This runs analyze() once per week: run it as a background job and cache it (see cache_key).
    """
    _check_request(request)
    commits = read_commits(request["repo_path"])
    if not commits:
        return []
    start, results = commits[0]["author_date"], []
    for week, done, clone in iter_weekly_checkouts(request["repo_path"]):
        moment = start + timedelta(days=7 * week)
        weekly = {**request, "repo_path": clone, **_reviews_until(request, moment)}
        result = analyze(weekly, model_dir, None, encoder, data_dir, as_of=moment)
        result["week"] = week
        results.append(result)
        _tick(progress, f"week_{week}", len(results) / max(week, len(results) + 1))
    _tick(progress, "done", 1.0)
    return results


def evidence_for(request: dict, member_id: str, max_items: int = 5, reword=None, model_dir=None,
                 method: str = "attention", encoder=None, data_dir="data", strict=False) -> dict:
    """
    The 'why this score' list for one member: {"member_id", "score_source", "items": [...], "subgraph": {...}}.
    Items have type, text (a plain sentence built from the facts), facts, importance and rank. `reword` may be a
    function text -> text (a language model); a sentence with any number not in its facts is rejected.

    Without a trained model the ranking uses FairShare-Lite points (score_source "lite_points").
    With one (model_dir or FAIRSHARE_MODEL_DIR) it uses `method` "attention" or "explainer"
    (score_source "model", plus "method"), and reviews can appear. If the model cannot be used the Lite
    ranking is returned, unless strict=True. encoder and data_dir are as in analyze().
    """
    _check_request(request)
    if member_id not in {m["member_id"] for m in request["members"]}:
        raise ValueError(f"unknown member_id: {member_id}")
    folder = _model_dir(model_dir)
    if folder:
        try:
            return _model_evidence(request, member_id, folder, method, max_items, reword, encoder, data_dir)
        except Exception:
            if strict:
                raise
    return repository_evidence(request, max_items=max_items, reword=reword)[member_id]


def _model_evidence(request, member_id, folder, method, max_items, reword, encoder, data_dir) -> dict:
    from fairshare_ml.explain.model_importance import model_importance
    from fairshare_ml.graph.graph_builder import build_graph

    model, config = _load(folder)
    embeddings = None
    if config.get("net", {}).get("semantic_dim", 0):
        if not encoder:
            raise ValueError("the model uses code-change vectors: pass encoder=...")
        from fairshare_ml.encoder.embeddings import embed_for_request, make_encoder
        embeddings = embed_for_request(request, make_encoder(encoder), data_dir)
    importance = model_importance(model, build_graph(request, embeddings=embeddings), member_id, method)

    mine: dict = {}  # pull request -> the member's review of it (comments added up, last state)
    for review in request.get("reviews") or []:
        key = f"pr:{review['pr']}"
        if review["reviewer"] == member_id and key in importance:
            item = mine.setdefault(key, {"pr": review["pr"], "comments": 0, "author": review["author"],
                                         "importance": importance[key]})
            item["comments"] += review["comments"]
            item["state"] = str(review["state"]).lower()
    result = repository_evidence(request, importance=importance, reviews={member_id: list(mine.values())},
                                 reword=reword, max_items=max_items)[member_id]
    result["method"] = method
    return result


# ---------------------------------------------------------------------------------------- the demo

def gaming_demo(request: dict, move: str, member_id: str, seed: int = 0, model_dir=None, **options) -> dict:
    """
    'Apply a gaming move to a sample repository and show the score staying put' (POST /demo/gaming).

    move      - one of GAMING_MOVES' ids ('T1'..'T8')
    member_id - who plays the move (must have commits on the main line of history)
    Returns {"move", "name", "member_id", "before", "after", "share_change": {member_id: after - before}}.
    ValueError if the move cannot be applied to that member in this repository (the message says why).
    """
    _check_request(request)
    if move not in TRANSFORM_INFO:
        raise ValueError(f"unknown move {move!r}; choose from {sorted(TRANSFORM_INFO)}")
    member = next((m for m in request["members"] if m["member_id"] == member_id), None)
    if member is None:
        raise ValueError(f"unknown member_id: {member_id}")
    authors = {r.author_email.strip().lower() for r in load_history(request["repo_path"])}
    email = next((e for e in member["emails"] if e.strip().lower() in authors), None)
    if email is None:
        raise ValueError(f"{member_id} has no commit on the main line of this repository")
    tmp = tempfile.mkdtemp(prefix="fairshare_demo_")
    try:
        try:
            gamed = apply_transform(request["repo_path"], Path(tmp) / "gamed", move, email.strip().lower(), seed=seed, **options)
        except TransformNotApplicable as error:
            raise ValueError(f"{TRANSFORM_INFO[move]} cannot change anything here: {error}") from error
        except ImportError as error:
            raise ValueError(str(error)) from error
        before = analyze(request, model_dir)
        after = analyze({**request, "repo_path": str(gamed)}, model_dir)
    finally:
        remove_tree(tmp)
    change = {b["member_id"]: a["share"] - b["share"] for b, a in zip(before["members"], after["members"])}
    return {"move": move, "name": TRANSFORM_INFO[move], "member_id": member_id, "before": before, "after": after, "share_change": change}


# ---------------------------------------------------------------------------------- early warning

def early_warnings(request: dict, forecaster_path=None, progress=None) -> dict:
    """
    Warnings about where the project is heading (GET /teams/{id}/warnings). Uses FairShare-Lite week by
    week, so run it as a background job and cache it (see cache_key).

    Returns {"team_id", "as_of", "weeks", "forecast": see alerts.team_forecast or None,
             "members": [{"member_id", "warnings": [{"type", "text", "facts"}]}], "warnings": [...]}.
    forecast is None, and members is empty, when there is too little history ("insufficient_data").
    forecaster_path (default: env FAIRSHARE_FORECASTER) is a learned model saved as JSON; without one,
    or if it cannot be read ("forecaster_unavailable"), the simple imbalance rule is used.
    None of the thresholds has been validated on real teams.
    """
    _check_request(request)
    _tick(progress, "weeks", 0.0)
    snapshots = replay_weekly(request)
    result = {"team_id": request["team_id"], "as_of": snapshots[-1]["as_of"] if snapshots else None,
              "weeks": len(snapshots), "forecast": None, "members": [], "warnings": []}
    if not snapshots or "insufficient_data" in snapshots[-1]["warnings"]:
        result["warnings"].append("insufficient_data")
        _tick(progress, "done", 1.0)
        return result
    result["warnings"] += snapshots[-1]["warnings"]

    forecaster = None
    path = forecaster_path or os.environ.get("FAIRSHARE_FORECASTER")
    if path:
        try:
            forecaster = load_forecaster(path)
        except (OSError, ValueError, KeyError):
            result["warnings"].append("forecaster_unavailable")

    owner = {e.strip().lower(): m["member_id"] for m in request["members"] for e in m["emails"]}
    commits = read_commits(request["repo_path"])
    last: dict = {}
    for commit in commits:
        member = owner.get(commit["author_email"].strip().lower())
        if member is not None:
            last[member] = max(commit["author_date"], last.get(member, commit["author_date"]))
    result["members"] = person_warnings(snapshots, last, max(c["author_date"] for c in commits))
    result["forecast"] = team_forecast(snapshots, forecaster)
    _tick(progress, "done", 1.0)
    return result


# ----------------------------------------------------------------------------------------- caching

def cache_key(request: dict, model_dir=None) -> str:
    """
    A text key that changes when the result could change: the last commit, the team's members and e-mails, the
    reviews / pull requests / issues sent, and which model would run. Same key = the saved result is still valid.
    """
    _check_request(request)
    head = subprocess.run(["git", "-C", request["repo_path"], "rev-parse", "--verify", "-q", "HEAD"], capture_output=True, text=True).stdout.strip() or "empty"
    info = model_info(model_dir)
    model = info["model_version"] if info["kind"] == "net" and info["available"] else "lite"
    members = sorted((m["member_id"], sorted(e.strip().lower() for e in m["emails"])) for m in request["members"])
    extra = {k: request.get(k) for k in ("reviews", "pull_requests", "issues")}
    blob = json.dumps({"head": head, "members": members, "extra": extra, "model": model}, sort_keys=True, default=str)
    return f"{request['team_id']}:{head[:12]}:{hashlib.sha256(blob.encode()).hexdigest()[:16]}"
