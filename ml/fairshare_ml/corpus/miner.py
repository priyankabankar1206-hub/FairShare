"""
Corpus miner (section 5.6): find real open-source repositories with a small team and a permissive
licence, check them locally, and record the result.

Rules for a repository to be accepted (all numbers are settings of MinerConfig):
  * licence on the permissive list (GitHub's detection) AND a licence file in the repository root
  * 100 to 3000 commits (merges and bot commits not counted)
  * 3 to 8 contributors: people (merged by name or e-mail, bots left out) with at least 3 commits
  * no single person wrote more than 85% of the commits (it must look like a team)
  * at least 10 Python, Java, JavaScript or TypeScript files; not a fork, not archived

Two phases keep it cheap:
  screen  - a 'blobless' bare clone (commit history only, no file contents) is enough to count commits,
            people and files; it is deleted right after. Every decision goes to mining_log.jsonl.
  clone   - only accepted repositories are cloned in full, pinned to the commit that was screened.

    from fairshare_ml.corpus.miner import mine, clone_accepted
    mine("data/corpus_repos", target=120)               # set GITHUB_TOKEN for 5000 instead of 60 requests an hour
    clone_accepted("data/corpus_repos", "data/mined")

Outputs in the folder: mining_log.jsonl (every candidate, accepted or not, with the reason) and
corpus_repos.csv (the accepted ones: the plan's corpus_repos table). Both are appended to / rebuilt
from the log, so an interrupted run continues where it stopped. Kept apart from student data.
"""
import csv
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from fairshare_ml.fsutil import remove_tree

PERMISSIVE = ("mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "0bsd")
SUPPORTED_SUFFIXES = (".py", ".java", ".js", ".jsx", ".ts", ".tsx", ".mjs")
LANGUAGES = ("python", "java", "javascript", "typescript")
BOT = re.compile(r"\[bot\]|\bbot\b|dependabot|renovate|greenkeeper|github-actions|pre-commit-ci|snyk", re.I)
SHARED_EMAIL_NAMES = 3   # an e-mail used under this many different names is not treated as one person
LICENCE_FILE = re.compile(r"^(licen[cs]e|copying|unlicense)([.\-_].*)?$", re.I)
CORPUS_COLUMNS = ["id", "full_name", "licence", "commit_count", "contributors", "collected_at", "head_sha", "clone_url",
                  "size_kb", "stars", "language", "top_share", "supported_files", "first_commit", "last_commit", "licence_file", "merge_commits"]


@dataclass
class MinerConfig:
    """What a repository must look like (see the module docstring)."""

    min_commits: int = 100
    max_commits: int = 3000
    min_contributors: int = 3
    max_contributors: int = 8
    min_contributor_commits: int = 3
    max_top_share: float = 0.85
    min_supported_files: int = 10
    licences: tuple = PERMISSIVE
    clone_timeout: int = 180


@dataclass
class Candidate:
    """A repository found by a search."""

    full_name: str
    clone_url: str
    licence: str = ""        # lower-case SPDX id as reported by the search ('mit')
    size_kb: int = 0
    stars: int = 0
    language: str = ""
    default_branch: str = "main"
    fork: bool = False
    archived: bool = False


@dataclass
class Screening:
    """The measurements and the decision for one candidate."""

    full_name: str
    accepted: bool
    reasons: list = field(default_factory=list)   # why it was rejected (empty if accepted)
    metrics: dict = field(default_factory=dict)


class RateLimited(Exception):
    """GitHub asked us to wait; .wait is the number of seconds."""

    def __init__(self, wait: float):
        super().__init__(f"rate limited for {wait:.0f} seconds")
        self.wait = wait


# ----------------------------------------------------------------------------------- GitHub search

def github_search(query: str, page: int = 1, per_page: int = 100, token: str | None = None, sort: str = "updated") -> list[Candidate]:
    """
    One page of GitHub repository search results (needs internet). Raises RateLimited when GitHub
    says to wait, urllib.error.HTTPError for other problems.
    """
    url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
        {"q": query, "sort": sort, "order": "desc", "per_page": per_page, "page": page})
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "fairshare-corpus-miner"}
    token = token or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
            items = json.load(response).get("items", [])
    except urllib.error.HTTPError as error:
        if error.code in (403, 429):
            reset = error.headers.get("x-ratelimit-reset")
            wait = error.headers.get("retry-after") or (max(float(reset) - time.time(), 1) if reset else 60)
            raise RateLimited(float(wait)) from error
        raise
    return [
        Candidate(i["full_name"], i["clone_url"], ((i.get("license") or {}).get("spdx_id") or "").lower(), i.get("size", 0),
                  i.get("stargazers_count", 0), (i.get("language") or "").lower(), i.get("default_branch", "main"),
                  bool(i.get("fork")), bool(i.get("archived")))
        for i in items
    ]


def default_queries(licences=PERMISSIVE, languages=LANGUAGES) -> list[str]:
    """Search queries covering every licence x language x repository-size band (small repositories first)."""
    bands = ["size:300..3000", "size:3000..15000", "size:15000..60000"]
    return [f"language:{lang} license:{lic} {band} stars:5..3000 fork:false archived:false"
            for band in bands for lang in languages for lic in licences]


# ----------------------------------------------------------------------------------- local checks

def _why(error) -> str:
    """The last line of what git said, for messages."""
    text = (getattr(error, "stderr", None) or "").strip()
    return text.splitlines()[-1][:200] if text else "no message"


def _git(*args, cwd=None, timeout=300) -> str:
    # errors="replace": old repositories hold author names in other encodings, which must not stop the run
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, encoding="utf-8", errors="replace", check=True,
                          timeout=timeout, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}).stdout


def merge_people(pairs: list[tuple[str, str]]) -> list[Counter]:
    """
    Group commit authors into people. pairs: [(name, email)] one per commit. Two entries with the same
    lower-case name, or the same e-mail, are one person. Bots are dropped. Returns one Counter of names
    per person (commit counts), biggest person first.
    """
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kept = [(n.strip(), e.strip().lower()) for n, e in pairs if not BOT.search(f"{n} {e}") and (n.strip() or e.strip())]
    names_of: dict[str, set] = {}
    for name, email in kept:
        if name and email:
            names_of.setdefault(email, set()).add(name.lower())
    shared = {e for e, names in names_of.items() if len(names) >= SHARED_EMAIL_NAMES}   # 'none@none', 'root@localhost' ...
    for name, email in kept:
        if name and email and email not in shared:
            parent[find("n:" + name.lower())] = find("e:" + email)
    people: dict[str, Counter] = {}
    for name, email in kept:
        key = find("n:" + name.lower()) if name else find("e:" + email)
        people.setdefault(key, Counter())[name or email] += 1
    return sorted(people.values(), key=lambda c: -sum(c.values()))


def screen_repo(candidate: Candidate, config: MinerConfig = MinerConfig(), workdir=None, at: str | None = None) -> Screening:
    """
    Measure one candidate with a blobless bare clone (deleted afterwards) and decide.

    at - a commit to measure instead of the latest one (used to re-measure a pinned snapshot)
    metrics: commit_count, contributors, top_share, supported_files, head_sha, first_commit, last_commit,
    licence_file, merge_commits (merge commits in the history; many of them means a pull-request-merge
    workflow, where most work sits off the main line, which the gaming transforms do not follow).
    Never raises for a bad repository: a clone that fails or times out is a rejection.
    """
    reasons: list[str] = []
    if candidate.fork:
        reasons.append("fork")
    if candidate.archived:
        reasons.append("archived")
    if candidate.licence not in config.licences:
        reasons.append(f"licence {candidate.licence or 'none'} is not on the permissive list")
    if reasons:
        return Screening(candidate.full_name, False, reasons)

    tmp = tempfile.mkdtemp(prefix="screen_", dir=workdir)
    try:
        bare = str(Path(tmp) / "r.git")
        try:
            _git("-c", "protocol.file.allow=always", "clone", "--bare", "--filter=blob:none", "--no-tags", "-q",
                 candidate.clone_url, bare, timeout=config.clone_timeout)
            ref = at or "HEAD"
            head = _git("-C", bare, "rev-parse", ref).strip()
            log = _git("-C", bare, "log", "--no-merges", "--format=%an%x00%ae%x00%at", ref, timeout=config.clone_timeout)
            names = _git("-C", bare, "ls-tree", "--name-only", ref).split("\n")
            files = _git("-C", bare, "ls-tree", "-r", "--name-only", ref, timeout=config.clone_timeout).split("\n")
            merges = int(_git("-C", bare, "rev-list", "--merges", "--count", ref).strip())
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            return Screening(candidate.full_name, False, [f"clone or read failed: {type(error).__name__}: {_why(error)}"])

        rows = [line.split("\x00") for line in log.split("\n") if line.count("\x00") == 2]
        people = merge_people([(r[0], r[1]) for r in rows])
        counts = [sum(p.values()) for p in people]
        total = sum(counts)
        contributors = sum(1 for c in counts if c >= config.min_contributor_commits)
        top_share = counts[0] / total if total else 1.0
        times = sorted(int(r[2]) for r in rows)
        licence_file = next((n for n in names if LICENCE_FILE.match(n)), "")
        supported = sum(1 for f in files if f.lower().endswith(SUPPORTED_SUFFIXES))
        metrics = {"commit_count": total, "contributors": contributors, "top_share": round(top_share, 3),
                   "supported_files": supported, "head_sha": head, "licence_file": licence_file, "merge_commits": merges,
                   "first_commit": datetime.fromtimestamp(times[0], timezone.utc).date().isoformat() if times else "",
                   "last_commit": datetime.fromtimestamp(times[-1], timezone.utc).date().isoformat() if times else ""}
        if not licence_file:
            reasons.append("no licence file in the repository root")
        if not config.min_commits <= total <= config.max_commits:
            reasons.append(f"{total} commits (need {config.min_commits}-{config.max_commits})")
        if not config.min_contributors <= contributors <= config.max_contributors:
            reasons.append(f"{contributors} contributors (need {config.min_contributors}-{config.max_contributors})")
        if top_share > config.max_top_share:
            reasons.append(f"one person wrote {top_share:.0%} of the commits")
        if supported < config.min_supported_files:
            reasons.append(f"only {supported} Python/Java/JS/TS files")
        return Screening(candidate.full_name, not reasons, reasons, metrics)
    finally:
        remove_tree(tmp)


# --------------------------------------------------------------------------------------- the table

def read_log(out_dir) -> list[dict]:
    """Every decision recorded so far, oldest first."""
    path = Path(out_dir) / "mining_log.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def write_corpus_table(out_dir) -> list[dict]:
    """Rebuild corpus_repos.csv from the accepted entries of the log; returns its rows."""
    rows = []
    for entry in read_log(out_dir):
        if entry["accepted"]:
            c, m = entry["candidate"], entry["metrics"]
            rows.append({"id": len(rows) + 1, "full_name": c["full_name"], "licence": c["licence"], "commit_count": m["commit_count"],
                         "contributors": m["contributors"], "collected_at": entry["time"], "head_sha": m["head_sha"],
                         "clone_url": c["clone_url"], "size_kb": c["size_kb"], "stars": c["stars"], "language": c["language"],
                         "top_share": m["top_share"], "supported_files": m["supported_files"], "first_commit": m["first_commit"],
                         "last_commit": m["last_commit"], "licence_file": m["licence_file"], "merge_commits": m.get("merge_commits", "")})
    with (Path(out_dir) / "corpus_repos.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CORPUS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def read_corpus(out_dir) -> list[dict]:
    """The accepted repositories (rows of corpus_repos.csv, numbers converted)."""
    with (Path(out_dir) / "corpus_repos.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("id", "commit_count", "contributors", "size_kb", "stars", "supported_files"):
            row[key] = int(row[key])
        row["top_share"] = float(row["top_share"])
        row["merge_commits"] = int(row["merge_commits"]) if row.get("merge_commits", "") != "" else None
    return rows


def refresh_metrics(out_dir, config: MinerConfig = MinerConfig(), workers: int = 8, log=print) -> int:
    """
    Fill in metrics that older log entries lack (merge_commits): every accepted entry without them is
    measured again at its pinned head_sha. Rewrites mining_log.jsonl and corpus_repos.csv.
    Returns how many entries were updated.
    """
    out = Path(out_dir)
    entries = read_log(out)
    todo = [e for e in entries if e["accepted"] and "merge_commits" not in e["metrics"]]

    def measure(entry):
        return screen_repo(Candidate(**entry["candidate"]), config, at=entry["metrics"]["head_sha"])

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(measure, todo))
    for entry, result in zip(todo, results):
        if "merge_commits" in result.metrics:
            entry["metrics"]["merge_commits"] = result.metrics["merge_commits"]
        else:
            entry["refresh_error"] = result.reasons
            log(f"could not re-measure {entry['candidate']['full_name']}: {result.reasons}")
    temp = out / "mining_log.jsonl.tmp"
    temp.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    temp.replace(out / "mining_log.jsonl")
    write_corpus_table(out)
    return sum(1 for e in todo if "merge_commits" in e["metrics"])


# ------------------------------------------------------------------------------------------ mining

def mine(out_dir, target: int = 120, queries=None, config: MinerConfig = MinerConfig(), token=None, workers: int = 6,
         search=github_search, pages: int = 3, max_wait: float = 120, pause: float = 7.0, log=print) -> list[dict]:
    """
    Search, screen and record until `target` repositories are accepted (or the queries run out).

    queries  - GitHub search queries (default: default_queries())
    search   - function (query, page, token=...) -> [Candidate]; replace it to test without internet
    pages    - result pages (100 each) read per query
    max_wait - when GitHub asks to wait longer than this many seconds, stop (the run can be restarted later)
    pause    - seconds between search calls (the search API allows 10 a minute without a token)
    Already-screened repositories are skipped, so the same call can be repeated. Returns the corpus rows.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done = {e["candidate"]["full_name"] for e in read_log(out)}
    accepted = sum(1 for e in read_log(out) if e["accepted"])
    log_file = out / "mining_log.jsonl"

    for query in queries or default_queries(config.licences):
        for page in range(1, pages + 1):
            if accepted >= target:
                return write_corpus_table(out)
            try:
                found = search(query, page, token=token)
            except RateLimited as limit:
                if limit.wait > max_wait:
                    log(f"stopping: GitHub asks to wait {limit.wait:.0f}s; run again later")
                    return write_corpus_table(out)
                time.sleep(limit.wait + 1)
                found = search(query, page, token=token)
            fresh = [c for c in dict((c.full_name, c) for c in found).values() if c.full_name not in done]
            if not found:
                break
            with ThreadPoolExecutor(workers) as pool:
                results = list(pool.map(lambda c: screen_repo(c, config), fresh))
            with log_file.open("a", encoding="utf-8") as handle:
                for candidate, result in zip(fresh, results):
                    handle.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "query": query,
                                             "candidate": asdict(candidate), "accepted": result.accepted,
                                             "reasons": result.reasons, "metrics": result.metrics}) + "\n")
                    done.add(candidate.full_name)
                    accepted += result.accepted
            log(f"{query[:60]}... page {page}: screened {len(fresh)}, accepted so far {accepted}")
            time.sleep(pause)
    return write_corpus_table(out)


def clone_accepted(out_dir, dest, workers: int = 4, log=print, only: set | None = None) -> list[Path]:
    """
    Full clones of every accepted repository in <dest>/<owner>__<name>, checked out at the screened
    commit (head_sha). Existing complete clones are kept. Returns the folders.
    only: full names ("owner/name") to clone; None clones everything.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    def one(row):
        folder = dest / row["full_name"].replace("/", "__")
        if (folder / ".git").exists():
            return folder
        if folder.exists():
            remove_tree(folder)
        try:
            # autocrlf=false keeps the files byte for byte (Windows would otherwise rewrite line endings, and git
            # then refuses to switch to the pinned commit); -f because nothing here is worth keeping
            _git("-c", "protocol.file.allow=always", "-c", "core.autocrlf=false", "clone", "-q", "--no-tags", row["clone_url"], str(folder), timeout=1800)
            _git("-C", str(folder), "-c", "core.autocrlf=false", "checkout", "-q", "-f", "--detach", row["head_sha"])
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            log(f"could not clone {row['full_name']}: {type(error).__name__}: {_why(error)}")
            remove_tree(folder)
            return None
        return folder

    with ThreadPoolExecutor(workers) as pool:
        return [f for f in pool.map(one, [r for r in read_corpus(out_dir) if only is None or r["full_name"] in only]) if f]
