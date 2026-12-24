# FairShare ML: integration guide (v0.3.0)

For the backend team. The ML package scores a team's repository and returns JSON. You only need two imports:
`fairshare_ml.service` (the functions to call) and `fairshare_ml.contract` (Pydantic models of the input and output).

## 1. Status in one paragraph
**Ready now:** FairShare-Lite (rule-based, `model_version` `lite-0.1`, or `lite-0.2` when `reviews` are sent). It is tested, fast, and returns the
final JSON contract. **Coming:** the trained model (FairShare-Net) is still being trained. When it is ready you only set one environment
variable (`FAIRSHARE_MODEL_DIR`); the JSON shape does not change, only `model_version`. Build against Lite today.

## 2. Install
```
pip install ./ml            # or: pip install -r requirements.txt
```
System: **Python 3.11+**, the **`git` program 2.23+** on the machine (in Docker: `apt-get install git`). No internet access is needed.
Optional, only when a trained model is used: `pip install "./ml[net]"` (adds torch and torch_geometric).

## 3. Which function for which endpoint
| Backend endpoint | Call | Notes |
|---|---|---|
| `POST /teams/{id}/sync` (scoring step) | `service.analyze(request, progress=...)` | minutes for big repos: run as a background job |
| `GET /jobs/{id}` progress | the `progress(stage, fraction)` callback | stages: reading_history, cleaning_and_features, scoring, (graph, model), done |
| `GET /teams/{id}/scores?week=` | `service.analyze_weekly(request)` | one result per week with `week`; cache it |
| `GET .../members/{mid}/evidence` | `service.evidence_for(request, member_id)` | the "why this score" items plus a small graph |
| `GET /teams/{id}/alerts` | use `imbalance` (gini + label) from `analyze` | thresholds are placeholders (0.25 / 0.40) |
| `POST /demo/gaming` | `service.gaming_demo(request, move, member_id)` | moves listed in `service.GAMING_MOVES` |
| model-card page | `service.model_card()` (a dict) | `MODEL_CARD.md` is the same text |
| caching ("per team and last commit") | `service.cache_key(request)` | same key = saved result still valid |
| health / "what is running" | `service.model_info()` | kind, version, problem if a model failed to load |

```python
from fairshare_ml import service
from fairshare_ml.contract import AnalyzeRequest, AnalyzeResponse

request = AnalyzeRequest.model_validate(payload).model_dump(exclude_none=True)   # 422 if invalid
result = service.analyze(request, progress=lambda stage, fraction: job.update(stage, fraction))
AnalyzeResponse.model_validate(result)                                              # optional self-check
```

## 4. Input (`AnalyzeRequest`)
`team_id`, `repo_path` (a **local clone** the backend made; the ML code only reads it and never deletes it), `members`
(`member_id` + `emails`; an e-mail may belong to one member only). Optional lists from the GitHub API: `reviews`, `pull_requests`, `issues`
(exact fields: `schemas/analyze_request.schema.json`). Extra fields are ignored. Reviews make the review and coordination
facets real and switch the model to `lite-0.2`; without them those facets are 0.

## 5. Output (`AnalyzeResponse`), real example (shortened)
```json
{
  "team_id": "gamer_in_team",
  "model_version": "lite-0.2",
  "as_of": "2026-02-15",
  "members": [
    {
      "member_id": "m_0",
      "share": 0.3886340468909276,
      "facets": {
        "code": 0.4562018220042046,
        "review": 0.18552036199095023,
        "testing": 0.47058823529411764,
        "docs": 0.13636363636363635,
        "coordination": 0.25
      },
      "flags": [],
      "evidence": [
        {
          "commit": "a1162b1",
          "reason": "Added 18 code lines (complexity +7); 100% of added lines survive"
        }
      ]
    },
    {
      "member_id": "m_1",
      "share": 0.07339449541284404,
      "facets": {
        "code": 0.09250175192711983,
        "review": 0.0,
        "testing": 0.0,
        "docs": 0.0,
        "coordination": 0.25
      },
      "flags": [
        "whitespace_only"
      ],
      "evidence": [
        {
          "commit": "f0f703b",
          "reason": "Added 6 code lines (complexity +2); 100% of added lines survive"
        }
      ]
    }
  ],
  "imbalance": {
    "gini": 0.25981141692150866,
    "label": "watch"
  },
  "warnings": []
}
```
* `share`: each person's part of the team total; adds up to 1. **Exception:** with the warning `insufficient_data` (fewer than 2 counted commits) all shares are 0.
* `facets`: each person's part of the team total in that facet (`code, review, testing, docs, coordination`).
* `flags` shown openly to users: `duplicated_code`, `generated_files`, `whitespace_only` (formatting, comment-only or rename-only commits; name kept for stability), `split_commits`, `rubber_stamp_reviews`.
* `warnings`: `insufficient_data`, `unmapped_authors` (commits by e-mails not in `members`: ignored), `model_unavailable` (a trained model was requested but could not be used: Lite ran instead).
* `imbalance`: `gini` and `label` (`balanced`, `watch`, `at risk`).
* `model_version`: **store it with every score** so old results can be reproduced.
* `evidence`: `commit` (7-character id) and `reason` (a plain sentence). Names and e-mails never appear in evidence.

## 6. Choosing the model
`service.analyze(request, model_dir=...)`, or the environment variable `FAIRSHARE_MODEL_DIR` (a folder written by training: `model.pt` and `config.json`).
If it cannot be used (missing, broken, needs an encoder) the call **falls back to Lite and adds the warning `model_unavailable`**;
`strict=True` raises instead. Loaded models are cached per process. A model trained with code-change vectors needs
`encoder="hf:microsoft/unixcoder-base"` (or `"hashing"` for tests) and `data_dir` where the vectors are cached.

## 7. Time, memory, concurrency
Measured on one CPU core: a repository with 2,400 commits takes about 3 minutes (about 75 ms per commit; 5,000 commits is about 6 minutes).
Time grows roughly linearly with commits. Windows with real-time virus scanning can be several times slower; exclude the clone folder.
`analyze_weekly` runs `analyze` once per week. Calls only read the repository, so different teams can be analysed in parallel in separate processes.
Temporary clones (weekly, gaming demo) are created in the system temp folder and removed afterwards.

## 8. Errors
`ValueError` for a bad request or an impossible operation (the message is safe to show; map to HTTP 422). `FileNotFoundError` /
`NotADirectoryError` for a bad `repo_path`. Anything else is a bug: please send the traceback.

## 9. Privacy
The package makes no network calls and writes nothing except (only with a vector model) the embedding cache in `data_dir`
and temporary folders. It never stores or logs names, e-mails or tokens. Delete the clone after analysis (your side).

## 10. Test fixtures for you
* `samples/<team>/` has a real git repository (`repo/`), `request.json` (set `repo_path` to the absolute path of `repo/`) and `response.json`
  (what the package returns). Five teams: balanced, one heavy lifter + a free-rider, a gamer, a reviewer + tester, a late starter.
* `schemas/` has JSON Schemas of the request and response (regenerate: `python -m fairshare_ml.contract schemas`).
* Golden scores: `tests/golden/expected.json`; any scoring change must come with a written reason (`python -m fairshare_ml.golden --update --reason "..."`).

## 11. Known limits and what is not done (please read)
* The trained model is not ready yet. Lite is easy to fool in two ways: dumping unused code (+0.19 share in our test) and copying files of very small functions (+0.13).
* Scores are not yet validated against real student teams (no peer data yet). The model card says so; keep that text on the model-card page.
* Evidence is ranked by Lite points; attention-based ranking arrives with the trained model.
* Per-person warnings (falling share, long inactivity) and an early-warning forecast are not exposed by the service (the forecaster exists in `fairshare_ml.early_warning`, only tested on simulated teams; a simple rule "alert when imbalance is already high" worked as well as the learned one).
* Commits on side branches of merge-commit workflows are credited to whoever merged them. Squash or rebase workflows are credited correctly.
* Contract policy: fields are only ever added, never changed or removed, without agreeing it with you first.
