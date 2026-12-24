# FairShare ML: test results (v0.3.0)

Run on Linux, Python 3.12, git 2.43, torch 2.15 + torch_geometric 2.8 (CPU). **737 tests: 736 passed, 1 skipped, 0 failed.**

| Run | Command | Result | Time |
|---|---|---|---|
| Quick tests | `python -m pytest -m "not slow" -q` | **636 passed** (101 slow deselected) | 2 min 50 s |
| Slow tests, part 1 (gaming transforms, golden repositories, behaviour tests) | `python -m pytest -m slow tests/test_gaming.py tests/test_golden.py tests/test_model_behaviour.py` | **49 passed** | 2 min 23 s |
| Slow tests, part 2 (graph, training data, encoder, embeddings) | `python -m pytest -m slow tests/test_graph_builder.py tests/test_training_data.py tests/test_encoder_training.py tests/test_embeddings.py` | **51 passed, 1 skipped** | 1 min 49 s |
| Clean install check | new virtual environment, `pip install ./ml` (runtime libraries only, no torch / scikit-learn / networkx), analyse all 5 sample teams | all 5 match `samples/*/response.json` exactly | |

The one skipped test downloads the real UniXcoder model (set `FAIRSHARE_HF=1` to run it). It has not been run anywhere yet.

## What the 737 tests cover
| Area | Tests |
|---|---|
| Cleaning, hygiene, features, no-op detection | 234 |
| Scoring (Lite), reviews, baselines, inference | 154 |
| Simulator, injection/removal, gaming transforms | 110 |
| Graph builder, training data, embeddings | 75 |
| FairShare-Net, losses, variants and ablations, training | 51 |
| Tier 3 (forecaster, authorship, encoder, wording guard) | 23 |
| Corpus miner and members | 40 |
| Backend contract, service, model card, packaging | 33 |
| Golden repositories and the ten behaviour tests | 17 |

## Backend-relevant checks
* Every response of `service.analyze` validates against `contract.AnalyzeResponse` (golden teams, samples, weekly results, gaming demo, trained-model path).
* The ten model-behaviour tests of the plan (9.2) pass for FairShare-Lite: whitespace-only commit, split commit, rename, new real work (rise of at least 0.05), removed work (fall), swapped identities, bot account, same input twice, team of one, empty repository or single commit.
* Five golden repositories pass within 0.02. The expected scores are regression anchors made from FairShare-Lite's own output (plus sanity checks such as "free-rider scores lowest"); they are not independent ground truth.
* Speed: 2,400-commit real repository analysed in 175 s on one core (about 75 ms per commit).
* Real-repository checks: baselines B1-B7 and the full pipeline on `blinker` and on repositories in Python, Java, JavaScript and TypeScript from the mined corpus. These found and fixed: git submodules, non-UTF-8 author names, one e-mail shared by several people.

## Not covered / not run
* Tests were run on Linux. The team's Windows runs earlier found and fixed line-ending, read-only-file and PyDriller-install problems; re-run `python -m pytest -m "not slow" -q` after merging.
* A trained FairShare-Net: only an untrained model file was used to test the model path.
* Real student teams, the real UniXcoder model, a GPU, and a language model for wording explanations.
