# AI/ML status (for integration planning), package v0.3.0

## 1. Model development completed
* **FairShare-Lite** (rule-based): cleaning (merges, bots, generated files, formatting / comment-only / rename-only commits, copied functions), complexity x survival scoring, tests and docs credit, review and coordination credit, imbalance label. Backend-ready.
* **Feature extraction:** complexity change, syntax-tree edits, new logic, tests, documentation, survival, reach (import graph).
* **Graph builder:** one HeteroData graph per repository and per week; code-change embedding cache.
* **FairShare-Net** (heterogeneous graph transformer) with invariance, sensitivity and removal losses, training loop, GraphSAGE baseline (B8), effort-only baseline (B9), 10 named ablations, experiment log.
* **Benchmark tools:** RepoSim simulator (7 profiles), real-work injection and removal, 8 gaming transforms on whole repositories.
* **Data:** corpus of 229 open-source repositories with licences recorded (Python 85, JavaScript 60, Java 51, TypeScript 33).
* **Baselines B1-B7**, run on real repositories. **Evidence** text and subgraph. **Model card** (draft). **Tier 3** code: early-warning forecaster, contrastive encoder, authorship check, safe wording guard.

## 2. Is FairShare-Net training completed?  No.
The code, losses and training pipeline are built and tested. Only a **pilot** was run (20 simulated examples, 20 epochs, one seed per variant). A real run needs a larger corpus (300+ examples) on your machine. Pilot numbers are in section 5 and are not release quality.

## 3. Is inference working?  Yes.
FairShare-Lite works now (`service.analyze`). The trained-model path (`FAIRSHARE_MODEL_DIR`) is built and tested with an untrained model file, including fallback to Lite, progress reporting and caching. It has not been run with a trained model because none exists yet.

## 4. Golden repository validation?  Done for Lite, not for FairShare-Net.
Five golden repositories with expected scores and a 0.02 tolerance, plus the ten behaviour tests of the plan, all pass for Lite. The expected scores come from Lite's own output (they stop silent changes; they are not independent ground truth). They must be repeated for the trained model.

## 5. Evaluation results available?  Pilot only. No formal evaluation yet.
* **Gaming (Lite, one simulated team), change in the gamer's share:** split commits 0.00, comment padding 0.00, rename churn -0.001, generated files 0.00, commit and revert 0.00, **dumping unused code +0.19, copying files +0.13** (known Lite weaknesses the trained model should fix).
* **Pilot ablation (20 examples, 1 seed, not significant):** full model moves 0.002 under gaming and rises 0.17 when work is added; without the invariance loss it moves 7x more; without the sensitivity loss it collapses to a constant; GraphSAGE barely reacts to real work (+0.03); effort-only training matches effort best but is the easiest to game.
* **Early warning (60 simulated teams):** the rule "alert when imbalance is already high" worked as well as the learned model (about 6 weeks ahead at precision 0.8).
* **Authorship check on a real repository:** 0.91 accuracy vs 0.47 for guessing.
* **Not available:** bootstrap intervals, leave-one-team-out, the paper's tables, agreement with peer ratings (no real student data).

## 6. Final JSON ready for the backend contract?  Yes.
Pydantic models (`fairshare_ml.contract`), JSON Schemas (`schemas/`), five sample requests and responses (`samples/`), and the guide `INTEGRATION.md`. The same shape is returned whether Lite or a trained model runs; only `model_version` changes. Note: the flag `whitespace_only` now also covers comment-only and rename-only commits (name kept to avoid changing the contract).

## 7. Tasks still pending
See the list in the message: split into **Model training** and **Building**.
