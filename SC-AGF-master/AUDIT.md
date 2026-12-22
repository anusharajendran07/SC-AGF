# IntelliFusionGuard Codebase Audit

**Date:** 2026-12-14  
**Scope:** Project-owned Python and HTML files, data schemas/label summaries, and saved evaluation JSON. The virtual environment and third-party package sources were excluded. No application or data files were intentionally changed.

**Follow-up:** This audit records the initial state before the first-sprint implementation. The generator destination, shared text preprocessing, and external unlabeled-evaluation behavior have since been updated; see `GAP_ANALYSIS.md` for current status. External label semantics remain unverified.

## Executive verdict

**Workable as a local research/demo prototype, with the supplied environment and model files. Not ready to support dependable effectiveness claims or production use.**

The central pipeline is coherent: train text and gated models, load saved weights, score a message, and display results. The main blockers are a broken generated-data handoff and an external evaluation that assigns a positive label to every row without reconciling the dataset's own label-like metadata. The available results also do not demonstrate that gated fusion beats the text baseline.

## Findings

### High — Generated datasets are saved where the training/evaluation scripts will not find them

`src/generate_train_extra.py` documents producing files under `data/`, but writes `train_extra.csv` and `heldout_families.csv` to the current working directory (`src/generate_train_extra.py:1,101-102`). Training looks specifically for `data/train_extra.csv` (`src/train_scagf.py:37-38`), and comparison looks for `data/heldout_families.csv` (`src/compare_runs.py:73`). Running the generator from the project root therefore does not update the files consumed by those workflows. This makes the documented regeneration-and-train path misleading and can leave stale data silently in use.

### High — External “recall” evaluation assumes labels that are not established

`src/external_eval.py` sets every remaining `analysisdataset.csv` row to positive (`external_eval.py:49-51`) and reports the resulting rate as recall. However, the source file has 1,062 rows and includes `Malicious` values of 0 for 533 rows and missing values for 132; its categories also include 258 `Advertisement` and 92 `Other` rows. The precise semantics of those numeric fields need a source/schema definition, but they make the all-positive assumption unsafe without reconciliation. Until the cohort and ground truth are validated, results from this script should not be presented as reliable smishing recall.

### Medium — The authenticated server loads both models twice at startup

`src/server.py` calls `models.load_models()` before `uvicorn.run()` (`server.py:64-65`), while `src/app.py` also loads them in its FastAPI lifespan (`app.py:60-68`). Since Uvicorn runs the lifespan for the supplied application object, the authenticated server repeats tokenizer/model loading, adding startup time and potentially a large transient memory cost. This is especially material here because each saved model is roughly 736–738 MB.

### Medium — Current evaluation does not establish that gated fusion is better

The saved single-run results show baseline test F1 **0.9020** versus gated F1 **0.8846**; on the 60-row D_edge set they show **0.6071** versus **0.5818** (`results/baseline_results.json`, `results/gated_s42_results.json`). With synthetic extra training data, gated D_edge F1 is **0.7302**, while the text-only extra-data run is **0.7812** (`results/gated_extra_s42_results.json`, `results/text_extra_s42_results.json`). These are useful exploratory results, not evidence of a stable improvement: runs are single-seed, the ordinary test set contains only 53 positive examples, and D_edge has 12 examples per type, all marked `VERIFIED=0` and sourced as `draft-synthetic`. In addition, `src/features.py:3` says the rules were written after reviewing D_edge mistakes, so D_edge is a development set rather than an independent benchmark.

### Medium — Displayed percentages are not shown to be calibrated probabilities

Training uses class-weighted cross entropy (`src/train_baseline.py:55-57`, `src/train_scagf.py:113-114`) and inference displays softmax scores (`src/app.py:101-106`). No calibration step or calibration metric is present, while the standalone UI calls the percentage a “chance of smishing” (`src/static/index.html:178`). Treat it as a model score, not a calibrated real-world probability; the fixed 0.5 threshold also has not been justified against an operational cost target.

### Medium — Reproducibility and automated validation are incomplete

No dependency manifest or conventional automated test suite was found. `src/test_sarcasm.py` is a batch inference script, not a unit/integration test suite. Most training/evaluation scripts use paths relative to the current working directory, and the models depend on both local checkpoint files and the Hugging Face `microsoft/deberta-v3-base` assets. The checked-in workspace can run in its existing setup, but a fresh setup or launch from another directory is not reliably documented/reproducible.

### Medium — Local-only security assumptions must remain explicit

Both server entry points bind to `127.0.0.1` (`src/app.py:136`, `src/server.py:65`), and the auth module describes itself as local-use-only (`src/auth.py:1`). The signed-session key is persisted under `data/secret.key` (`src/auth.py:31-35`), and the session middleware does not enable secure-only cookies (`src/server.py:19`). This is consistent with the current loopback demo, but should not be exposed through a network-facing deployment as-is. The standalone app also serves `/predict` without account authentication (`src/app.py:118-125`), unlike the account-protected check endpoint in `src/server.py:39-44`.

## What is working well

- The core model architecture and serving implementation are aligned around the same tokenizer, sequence limit, feature count, and gated-model structure.
- Train/validation/test files have no normalized-text overlap in the inspected data summary; each is non-empty and contains both labels.
- Inputs are bounded to 1,000 characters, SQL statements are parameterized, password hashes use `scrypt`, and password comparison uses constant-time comparison.
- The UI and code label D_edge as synthetic/development evidence and include warnings that predictions and rule highlights are not definitive explanations.

## Validation performed

- All 15 project Python files passed `py_compile`.
- Read-only dataset checks covered row/column counts, class balance, duplicate/empty text, normalized train/validation/test overlap, D_edge provenance flags, and external dataset metadata.
- Reviewed saved result JSON and the project-owned Python/HTML sources.
- No model retraining, server run, or live inference was performed; those would be costly and can write checkpoints, results, or local database state. No source changes were made.

## Bottom line

Use this as a **local demonstration and exploratory research prototype only**. Before relying on its conclusions, fix the generated-data path contract, establish trustworthy labels for the external cohort, and validate on independent real-world data with repeated runs and calibrated operating thresholds. Keep the current server bound to loopback unless deployment security is redesigned.
