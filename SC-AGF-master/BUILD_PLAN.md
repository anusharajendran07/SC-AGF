# IntelliFusionGuard Build Plan

**Purpose:** Close the gaps recorded in `GAP_ANALYSIS.md` in an order that protects evaluation integrity before adding new product capabilities.  
**Scope:** Planning only. This document does not make code or data changes.

## Delivery order

| Phase | Goal | Exit condition |
|---|---|---|
| 0. Trustworthy evaluation | Establish what the evaluation data actually labels and can support | Dataset label/cohort definitions are documented and external metrics are defensible |
| 1. Correct data and preprocessing pipelines | Make generated data reproducible and preprocessing consistent | Training and inference use the same documented preprocessing; generated files land where consumers expect |
| 2. Validate model quality and scores | Establish reliable comparisons and an operating threshold | Repeated independent evaluation and calibration results are reported |
| 3. Align explanations with claims | Make UI explanation features accurate and consistent | Every displayed explanation has a defined scope and limitation |
| 4. Build a governed feedback loop | Turn user reports into reviewed data, not automatic training | Feedback can be reviewed, accepted/rejected, and used in a controlled offline release |
| 5. Reproducible, secure release | Make the local app repeatable and safe within its stated deployment scope | Fresh setup, automated checks, and release checklist pass |

---

## Phase 0 — Trustworthy evaluation

### Epic E1: Establish evaluation data contracts

#### Story E1-S1: Define the external dataset's ground truth

**Tasks**
- Record the source, collection method, license/usage constraints, and schema for `analysisdataset.csv`.
- Confirm the semantics and allowed values for `Malicious`, `Phishing`, `Suspicious`, and `Message Categories` from the dataset documentation.
- Define which rows are eligible positives, eligible negatives, ambiguous, or excluded; document how missing labels are handled.
- Update the evaluation report specification so recall is only computed on verified positives; calculate precision/false-alarm metrics only when verified negatives exist.

**Acceptance criteria**
- The cohort rule and label mapping are documented and reviewed against source documentation.
- No unlabeled or ambiguous row is silently assigned a positive label.
- The evaluation output reports included/excluded counts and the basis for every metric.
- If reliable ground truth cannot be established, the external result is explicitly marked unusable for model-performance claims.

#### Story E1-S2: Freeze benchmark roles and provenance

**Tasks**
- Label train, validation, test, generated, and D_edge datasets by intended use and provenance.
- Keep D_edge as a development set because its patterns informed feature design; do not treat it as an independent final benchmark.
- Identify a fresh, held-out benchmark with verified labels and appropriate language/domain coverage.
- Document sample counts and uncertainty alongside every reported score.

**Acceptance criteria**
- Every dataset has a documented source, label definition, split role, and known limitations.
- Final claims use data that was not used to design features, tune thresholds, or select checkpoints.

---

## Phase 1 — Correct data and preprocessing pipelines

### Epic E2: Make training data generation reliable

#### Story E2-S1: Connect generated data to its consumers

**Tasks**
- Make the generator write `train_extra.csv` and `heldout_families.csv` to the exact `data/` paths expected by training and comparison.
- Resolve output paths from the project root rather than relying on the caller's current working directory.
- Add a validation step that confirms generated files exist, have required columns, and are non-empty before training starts.
- Add a regression test that runs generation in a temporary directory and verifies both output paths and schemas.

**Acceptance criteria**
- Running the documented generator command places both outputs where the training and comparison scripts read them.
- Missing or malformed optional training data produces a visible error or explicit skip message, never a silent stale-data fallback.

#### Story E2-S2: Make tone-matched examples genuinely paired

**Tasks**
- Generate each scam/legitimate pair from shared tone wrapper and link-insertion choices where the experiment intends those factors to be controlled.
- Preserve pair identifiers and verify both labels are present for each expected family/tone pair.
- Add checks for exact duplicates, normalized duplicates, label conflicts, and held-out-family leakage.
- Document which generated examples are synthetic and prohibit treating them as real-world external validation.

**Acceptance criteria**
- Pair-level validation demonstrates the intended matching properties.
- Train and held-out families have no overlap by family identifier.
- Dataset checks fail with a clear message when an invariant is violated.

### Epic E3: Share preprocessing across training and serving

#### Story E3-S1: Define and reuse a text preprocessing contract

**Tasks**
- Specify whether the pipeline performs trimming, Unicode handling, whitespace normalization, or other transformations; avoid destructive normalization unless evaluation supports it.
- Put shared deterministic preprocessing in one project-owned helper used by training, validation, test, and inference.
- Keep the tokenizer and feature extractor inputs consistent and preserve any raw input needed for display/history.
- Add tests for empty/whitespace-only text, Unicode, punctuation, URLs, and the 1,000-character API limit.

**Acceptance criteria**
- The same input produces the same preprocessed text and features in training and serving.
- Preprocessing behavior and tokenizer truncation are documented.
- Tests cover boundary inputs without changing message meaning unexpectedly.

---

## Phase 2 — Validate model quality and scores

### Epic E4: Establish robust model comparisons

#### Story E4-S1: Compare like-for-like model variants

**Tasks**
- Run text-only, concatenation, and gated variants using identical splits, data, seeds, training budgets, and evaluation code.
- Run multiple predetermined seeds and report mean, spread, and per-class metrics.
- Include a genuinely independent benchmark in addition to the development set.
- Report confusion counts, precision, recall, F1, PR-AUC, and per-language/domain slices where labels support them.
- Keep baseline-versus-fusion claims separate from gains caused by adding training data.

**Acceptance criteria**
- Results are reproducible from documented commands and configuration.
- Reports distinguish model-architecture effects from data-volume effects.
- No claim that SC-AGF improves on baseline is made unless it is supported by the predefined comparison and uncertainty analysis.

#### Story E4-S2: Calibrate scores and select an operating threshold

**Tasks**
- Evaluate calibration on a calibration split that is separate from training and final testing.
- Compare an appropriate calibration method and report calibration diagnostics.
- Select the decision threshold from documented false-positive/false-negative costs and target use case.
- Update UI language to call outputs “scores” unless calibrated probabilities are demonstrated.

**Acceptance criteria**
- Calibration results and threshold-selection rationale are recorded.
- The final test set is not used to tune calibration or the threshold.
- UI wording does not imply a real-world probability without supporting evidence.

---

## Phase 3 — Align explanations with claims

### Epic E5: Provide bounded, consistent explanation features

#### Story E5-S1: Make word-removal explanations scope-aware

**Tasks**
- Decide whether explanations cover the full accepted input or a documented truncation window.
- Ensure the displayed reference score matches the exact text being explained.
- Show which text was analyzed if a limit is reached, and handle punctuation/tokenization consistently.
- Keep the existing disclaimer that word deletion probes behavior rather than proving causality.

**Acceptance criteria**
- The UI clearly communicates any truncation and the score being compared.
- Tests cover short text, long text, repeated words, and punctuation.

#### Story E5-S2: Add counterfactuals only if they can be validated

**Tasks**
- Define what counts as a valid minimal counterfactual and what semantic-preservation checks are required.
- Prototype candidate edits and measure whether they actually flip the selected model verdict.
- Require human review or a validated semantic constraint before presenting an edit as meaning-preserving.
- Until criteria are met, label the diagram capability as planned rather than implemented.

**Acceptance criteria**
- A counterfactual is shown only when the edited text changes the verdict and passes the defined constraints.
- Explanations do not assert that a word caused the original decision.

#### Story E5-S3: Unify signal and gate evidence across interfaces

**Tasks**
- Define a stable response schema for matched rule spans, relevant feature values, gate values, and model outputs.
- Expose the same evidence in the standalone and authenticated interfaces.
- Clearly separate heuristic cues from neural-model rationale and avoid describing rule matches as proof.

**Acceptance criteria**
- Both interfaces show consistent evidence for the same input.
- Evidence is traceable to the rule or model output that produced it.

---

## Phase 4 — Build a governed feedback loop

### Epic E6: Collect and review user-reported errors

#### Story E6-S1: Add explicit, privacy-aware feedback capture

**Tasks**
- Add an optional “report incorrect result” flow separate from check history.
- Capture the model version, prediction, user-reported label, and timestamp; obtain clear consent before retaining message text.
- Define retention, deletion, access control, and export policies for feedback records.
- Do not use unverified reports as training labels.

**Acceptance criteria**
- Users can submit, view, and delete their own feedback according to the policy.
- Message retention and use are disclosed before submission.
- Feedback is stored separately from ordinary prediction history and is not automatically used for training.

### Epic E7: Add human review and controlled model updates

#### Story E7-S1: Create an adjudication and dataset promotion workflow

**Tasks**
- Provide a reviewer workflow to accept, reject, or mark feedback uncertain.
- Preserve provenance and reviewer decisions for each promoted example.
- Add accepted examples to a versioned candidate dataset, not directly to production training.
- Require dataset quality checks and split/leakage checks before training.

**Acceptance criteria**
- Only reviewed examples can enter a candidate training set.
- Every promoted example has a traceable source and label decision.
- Uncertain or conflicting labels are excluded from supervised training.

#### Story E7-S2: Gate model releases on validation

**Tasks**
- Train candidate models offline and compare them with the current model using the fixed evaluation protocol.
- Define release criteria, rollback conditions, model metadata, and human approval.
- Preserve the currently deployed model until a candidate passes all gates.

**Acceptance criteria**
- No feedback submission triggers automatic model updates.
- Candidate promotion and rollback are reproducible and auditable.

---

## Phase 5 — Reproducible, secure release

### Epic E8: Make the project repeatable

#### Story E8-S1: Document and lock the runtime

**Tasks**
- Add a dependency manifest with supported Python version and direct dependency versions.
- Document fresh environment setup, model asset acquisition, required data files, and project-root commands.
- Record model architecture/configuration, tokenizer identity, training parameters, seed, and data version alongside each checkpoint.

**Acceptance criteria**
- A clean environment can install dependencies and run a lightweight smoke test using documented steps.
- Model files can be matched to the code/configuration that produced them.

#### Story E8-S2: Add automated tests and checks

**Tasks**
- Add unit tests for preprocessing, feature extraction, schema validation, and API input/output contracts.
- Add tests for authentication/session boundaries and history isolation between users.
- Add a lightweight model-loading/inference smoke test that can run with a small or mocked model in CI.
- Add an end-to-end check for the generator-to-training-data path.

**Acceptance criteria**
- The documented test command runs in CI and fails on the known data-path and schema regressions.
- Tests do not require retraining full DeBERTa models for routine code changes.

### Epic E9: Harden runtime behavior for the intended deployment

#### Story E9-S1: Avoid duplicate loading and handle failures predictably

**Tasks**
- Ensure each server process loads model assets once.
- Expose model readiness and load failures clearly without returning a successful-looking prediction when no model is available.
- Document expected memory requirements and startup time.

**Acceptance criteria**
- A server startup test confirms one model initialization per process.
- Health/readiness status accurately reflects available models.

#### Story E9-S2: Keep security controls aligned with deployment

**Tasks**
- Keep the default deployment loopback-only unless a production threat model is completed.
- If network deployment is required, enable HTTPS-only cookies, configure trusted proxy behavior, add request/rate limits, and review CSRF/session settings.
- Protect signing-key storage and document rotation/backup behavior.
- Review logging and history retention to avoid unnecessary sensitive-message exposure.

**Acceptance criteria**
- Deployment mode and security assumptions are explicit.
- Network exposure is blocked until the production controls are reviewed and tested.

---

## Cross-phase release gates

- **Data gate:** Ground truth, provenance, split boundaries, and duplicate/leakage checks are documented.
- **Model gate:** Repeated comparisons and independent evaluation meet predefined criteria; score calibration and threshold are documented.
- **Explanation gate:** UI claims match implemented behavior and disclose limitations.
- **Feedback gate:** Human review, consent, retention, and rollback are in place before feedback can influence a model.
- **Operations gate:** Fresh setup, automated tests, readiness behavior, and deployment security review pass.

## Suggested first sprint

1. Complete **E1-S1**: validate external labels and stop unsupported recall claims.
2. Complete **E2-S1**: fix the generated-data output contract and add a regression check.
3. Complete **E3-S1**: specify and test shared preprocessing behavior.
4. Add the lightweight tests in **E8-S2** that protect these three changes.

Do not begin automatic feedback-driven retraining until the evaluation and data-governance gates are complete.

### First-sprint execution status

- **External-label guard:** Implemented. External scripts now report prediction rates only, not recall. Ground-truth semantics still need to be confirmed from the dataset source before label-based external metrics can be added.
- **Generated-data path:** Implemented. The generator defaults to the project `data/` directory and accepts an output directory for isolated tests.
- **Shared preprocessing:** Implemented for the current contract: trim outer whitespace and reject blank/non-string text. It intentionally does not rewrite case or internal content.
- **Focused tests:** Seven unit tests pass for preprocessing, API validation, generated-file destinations/schema/split, external row cleanup, and unlabeled prediction summaries.
