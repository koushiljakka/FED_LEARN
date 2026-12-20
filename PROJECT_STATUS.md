# Federated anomaly detection: implementation status

## Completed

- Updated preprocessing to group identical feature rows before splitting and
  remove feature groups with conflicting labels.
- Added a one-command pipeline for preprocessing, centralized baselines, both
  FedAvg simulations, and a comparison report.
- Re-ran the centralized autoencoder and Isolation Forest on the grouped split.
- Trained IID and synthetic feature-skew FedAvg models on the same grouped
  training split and evaluated on the same validation/test sets.
- Saved model weights, per-attack recalls, round loss, runtime, and
  communication estimates.
- Added a separate capture-day pipeline: benign Monday-Wednesday training,
  Thursday validation, and Friday test, with cross-day feature groups removed.
- Added `predict.py` to load saved preprocessing/model files and write
  threshold-based anomaly scores and labels for new flow CSV rows.
- Added `evaluate_predictions.py` to compare predictions with known labels and
  save confusion counts and per-attack recall/benign false-alarm rates.
- Added `threshold_analysis.py` to choose candidate thresholds on validation
  only and compare their held-out Friday behavior.
- Added `compare_models_capture.py` to compare all three saved models on the
  same raw Friday morning flows using validation-calibrated thresholds.
- Added Opacus DP-SGD FedAvg experiments, persistent per-client RDP accounting
  across rounds, and an epsilon 1/3/8 runner. The saved runs use ordinary
  PyTorch pseudo-random generators with Opacus secure mode disabled, so their
  privacy reports are exploratory accounting rather than a final
  cryptographically secure DP claim. The accountant covers DP-SGD only on
  fixed preprocessed inputs; it excludes data-dependent preprocessing and
  release of preprocessing artifacts. Feature-derived routing is a diagnostic.
- Added validation-only threshold and epsilon selection under a 10% benign
  false-positive constraint, plus CSV/JSON privacy-utility reporting.
- Added optional DP model selection to `predict.py` and a local Streamlit CSV
  scoring demo with labeled-file evaluation.
- Added a dependency manifest and focused threshold-selection tests.
- Completed the 12-run grouped-split DP sweep and saved per-run privacy budgets,
  validation/test metrics, and the privacy-utility analysis report.
- Added configurable DP-SGD clipping, a validation-only training mode that
  does not read the test split, and a six-setting epsilon-8 tuning screen.
- Repeated the leading validation-only finalist over seeds 42/43/44: mean
  validation macro attack recall 0.5832 (SD 0.0343), below the 0.6255 target.
  No candidate was selected and this finalist's test split was not used.

## Main results

The table uses thresholds set to the 95th percentile of benign validation
scores. The grouped split has zero shared feature groups between train,
validation, and test.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | Communication |
|---|---:|---:|---:|---:|---:|---:|---:|
| Centralized autoencoder | 0.9700 | 0.9846 | 0.8934 | 0.9351 | 0.9138 | 0.0495 | — |
| FedAvg, IID clients | 0.9527 | 0.9773 | 0.8830 | 0.8469 | 0.8645 | 0.0498 | 2.82 MB* |
| FedAvg, feature-skew clients | 0.9360 | 0.9721 | 0.8806 | 0.8294 | 0.8542 | 0.0498 | 2.82 MB* |
| Isolation Forest | 0.6617 | 0.9041 | 0.5660 | 0.1457 | 0.2317 | 0.0495 | — |

\* Estimated float32 model weights uploaded and downloaded across five clients
and five rounds, excluding transport overhead.

At a similar false-positive rate, the centralized autoencoder has the highest
recall and F1 in this run. Feature-skew FedAvg is lower than IID FedAvg on
PR-AUC and recall, though the partition is a synthetic stress test.

## Attack-family behavior

At the p95 threshold, the IID model recalls 0.7% of FTP-Patator, 1.1% of
SSH-Patator, and 5.6% of Web Attack - Brute Force test rows. The overall score
therefore does not describe performance across every attack family. Very
small groups such as Heartbleed (5 test rows) have unstable recall estimates.

## Run configuration

- 68 input features; autoencoder topology 68 → 64 → 32 → 16 → 32 → 64 → 68.
- Five clients, five FedAvg rounds, three local epochs per round, batch size
  512, Adam learning rate 0.001, random seed 42.
- IID client sizes are approximately equal. Feature-skew sizes vary and are
  allocated from random-projection bins using a Dirichlet distribution with
  alpha 0.3.
- Training and evaluation ran on CPU. Each federated model has 14,100
  parameters; model-only communication is estimated at 2.82 MB per run.

## Synthetic test-partition analysis

The saved global thresholds are applied to five held-out test partitions
created synthetically. Across IID test partitions, FedAvg IID client F1 ranges
from 0.8625 to 0.8676. Under the feature-skew test partition, that same model
ranges from 0.7183 to 0.9272; FedAvg feature-skew ranges from 0.7053 to 0.9213.
The wider ranges reflect different attack prevalence and feature mix. These
are sensitivity results for a simulated setup, not real client deployment
measurements.

## Capture-day holdout

The day-based split contains 1,178,790 benign training rows, 328,705 Thursday
validation rows (2,179 attacks), and 479,150 Friday test rows (131,273 attacks).
It removed 46,022 feature groups (123,829 rows) found on multiple days; the
remaining train/validation/test feature-group overlap is zero. Monday-Wednesday
attacks were excluded from benign-only training.

At the benign-validation p95 threshold, the centralized autoencoder scored
PR-AUC 0.6081 / F1 0.8215 / FPR 0.1212; IID FedAvg scored 0.6610 / 0.7815 /
0.1184; feature-skew FedAvg scored 0.6148 / 0.8223 / 0.1194; and Isolation
Forest scored 0.5024 / 0.4470 / 0.1240. Friday false-positive rates around 12%
under a threshold calibrated on Thursday indicate meaningful day-to-day shift.
There is only one capture per weekday and one seed, so this is a single holdout
experiment, not a statistical estimate across networks or collection periods.

### Friday morning Bot threshold sweep

Thresholds were selected on Thursday validation only; Thursday contains no Bot
rows. On the held-out Friday morning file, benign p95 achieved 1.74% Bot recall
at 3.04% benign FPR; benign p90 achieved 27.3% recall at 8.65% FPR; benign p80
achieved 56.2% recall at 18.82% FPR. The F1-optimal Thursday threshold achieved
63.8% Bot recall at 28.76% FPR. P99 had 0% Bot recall and 0.39% FPR. This exposes
the recall/false-alarm tradeoff; it does not justify changing the default based
on Friday. Bot was not present in validation, so a Bot-specific threshold
cannot be selected from this capture split.

### Model comparison on Friday morning Bot traffic

At each model's own Thursday-benign p95 threshold, centralized AE flagged
534/1,956 Bot flows (27.3% recall) and 6,948/188,955 benign flows (3.68% FPR);
IID FedAvg flagged 34 Bot (1.74%) and 5,753 benign (3.04%); feature-skew FedAvg
flagged 4 Bot (0.20%) and 7,115 benign (3.77%). At p90, Bot recall was 27.1%-27.4%
and benign FPR 8.65%-9.18% across the three models. The centralized model's p95
operating point performed better on this particular Bot slice; this is not a
claim about all Friday attacks. See `results_capture/model_comparison/`.

## Limitations

- The grouped split is random by feature group. The separate capture-day split
  tests one later-day holdout, but neither protocol addresses near-duplicates or
  establishes behavior across multiple independent networks and collection
  periods.
- Feature-skew clients are synthetic; one run and one seed do not establish
  statistical reliability or real-world behavior.
- Federated training is simulated on one computer. The DP-FedAvg RDP accountant
  covers DP-SGD on fixed preprocessed tensors only; data-dependent cleaning,
  feature selection, scaler fitting, and release of preprocessing artifacts
  are outside its scope. The original sweep used Opacus secure mode off; three
  later validation-only candidates used secure mode. None establishes an
  end-to-end privacy guarantee. The project has no secure aggregation;
  non-private FedAvg updates remain unprotected.
- The optional DP-FedAvg extension was added beyond the original first-review
  scope. Its five-percentage-point validation tolerance is an internal research
  screen, not a course-stated score requirement. No tested DP model met that
  tolerance, so no DP model is selected. This does not block the required non-private
  FedAvg and centralized comparison. Keep the privacy extension's utility gap
  and unprotected-update limits explicit; never tune from test metrics. The
  local demo requires Streamlit from `requirements.txt`.
- Recall is low for some attack families, particularly SSH-Patator and web
  attacks. A single aggregate metric should not be used to claim broad
  detection coverage.

Additional script: client_analysis.py evaluates saved models over synthetic
test partitions and records per-attack recall by partition.

## Key files

- `Preprocess.py`: cleaning and feature-group-disjoint split creation.
- `baseline.py`: centralized autoencoder and Isolation Forest comparison.
- `federated.py`: local client training and weighted FedAvg.
- `federated_dp.py`: Opacus DP-SGD client training and record-level privacy accounting.
- `privacy_analysis.py`: validation-only epsilon/threshold selection and held-out evaluation.
- `tune_dp.py` and `run_dp_tuning.ps1`: validation-only clipping/learning-rate screen.
- `app.py`: local interactive CSV scoring demo.
- `run_privacy_project.ps1`: reproducible three-seed privacy sweep.
- `setup_secure_wsl_env.ps1` and `setup_secure_wsl_env.sh`: create the isolated
  Python 3.9 / PyTorch / torchcsprng environment required for secure DP-SGD.
- `run_secure_dp_screen.ps1`: run the validation-only secure IID candidate.
- Secure candidate comparison (test split untouched): baseline architecture,
  epsilon 8, clip 0.5, learning rate 0.0005 reached 0.5805 validation macro
  attack recall at 9.98% FPR; compact architecture at learning rate 0.0002
  reached 0.5020 at 9.99% FPR. Both used Opacus secure mode with max client
  epsilon 7.9949 and delta 8.79e-7. The compact candidate is rejected; the
  baseline is the best secure candidate but remains below the internal 0.6255
  screen. The separate 0.001 learning-rate run did not save results after WSL
  stopped responding and is excluded from comparisons.
- Secure validation screen on 2026-12-16: compact 32-16-8 model, epsilon 8,
  clipping 0.5, learning rate 0.0002, seed 42 reached 0.5020 validation macro
  attack recall at 9.99% FPR, versus 0.5805 for the secure baseline (0.0005 LR).
  It is rejected for model selection; test data was not loaded. Results are in
  `results_dp/secure_tuning/compact_lr0002/`.
- Frozen secure-screen summary: `results_dp/secure_tuning/secure_summary.json`.
- Code walkthrough & reproduction guide: `FINAL_WALKTHROUGH.md`.
- `compare_results.py`: creates JSON and CSV model comparisons.
- `plot_results.py`: generates detection, per-attack and training-cost graphs.
- `run_project.ps1`: runs the complete project pipeline.
- `run_capture_project.ps1`: runs the Monday-Wednesday/Thursday/Friday
  capture-day experiment.
- `predict.py`: scores a new CSV using a saved model and matching scaler.
- `evaluate_predictions.py`: evaluates labeled prediction CSVs and saves
  overall and per-label metrics.
- `threshold_analysis.py`: compares validation-selected thresholds against a
  labeled held-out prediction file.
- `compare_models_capture.py`: compares the three saved models on Friday
  traffic with per-model thresholds selected on Thursday validation.
- `data/processed_grouped/data_audit.json`: cleaning counts and split audit.
- `results_grouped/`: saved models, per-run JSON, and comparison outputs.
- `data/processed_capture/` and `results_capture/`: capture-day holdout data,
  audit, models, and results.
## Epsilon-8 finalist repeat validation

The leading validation-only setting (epsilon 8, per-record clipping norm 0.5,
learning rate 0.0005) was repeated with seeds 42, 43, and 44. Validation macro
attack recall was 0.6182, 0.5820, and 0.5496 respectively (mean 0.5832, SD
0.0343); mean benign false-positive rate was approximately 9.97%. The internal screening target was 0.6255, so this candidate does not qualify. The test split was
not loaded or used. Full run details are in
`results_dp/tuning_epsilon_8/finalist/finalist_summary.json`.

## DP-FedAvg round-count screen

At epsilon 8, clipping norm 0.5, learning rate 0.0005, three local epochs,
and batch size 512, validation macro attack recall at a 10% FPR cap was
0.6013 for 3 rounds, 0.6182 for 5 rounds, and 0.6150 for 8 rounds (seed 42).
The 5-round result is the already completed seed-42 finalist run. Its separate
three-seed mean was 0.5832 (SD 0.0343), still below the 0.6255 utility target.
No model is selected and no test data was loaded in this screen. Results are in
`results_dp/tuning_rounds/rounds_summary.json`; runner: `tune_dp_rounds.py`.

## DP reconstruction-loss screen

Added an optional Smooth L1 reconstruction objective to `federated_dp.py` and
compared it with the existing MSE finalist on validation only. With the same
seed-42 setup (epsilon 8, five rounds, three local epochs, learning rate
0.0005, clipping norm 0.5), MSE scored 0.6182 macro attack recall at 9.96% FPR;
Smooth L1 (beta 0.1) scored 0.4797 at 9.99% FPR. The robust loss performed
worse, no new model is selected, and neither candidate test split was loaded.
See `results_dp/tuning_loss/loss_summary.json` and `tune_dp_loss.py`.

## DP autoencoder architecture screen

Added compact (32-16-8) and wide (128-64-32) DP autoencoder options, recorded
hidden-layer sizes in run metrics, and updated `predict.py` to build a model
matching its saved architecture. At epsilon 8 with the same five-round seed-42
configuration, the baseline 64-32-16 network scored 0.6182 validation macro
attack recall at 9.96% FPR; compact scored 0.5626 at 9.97%; wide scored 0.5783
at 9.97%. The original architecture performed best, though none meets the
three-seed utility target. Test data was not loaded. Results are in
`results_dp/tuning_architecture/architecture_summary.json`; runner:
`tune_dp_architecture.py`.

## First-review requirement check

The first-review brief (14 October 2026) asks for CIC-IDS2017 cleaning and a
train/validation/test split; benign-only autoencoder training on simulated
clients; FedAvg across rounds; validation-selected thresholds; a centralized
autoencoder baseline on the same features; precision, recall, F1, false-positive
rate, and ROC-AUC when suitable; training time and communication cost; and an
uneven-client experiment if time allows. These implementation items are in
place. Feature-identical rows stay within one split, and the audit reports zero
train/validation/test overlap. Cleaning retains 68 nonconstant numeric features;
the brief allows input size to decrease after cleaning.

Three figures are generated under `results_grouped/plots/` and by
`run_project.ps1`: test detection metrics, per-attack recall, and training time
plus estimated FedAvg communication. Centralized fit time is now recorded
alongside federated round times and communication estimates. Preprocessing
reads only the eight named CIC-IDS2017 source files, so prediction CSVs in
`data/raw/` are ignored on future runs.

The brief does not set a minimum detection score and says not to assume FedAvg
will perform better. The five-point tolerance used in the optional DP extension
is an internal research screen, not a course requirement. Differential privacy
and secure aggregation were outside the original scope; DP was added later as
an optional extension. The final review report and presentation are separate
course deliverables and will wait until the student asks to work on them.
## December technical closeout (10-31 December 2026)

### Reproduction complete (10 December)

Ran `run_project.ps1` end to end in a separate output folder. The regenerated
train, validation, and test Parquet files and preprocessing artifact are
SHA-256 identical to the canonical files. The audit records 2,830,743 raw rows,
594,712 exact duplicates removed, 68 features, and zero feature-group overlap.
Centralized, IID FedAvg, and feature-skew FedAvg test metrics exactly match
the saved comparison: p95 F1 0.9138, 0.8645, and 0.8542 respectively. The run
also regenerated client-partition reports and all three graphs. Only training
times vary with machine load. Grouped preprocessing now excludes the source
filename from exact duplicate detection; capture-day preprocessing keeps it
for cross-day checks. The canonical audit was refreshed with source-file and
split-mode provenance.

### Current status

The implementation items from the first-review brief are in place, including
preprocessing, centralized and simulated FedAvg baselines, evaluation, plots,
and CSV inference. This does not establish final-review completion. A prediction
workflow smoke run on the bundled Friday
morning source file processed 190,911 rows and preserved 122 invalid rows as
`not_scored`; because this file is part of CIC-IDS2017 used by the project, its
metrics are diagnostic and are not an independent generalization result. The
saved grouped p95 run marked only 46 of 1,956 Bot rows suspicious (2.35% recall)
at 4.92% benign FPR. Do not tune from this file.

The privacy extension still has no selected model. The best repeated
epsilon-8 candidate averaged 0.5832 validation macro attack recall (SD 0.0343),
below its internal 0.6255 screen. A secure-RNG environment is now established
in Ubuntu 22.04 WSL at `/opt/fl-secure-env` (Python 3.9, CPU PyTorch 1.8.1,
Opacus 1.2.0, `torchcsprng` 0.2.1). A synthetic secure DP-SGD smoke run and one
full project validation-only secure run completed.

The project run used five IID simulated clients, five rounds, three local
epochs, epsilon 8, clipping 0.5, learning rate 0.0005, and batch size 512. It
reported validation macro attack recall 0.5805 at 9.98% benign FPR, maximum
client epsilon 7.9949, and delta 8.79e-7. Its secure RNG flag is true, and its
test split was not loaded. This result remains below the internal utility
screen, so no DP model is selected. Metrics are saved under
`results_dp/secure_tuning/iid/epsilon_8/seed_42/`; rerun with
`run_secure_dp_screen.ps1`.

A secure three-round validation-only candidate (same architecture, clip norm,
learning rate, and batch size) finished on 18 Dec. It reached macro attack
recall 0.5714 at 9.98% validation FPR, with max client epsilon 7.9918 and delta
8.79e-7. It was below the five-round secure baseline's 0.5805 recall and was
not selected. The test split was not loaded. Model and metrics are in
`results_dp/secure_tuning/baseline_rounds3/iid/epsilon_8/seed_42/`.

The DP accountant covers model training on fixed preprocessed tensors only. It
does not cover data-dependent cleaning, feature selection, scaler fitting, or
release of preprocessing artifacts, so an end-to-end record-level guarantee
is not established. Training is simulated on one PC and secure aggregation is
not implemented. Strong private anomaly detection remains unresolved; do not
present the current result as end-to-end private.

The first additional utility screen tested batch size 1,024 at epsilon 8,
seed 42, clip 0.5, learning rate 0.0005, five rounds, and three local epochs.
It reached 0.5786 validation macro attack recall at 9.98% FPR (epsilon spent
7.974), below the existing seed-42 batch-512 score of 0.6182. The test split
was not loaded. This setting is not a finalist and will not be repeated across
seeds. Results are in
`results_dp/tuning_batch_size/batch_1024/iid/epsilon_8/seed_42/metrics.json`.

### Closeout sequence

1. **10-13 Dec: freeze the scope and reproduce the first-review pipeline.**
   Completed on 10 Dec. This confirms the first-review implementation only;
   the final-review rubric still needs to be checked against course guidelines.
   Keep the grouped split and capture-day holdout as separate experiments.
2. **14-21 Dec: secure RNG and validation screen.** Closed on 18 Dec. The
   isolated WSL runtime and three secure validation-only candidates are saved
   (summarized in `results_dp/secure_tuning/secure_summary.json`). None met the
   internal 0.6255 macro attack recall target under 10% benign FPR (`0.5805`,
   `0.5714`, `0.5020`). The optional DP extension is formally recorded as an
   unresolved privacy-utility gap; no test metrics were used for tuning.
3. **22-25 Dec: freeze and evaluate.** Closed on 18 Dec using saved results.
   Reused frozen centralized and FedAvg holdout results (grouped CPU fit times:
   centralized AE `277.4s`, Isolation Forest `1.3s`, FedAvg IID `269.9s` /
   `2.82 MB`, feature-skew `194.7s` / `2.82 MB`). No DP model is evaluated on
   test because none qualified on validation.
4. **26-28 Dec: close the runnable project.** Documentation reconciled on
   18 Dec (`README.md`, `PROJECT_STATUS.md`, `secure_summary.json`, and
   `FINAL_WALKTHROUGH.md`). Run `check_project.ps1` locally from the `FED LEARN`
   folder in PowerShell to confirm runtime checks pass on your machine.
5. **29-31 Dec: walk through the finished code together.** Walkthrough guide
   prepared in `FINAL_WALKTHROUGH.md` covering the data pipeline, autoencoder,
   FedAvg, thresholds, privacy accounting, rerun commands, and viva Q&A.

The final report/paper and presentation remain deferred until the student asks
for them. Any final-review rubric not present in the available first-review
materials must be checked before claiming every course deliverable is complete.
