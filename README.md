# FL-NIDS: Federated, Privacy-Preserving Network Intrusion Detection

A hybrid intrusion detector trained with **federated learning** on CIC-IDS2017 and served as
a **live REST API**. Both parts of the hybrid (autoencoder and classifier) have also been trained
as real networked Flower runs with **SecAgg+ over TLS** (V2), and the SecAgg+ hybrid scores the same
as the simulated one. The live API serves exactly these SecAgg+-trained models. It does not
provide end-to-end differential privacy, and files sent to it for scoring are processed on that server. Training clients are simulated partitions of one public dataset, not independent
organizations. CSV files submitted to the hosted scoring API are sent to that service for scoring.

**Live API:** https://fl-nids-api.onrender.com (docs at `/docs`; scoring needs an API key)

> The free server sleeps when idle. The first request after a pause takes about a minute.

---

## What is in this repository

```mermaid
flowchart LR
    subgraph Clients["5 clients (traffic stays local)"]
        C1[Client 1] & C2[Client 2] & C3[...] & C5[Client 5]
    end
    Clients -- "masked updates (SecAgg+ over TLS)" --> S[Flower server / FedAvg]
    S --> AE["Autoencoder<br/>(benign-only: catches the unusual)"]
    S --> MLP["Classifier MLP<br/>(catches known attack families)"]
    AE --> H{"max of benign<br/>percentiles ≥ threshold<br/>(1% FPR)"}
    MLP --> H
    H --> API["FastAPI service<br/>/score · /score/summary · /drift"]
```

| Part | Folder | What it does |
|---|---|---|
| V1 course pipeline | repo root (`Preprocess.py`, `baseline.py`, `federated.py`, ...) | Leakage-free splits, centralized vs simulated FedAvg autoencoders, IID and non-IID clients, DP-SGD extension |
| V2 real federated training | `v2/` | Flower 1.47: 1 SuperLink + 5 SuperNodes as separate processes, TLS, **SecAgg+** secure aggregation |
| Hybrid detector | `hybrid/`, `results_hybrid/` | Autoencoder + FedAvg/FedProx classifier; IID, attack-skew and cross-day studies |
| Deployment | `deploy/api/`, `render.yaml` | Torch-free FastAPI service, Docker, 21 tests, CI, drift monitoring, Render Blueprint |
| Demo UI | `deploy/streamlit_demo/` | Local Streamlit CSV demo (V1) |

## Results

All thresholds are chosen on validation data only. Each test split is scored once.

**1. Federated vs centralized autoencoder (V1, grouped split, p95 threshold ≈ 5% FPR)**

| Model | PR-AUC | F1 |
|---|---|---|
| Centralized AE | 0.9700 | 0.9138 |
| FedAvg, IID clients | 0.9527 | 0.8645 |
| FedAvg, feature-skew clients | 0.9360 | 0.8542 |
| Isolation Forest | 0.6617 | 0.2317 |

**2. Real federated training with secure aggregation (V2)**
Flower, 5 SuperNodes as separate processes over TLS, SecAgg+ (server only sees the sum of updates).

| Model | Rounds × local epochs | Time | Result | Simulated FedAvg |
|---|---|---|---|---|
| Autoencoder | 5 × 3 | 905 s | PR-AUC **0.9521**, p95 F1 **0.8682** | 0.9527 / 0.8645 |
| Classifier (hybrid MLP) | 10 × 2 | 964 s | F1 **0.9860** at 1% FPR | 0.9867 |

All 75 training updates were aggregated (3 evaluation-only replies failed in the classifier's first round).
**Masking the updates with SecAgg+ cost no measurable accuracy.**

**3. Hybrid detector (grouped test, 1% FPR)**

| | Autoencoder only | **Hybrid** (simulated FedAvg) | **Hybrid, all SecAgg+** (V2) |
|---|---|---|---|
| PR-AUC | 0.962 | **0.999** | **0.999** |
| F1 | 0.870 | **0.985** | **0.985** |
| Recall | 0.788 | **0.993** | **0.993** |
| False-positive rate | 1.0% | 1.0% | 1.0% |
| Macro attack recall | 0.395 | **0.862** | **0.886** |
| Bot / FTP-Patator / SSH-Patator | 0 / 0 / 0 | **0.77 / 0.99 / 0.93** | **0.77 / 0.99 / 0.93** |

The SecAgg+ hybrid's higher macro recall comes almost entirely from Infiltration (15 of 18 test flows
instead of 8), which is too few flows to count as a real improvement. Details:
`v2/outputs/results_hybrid_secagg.json` (written by `v2/eval_hybrid_secagg.py`).

**4. Non-IID: each attack family exists on only one client** (3 seeds, mean ± sd)

| | F1 | Macro attack recall |
|---|---|---|
| FedAvg | 0.980 ± 0.001 | 0.815 ± 0.025 |
| FedProx (μ = 0.01) | 0.979 ± 0.003 | 0.836 ± 0.031 |

Like-for-like check (seed 42, 30 rounds × 1 local epoch, validation split): the federated hybrid reaches
macro recall 0.68 (F1 0.977), while each client trained alone for the same 30 epochs reaches only
0.44 – 0.62 (F1 0.82 – 0.94).

**5. Unseen day (train Mon–Wed, threshold on Thursday, test Friday)**

| | PR-AUC | F1 | False alarms |
|---|---|---|---|
| V1 autoencoder | 0.661 | 0.782 | 11.8% |
| **Hybrid** | **0.889** | **0.815** | **6.4%** |

The classifier transfers from DoS to DDoS (82% caught). It does not catch never-seen Bot or PortScan,
and the autoencoder still covers part of that gap.

## Honest limitations

- CIC-IDS2017 is one lab capture, and the clients are partitions of it, not separate organisations.
- The supervised classifier needs labelled attacks. It learns from half of the validation split,
  because the original training split is benign-only by design.
- False alarms rise under day-to-day shift (6.4% on Friday). `/drift` detects this, and the threshold should be recalibrated.
- The optional DP-SGD extension did not reach its utility target (best 0.5805 vs 0.6255 macro recall)
  and is reported as a negative result. SecAgg+ hides each client's update from the server; it is not differential privacy.
- SecAgg+ was run for the IID setting. The attack-skew, FedProx and cross-day studies use in-process simulation.

## Quick start

**Use the live API:** open https://fl-nids-api.onrender.com/docs and choose **POST /score/summary**.
Click **Try it out**, enter your `x-api-key`, upload a CSV (or a `.zip` with one CSV) with the 68 CIC-IDS2017 flow features,
then click **Execute**.

**Run it locally (Windows):**
```powershell
cd deploy\api
powershell -ExecutionPolicy Bypass -File .\setup_and_run.ps1   # http://127.0.0.1:8080/docs
```

**Reproduce the experiments:**
```powershell
powershell -ExecutionPolicy Bypass -File run_project.ps1                          # V1
cd v2; $env:PYTHONUTF8 = "1"; .\run_network_fl.ps1 -Rounds 5 -LocalEpochs 3        # V2 SecAgg+ autoencoder
.\run_network_fl.ps1 -Model clf                                                     # V2 SecAgg+ classifier (10 x 2)
.\v2-env\Scripts\python.exe eval_hybrid_secagg.py; cd ..                           # hybrid from the SecAgg+ models
python hybrid\hybrid_fl.py --final                                                  # hybrid, IID
python hybrid\cross_day.py --final                                                  # cross-day
```

The dataset itself is not in the repo. Put the eight CIC-IDS2017 `*.pcap_ISCX.csv` files in `data/raw/`.

---

# V1 course pipeline (original documentation)

_Original title: Federated Learning for Private Anomaly Detection_

This project trains benign-only autoencoders on CIC-IDS2017 traffic, then
compares a centralized model with FedAvg across simulated clients. The final
pipeline groups feature-identical records before splitting so copies cannot
appear in different partitions.

## Run the complete project

From the `FED LEARN` folder in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File run_project.ps1
```

The script runs preprocessing, the centralized autoencoder and Isolation
Forest baselines, an IID FedAvg run, a synthetic feature-skew FedAvg run, and
the results comparison. The runner also records centralized training time and
creates three graphs in `results_grouped/plots/`: detection metrics, per-attack
recall, and training/communication cost. The environment should contain the packages used by the existing
`fl-env` virtual environment.

The runner normally writes to this project folder. To validate in a separate
output folder without replacing saved results, pass -OutputRoot with the
desired folder path. It still reads the raw CSVs and Python environment from
the project folder.

## Pipeline outputs

- `data/processed_grouped/`: benign-only training set plus validation/test sets
  with attack labels. `data_audit.json` records cleaning and split counts.
- `results_grouped/centralized.json` and `ae_centralized.pt`: centralized
  autoencoder and Isolation Forest baseline results/model.
- `results_grouped/federated_iid.json` and `ae_federated_iid.pt`: IID FedAvg.
- `results_grouped/federated_feature-skew.json` and
  `ae_federated_feature-skew.pt`: feature-skew FedAvg.
- `results_grouped/comparison.json` and `model_comparison.csv`: side-by-side
  results using the benign-validation p95 threshold.

`Preprocess.py` reads only the eight named CIC-IDS2017 source files; prediction
and evaluation CSVs in `data/raw/` are ignored. The grouped experiment removes
exact feature-and-label duplicates across source files. The capture-day
experiment retains source provenance so it can exclude feature groups that
appear on multiple days.

The earlier `data/processed/` and `results/` files are retained. The grouped
pipeline writes new output folders so you can compare the earlier row-split
experiment with the updated feature-group split.

The runner also creates client_metrics.json and client_metrics.csv with
performance across five synthetic IID and feature-skew test partitions. These
are slices of the global test set, not measurements from real client-owned
traffic.

## Capture-day holdout experiment

Run the separate day-based pipeline with:

```powershell
powershell -ExecutionPolicy Bypass -File run_capture_project.ps1
```

It trains on benign Monday-Wednesday rows, calibrates thresholds on Thursday,
and tests on Friday. It drops feature groups seen on more than one day and
records the removed group and row counts in `data/processed_capture/data_audit.json`.
For this dataset, 46,022 cross-day groups (123,829 rows) were removed. The final
partitions contain 1,178,790 training, 328,705 validation, and 479,150 test
rows, with zero feature-group overlap.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Centralized autoencoder | 0.6081 | 0.9070 | 0.7414 | 0.9209 | 0.8215 | 0.1212 |
| FedAvg, IID clients | 0.6610 | 0.9210 | 0.7287 | 0.8427 | 0.7815 | 0.1184 |
| FedAvg, feature-skew clients | 0.6148 | 0.9094 | 0.7439 | 0.9192 | 0.8223 | 0.1194 |
| Isolation Forest | 0.5024 | 0.8416 | 0.5379 | 0.3824 | 0.4470 | 0.1240 |

Metrics use the 95th percentile of benign Thursday validation scores as the
threshold. Friday false-positive rates are about 12%, indicating substantial
capture-day shift. CIC-IDS2017 provides one capture per weekday, so this is a
single temporal holdout, and the FedAvg comparison uses one seed.

## Predict on new flow records

`predict.py` loads the saved scaler, model weights, and validation threshold,
then writes an output CSV with an anomaly score and `likely_benign` or
`suspicious` prediction for each input row. The input must contain the same 68
numeric CIC flow feature columns used for training; identifier and label columns
are allowed and ignored as model inputs. Rows with missing, non-numeric, or
infinite feature values are preserved in the output and marked `not_scored`;
other rows in the same file are still scored.

From PowerShell in the project folder:

```powershell
& .\fl-env\Scripts\python.exe .\predict.py --input .\new_flows.csv
```

By default this uses the capture-day IID FedAvg model and writes
`new_flows_predictions.csv` beside the input. Choose another saved model with
`--model centralized` or `--model fedavg-feature-skew`; choose the grouped
experiment with `--experiment grouped`. `--threshold p95` is the default; `--threshold f1`
uses a validation threshold selected using attack labels and is optimistic for
deployment. Anomaly scores are not probabilities, and the prediction label does
not identify an attack family. The capture-day p95 threshold showed about a 12%
false-positive rate on Friday, so these predictions are for project evaluation,
not a deployment-ready alert policy.

For a prediction CSV that includes known `Label` values, summarize overall and
per-attack performance with:

```powershell
& .\fl-env\Scripts\python.exe .\evaluate_predictions.py --input ".\data\raw\Friday-WorkingHours-Morning.pcap_ISCX_predictions.csv"
```

This writes `<capture>_evaluation.json` and `<capture>_per_label.csv` beside the
prediction file. Rows marked `not_scored` are excluded from metrics.

## Record-level private federated training

The project includes an Opacus DP-SGD version of FedAvg. It clips each
training flow's gradient and adds calibrated Gaussian noise before client
updates are aggregated. Opacus reports an RDP privacy budget for the runs.
The original parameter sweep used `secure_mode=False` and ordinary PyTorch
pseudo-random generators, so those runs are exploratory privacy accounting.
Three later validation-only candidates used Opacus secure mode; their results
are summarized below and in `results_dp/secure_tuning/secure_summary.json`. Neither group establishes an end-to-end privacy guarantee. Even with secure mode enabled,
the current accountant covers DP-SGD on fixed preprocessed inputs only. It does
not account for data-dependent cleaning, feature selection, scaler fitting,
or release of preprocessing artifacts, so the project does not establish an
end-to-end record-level guarantee. The five clients are simulated on one
computer; secure aggregation is not implemented and this is not a real
multi-organization deployment.

Opacus' [secure RNG guidance](https://opacus.ai/docs/faq) recommends retraining
the final model with secure mode after experimentation. The published
[torchcsprng compatibility matrix](https://github.com/meta-pytorch/csprng)
lists Python 3.6-3.9. The main Windows project environment is Python 3.13.5;
secure DP has therefore been run in the separate compatible WSL environment
described below.

Run the full grouped-split privacy sweep (three seeds, IID epsilon 1/3/8, and
feature-skew epsilon 3) after `run_project.ps1` has created the grouped data
and baseline results:

```powershell
powershell -ExecutionPolicy Bypass -File run_privacy_project.ps1
```

The script writes one checkpoint and privacy report for each run beneath
`results_dp/grouped/`. It uses delta = 1 / number of benign training rows,
per-record gradient clipping at 1.0, and Opacus' RDP accountant. Review the
reported maximum client epsilon and delta; epsilon is a privacy/utility
tradeoff, and a smaller value adds stronger noise. Rerunning the complete
12-model sweep can take substantial time on CPU.

IID partitions support record-level DP-SGD accounting under ideal randomness
conditional on the fixed preprocessed inputs. Feature-skew routing depends on
feature values, so its per-client accountant is only a diagnostic. The original
12-run privacy sweep used Opacus secure mode off. The Windows `fl-env` does not
include a compatible `torchcsprng`. An isolated Ubuntu 22.04 WSL environment
is now configured at `/opt/fl-secure-env` with Python 3.9, CPU PyTorch 1.8.1,
Opacus 1.2.0, and `torchcsprng` 0.2.1. Preprocessing remains outside the
accounted mechanism.

On a new Windows setup, install the Ubuntu distribution once and build the
isolated environment with:

```powershell
wsl --install --distribution Ubuntu-22.04
powershell -ExecutionPolicy Bypass -File .\setup_secure_wsl_env.ps1
```

The setup script installs packages only inside that WSL distribution. It does
not replace the Windows `fl-env`.

Run the secure validation-only IID screen from PowerShell with:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_secure_dp_screen.ps1
```

The runner uses the separate WSL environment and writes to
`results_dp/secure_tuning/`. The secure baseline (epsilon 8, delta `8.79e-7`,
clip 0.5, learning rate 0.0005) reached validation macro attack recall 0.5805
at 9.98% benign FPR. A compact model at learning rate 0.0002 reached 0.5020 at
9.99% FPR. Both runs were validation-only and did not load the test split. The
baseline is the stronger candidate but remains below the internal 0.6255
utility screen, so no DP model is selected. Secure RNG covers DP-SGD sampling
and noise; preprocessing remains outside the privacy accountant, and secure
aggregation is not implemented.

A three-round secure validation run reached 0.5714 macro attack recall at
9.98% FPR (epsilon spent 7.9918); it was below the five-round baseline and
was not selected. Its model and metrics are saved under
`results_dp/secure_tuning/baseline_rounds3/iid/epsilon_8/seed_42/`.

`privacy_analysis.py` chooses an operating threshold using validation rows
only: maximize macro recall across attack families while keeping benign
validation false-positive rate at or below 10%. It selects the lowest IID DP
epsilon whose mean validation macro recall is within five percentage points
of the non-private baselines. Test metrics are reported after selection and
are not used to choose the model. When multiple seeds are available, seed 42
is the predesignated checkpoint for the selected epsilon rather than choosing
the best-looking seed. The comparison is on one grouped CIC-IDS2017
split, so it is an experiment rather than a general performance guarantee.

### Completed privacy sweep

The 12 planned runs (three IID seeds at each epsilon, plus three feature-skew
runs at epsilon 3) completed. At a validation false-positive budget of 10%,
the baseline validation macro attack recall averaged 0.6755. IID DP-FedAvg
validation macro recall averaged 0.5926 at epsilon 1, 0.5870 at epsilon 3,
and 0.5973 at epsilon 8. Corresponding held-out test averages were 0.5943,
0.6003, and 0.6032, with mean test FPR around 9.9%.

No tested IID epsilon met the internal five-point validation tolerance. The
first-review brief sets no minimum detection score and does not require DP, so
this is an optional extension rather than a course completion gate. The best
epsilon-8 setting was repeated across three seeds and remained below the
internal target. Later validation-only screens compared round counts, Smooth L1,
and compact/wide architectures; none beat the original MSE 64-32-16 network.
No DP model is selected. The candidate tuning screens left the test split
untouched. Detailed results are saved under `results_dp/`.
To run a particular privacy model from the command line after its output
exists:

```powershell
& .\fl-env\Scripts\python.exe .\predict.py --input .\new_flows.csv --experiment grouped --model dp-iid-e3 --threshold p95
```

To use the validation-selected model and threshold, first complete the sweep,
then run:

```powershell
& .\fl-env\Scripts\python.exe .\predict.py --input .\new_flows.csv --experiment grouped --model dp-selected --threshold validation-budget
```

### Local interactive demo

Install the project packages if needed, then launch the local interface:

```powershell
& .\fl-env\Scripts\python.exe -m pip install -r .\requirements.txt
& .\fl-env\Scripts\python.exe -m streamlit run .\app.py
```

The demo accepts a flow CSV, displays anomaly scores and flags, and downloads
the scored CSV. If a ground-truth `Label` column is present, it also displays
precision, recall, F1, and benign false-alarm rate. Files are processed on the
local machine by the app; uploaded contents are passed to the project's local
prediction script.

### Completed DP-SGD validation tuning

The optional privacy extension's tuning screens are complete. The initial
screen varied clipping norm (0.5, 1, 2) and learning rate (0.0005, 0.001) at
epsilon 8, then selected by validation macro attack recall under a 10% benign
FPR cap. Later round-count, reconstruction-loss, architecture, and three-seed
repeat screens did not meet the extension's internal five-point utility
tolerance. This tolerance is not a first-review course requirement, and no DP
model was selected. Tuning screens did not use the test split for selection.
Outputs are in `results_dp/`; the original sweep runner remains available:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_dp_tuning.ps1
```

This command reruns the original clipping/learning-rate screen and writes to
`results_dp/tuning_epsilon_8/`; it is included for reproducibility.

One additional validation-only batch-size screen (epsilon 8, seed 42, clipping
0.5, learning rate 0.0005, five rounds, three local epochs) compared batch size
1,024 with the existing 512 setting. Batch size 1,024 reached 0.5786 validation
macro attack recall at 9.98% FPR and epsilon 7.974, below the seed-42 batch-512
score of 0.6182. The test split was not loaded; no model was selected. Details:
`results_dp/tuning_batch_size/batch_1024/iid/epsilon_8/seed_42/metrics.json`.

### Threshold tradeoff for Friday morning Bot traffic

Compare candidate thresholds using the Thursday capture validation split:

```powershell
& .\fl-env\Scripts\python.exe .\threshold_analysis.py --prediction-file ".\data\raw\Friday-WorkingHours-Morning.pcap_ISCX_predictions.csv"
```

This selects percentile thresholds from Thursday benign scores (and an
additional F1 threshold using Thursday labels), then reports the held-out
Friday morning results. Thursday has no Bot examples, so it cannot support a
Bot-specific threshold. On this single Friday morning file:

| Candidate selected from Thursday | Thursday benign FPR | Friday Bot recall | Friday benign FPR |
|---|---:|---:|---:|
| Benign p99 | 1.0% | 0.0% | 0.39% |
| Benign p95 (current default) | 5.0% | 1.74% | 3.04% |
| Benign p90 | 10.0% | 27.3% | 8.65% |
| Benign p80 | 20.0% | 56.2% | 18.82% |
| F1-optimal on Thursday labels | 30.78% | 63.8% | 28.76% |

Lower thresholds catch more Bot flows but also flag more benign flows. These
results show a threshold tradeoff, not a proven fix: Friday is one held-out
capture and Bot was absent from Thursday validation. The default remains p95
until there is a representative validation set and an acceptable false-alarm
target.

### Capture-day model comparison on Friday morning

Compare all three saved models using model-specific thresholds selected from
Thursday validation only:

```powershell
& .\fl-env\Scripts\python.exe .\compare_models_capture.py --raw-test-file ".\data\raw\Friday-WorkingHours-Morning.pcap_ISCX.csv"
```

At p95, the centralized autoencoder flagged 534/1,956 Bot flows (27.3% recall)
and 6,948/188,955 benign flows (3.68% false-positive rate). IID FedAvg flagged
34 Bot flows (1.74% recall) and 5,753 benign flows (3.04% FPR). Feature-skew
FedAvg flagged 4 Bot flows (0.20% recall) and 7,115 benign flows (3.77% FPR).
At p90, the three models had similar Bot recall (27.1%-27.4%) with benign FPR
from 8.65%-9.18%.

On this file, the centralized model gives a better Bot recall/false-alarm
tradeoff at p95. This is a Bot-only Friday morning slice and does not establish
that the centralized model is best across the complete Friday test set or
other networks. Results are saved under `results_capture/model_comparison/`.

## Final grouped-split results

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | Fit Time (CPU) | Comm Est. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Centralized autoencoder | 0.9700 | 0.9846 | 0.8934 | 0.9351 | 0.9138 | 0.0495 | 277.4 s | — |
| FedAvg, IID clients | 0.9527 | 0.9773 | 0.8830 | 0.8469 | 0.8645 | 0.0498 | 269.9 s | 2.82 MB |
| FedAvg, feature-skew clients | 0.9360 | 0.9721 | 0.8806 | 0.8294 | 0.8542 | 0.0498 | 194.7 s | 2.82 MB |
| Isolation Forest | 0.6617 | 0.9041 | 0.5660 | 0.1457 | 0.2317 | 0.0495 | 1.3 s | — |

Thresholds are selected on validation data; test data are used for the listed
metrics. The F1-based threshold, which uses attack labels on validation data,
is also recorded in each model's JSON results.

## Experimental setup and limits

- 68 numeric flow features; autoencoder architecture 68 → 64 → 32 → 16 →
  32 → 64 → 68 (decoder mirrors the encoder).
- FedAvg settings: five clients, five rounds, three local epochs per round,
  batch size 512, Adam learning rate 0.001, seed 42.
- IID clients have near-equal benign row counts. Feature skew is a synthetic
  random-projection/Dirichlet partition (`alpha=0.3`), not real organization
  traffic.
- Client training is simulated on one CPU machine. Raw rows are not sent in
  the simulation, but non-private model updates are unprotected and there is no
  secure aggregation. The exploratory Opacus sweep used secure mode off; three
  later validation-only candidates used secure RNG for DP-SGD. Their accounting
  excludes data-dependent preprocessing and artifact release, so they do not
  establish end-to-end privacy.
- The grouped split is random by feature group. The capture-day holdout measures
  one later-day shift; neither split establishes performance across independent
  networks or many collection periods. Only one seed has been run.
- \`results/\` and \`data/processed/\` are retained from the earlier record-level
  split; use \`results_grouped/\` and \`data/processed_grouped/\` for the current
  final project run.
- Results are weak for some attack families, especially SSH-Patator and web
  attacks; review per-attack recalls in the JSON files before drawing broad
  conclusions.

### DP-FedAvg round-count screen

With epsilon 8, clipping norm 0.5, learning rate 0.0005, three local epochs,
and batch size 512, seed-42 validation macro attack recall at a 10% FPR cap was
0.6013 for 3 rounds, 0.6182 for 5 rounds, and 0.6150 for 8 rounds. The 5-round
setting's three-seed mean was 0.5832 (SD 0.0343), below the 0.6255 target. No
model was selected; test data was not loaded for this screen. See
`results_dp/tuning_rounds/rounds_summary.json` and `tune_dp_rounds.py`.

### DP reconstruction-loss screen

The DP trainer supports MSE and Smooth L1 reconstruction losses. In a validation-
only seed-42 comparison at epsilon 8, five rounds, three local epochs, learning
rate 0.0005, and clipping norm 0.5, MSE reached 0.6182 macro attack recall at
9.96% FPR; Smooth L1 (beta 0.1) reached 0.4797 at 9.99% FPR. Smooth L1 was
worse, so no new model was selected. The held-out test split was not loaded.
Details are in `results_dp/tuning_loss/loss_summary.json`; runner:
`tune_dp_loss.py`.

### DP autoencoder architecture screen

The DP trainer supports compact 32-16-8 and wide 128-64-32 bottlenecks alongside
the baseline 64-32-16 network; `predict.py` reads the saved layer sizes. In the
validation-only seed-42 screen at epsilon 8, baseline reached 0.6182 macro
attack recall at 9.96% FPR, compact reached 0.5626 at 9.97%, and wide reached
0.5783 at 9.97%. The original architecture performed best, but did not meet the
three-seed utility target. Test data was not loaded. See
`results_dp/tuning_architecture/architecture_summary.json` and
`tune_dp_architecture.py`.

## Closeout & verification

Run the read-only health check from PowerShell in the project folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\check_project.ps1
```

For the full project walkthrough, frozen results summary, rerun commands, and
viva Q&A, see `FINAL_WALKTHROUGH.md`. For the machine-readable summary of the
three secure-RNG validation-only runs, see
`results_dp/secure_tuning/secure_summary.json`.
