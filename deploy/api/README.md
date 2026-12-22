# FL-NIDS scoring API (FED LEARN, Phase 3)

A production-style serving layer for the federated autoencoder intrusion detector.
It loads a **frozen model bundle** and exposes it as a REST API, with input
validation, calibrated scores, drift monitoring, tests, Docker and CI.

It is a separate folder. It reads V1/v2 models and data **read-only** and never
writes to them.

```
FED LEARN\
  results_grouped\  data\  v2\  ...      (unchanged)
  deploy\
    streamlit_demo\                      (existing)
    api\                                 <- this folder
```

## Current model (in `artifacts\`, v4.0 hybrid, frozen 22 Dec 2026)

**Hybrid federated detector, both parts trained with Flower over TLS + SecAgg+** (5 SuperNodes, IID):

- **Autoencoder:** `v2\outputs\ae_fedavg_secagg.pt` (5 rounds x 3 local epochs), trained on benign traffic only. It flags anything unusual, including unseen attacks.
- **Classifier:** a FedAvg MLP, `v2\outputs\clf_fedavg_secagg.pt` (10 rounds x 2 local epochs). It recognises known attack families.

Each score becomes its percentile among benign validation flows. A flow is `suspicious` when
the larger of the two percentiles passes the threshold. The threshold is set at **1% FPR on benign
validation rows that the classifier never trained on** (the val_select half).

| Grouped test (547,392 rows, evaluated once) | V1 AE (MSE, p95) | Hybrid, simulated FedAvg (v3.0) | **Hybrid, SecAgg+ (v4.0, served)** |
|---|---|---|---|
| PR-AUC | 0.9527 | 0.9988 | **0.9988** |
| F1 | 0.8645 | 0.9854 | **0.9852** |
| Recall | 0.847 | 0.993 | **0.993** |
| False-positive rate | 4.98% | 1.00% | **1.00%** |
| Bot / FTP-Patator / SSH-Patator | – | 0.77 / 0.99 / 0.93 | **0.77 / 0.99 / 0.93** |

Every flagged row has a `detected_by` column (`autoencoder`, `classifier` or `both`), so you can
see which part caught it.

**Limits:**

- **Cross-day test** (train Mon–Wed, test Friday once; `hybrid\cross_day.py`): PR-AUC 0.889, F1 0.815, FPR 6.4%.
  The classifier generalises DoS to DDoS, but not to never-seen Bot or PortScan.
- The FPR under day shift rises above 1%. Watch `/drift` and re-calibrate on recent benign traffic.
- Rare classes stay weak: Web SQL injection 0.18 on test; Infiltration (18 test flows) is 0.83, too few flows to trust.

Earlier bundles are kept: `artifacts_hybrid_sim\` (v3.0 hybrid, simulated FedAvg), `artifacts_ae_only\`
(V1 autoencoder only) and `artifacts_v2_secagg\` (SecAgg+ autoencoder only). To serve one of them, set
`$env:FLNIDS_ARTIFACTS` to its folder before starting.

How the hybrid was verified:

- Preprocessing and autoencoder scoring still match V1 `predict.py` (`tests\test_parity.py`, run on `artifacts_ae_only\`).
- The full Friday-morning CSV scores in about 8 s with 0.76% benign false alarms.

## Quick start (Windows)

```powershell
cd "C:\Users\koush\Desktop\VIT\FED LEARN\deploy\api"
powershell -ExecutionPolicy Bypass -File .\setup_and_run.ps1
```

The script runs five steps:

1. Builds `api-env`, pinned to fl-env's torch / scikit-learn / numpy / pandas versions.
2. Runs the test suite.
3. Uses the frozen bundle in `artifacts\`.
4. Runs the parity check against `predict.py`.
5. Serves on http://127.0.0.1:8080. Interactive docs are at `/docs`. Port 8000 is left free for the Flower SuperLink; use `-Port` to change it.

To rebuild a bundle:

```powershell
# served bundle (defaults: SecAgg+ autoencoder + SecAgg+ classifier):
.\setup_and_run.ps1 -Refreeze
# previous simulated-FedAvg hybrid:
.\setup_and_run.ps1 -Refreeze -Model ..\..\results_grouped\ae_federated_iid.pt -Classifier ..\..\results_hybrid\iid\clf_fedavg.pt -Name hybrid-fedavg-iid -Version v3.0
```

`-Refreeze` rebuilds `artifacts\`. It fits the scorer, calibration, threshold and drift reference on benign
train/val rows, then evaluates once on the grouped test split for the model card.
Other options: `-Scorer mse` uses the V1 scorer, and `-TargetFpr 0.05` sets the V1 operating point.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and whether the model loaded |
| GET | `/model-info` | Model card: scorer, threshold, operating point, validation metrics |
| POST | `/score` | JSON `{"records": [{feature: value, ...}]}`, up to 10k rows |
| POST | `/score/summary` | Upload a CSV and get the results as JSON in the page: counts, per-label table (if the CSV has `Label`), detection metrics, `detected_by`, top suspicious rows |
| POST | `/score/csv` | Upload a CSV and get it back with `anomaly_score`, `benign_percentile`, `prediction` |
| POST | `/drift` | Upload a CSV and get a per-feature PSI drift report plus alert rate vs design FPR |
| GET | `/stats` | Running totals since start-up |

```powershell
curl.exe -F "file=@..\..\data\raw\Friday-WorkingHours-Morning.pcap_ISCX.csv" `
  http://127.0.0.1:8080/score/csv -o friday_scored.csv
curl.exe -F "file=@..\..\data\raw\Friday-WorkingHours-Morning.pcap_ISCX.csv" `
  http://127.0.0.1:8080/drift
```

How the input is handled:

- **Compressed uploads:** `.zip` (one CSV inside) and `.csv.gz` files are decompressed on the fly. The upload limit applies to the compressed size, so big CIC-IDS2017 day files (Wednesday is 225 MB) fit as a zip of about 60 MB.

- Raw CIC-IDS2017 headers with leading spaces are accepted.
- Rows with missing or infinite values come back as `not_scored`. The rest of the batch is still scored.
- Missing feature columns return HTTP 422 with the list of columns.

## What the outputs mean

- **`anomaly_score`**: the Phase 2 Log1p norm-residual score by default (MSE if frozen with `-Scorer mse`). Higher means less like normal traffic.
- **`benign_percentile`**: the share of benign validation traffic that scored lower. 0.995 means "more unusual than 99.5% of normal flows". It is calibrated using benign traffic only and is **not** an attack probability.
- **`attack_probability` / `attack_percentile`** (hybrid only): the federated classifier's output and its benign-validation percentile.
- **`prediction`**: `suspicious` when the decision score (the max of the two percentiles in hybrid mode) is at or above the threshold. The threshold is set on benign validation rows at the target FPR (1% by default).
- **`detected_by`** (hybrid only): which part flagged the row.

## Drift monitoring

`/drift` compares a batch with the training reference using the PSI per feature:

- below 0.1: stable
- 0.1 to 0.25: moderate drift
- above 0.25: major drift

It also reports `alert_rate_ratio`, the flag rate divided by the design FPR. On mostly
benign traffic, a ratio well above 1 is the Friday-style shift you found in Phase 2.
That is the signal to recalibrate.

## Deploying it

The deployed image is **torch-free**. `tools/fit_artifacts.py` exports both networks to
`.npz`, and `app/npnet.py` runs them with numpy (`tests/test_core.py` checks they match torch).
This makes the image much smaller. Uploads are read straight from the spooled
upload file in 5k-row chunks, so peak memory for the full 191k-row Friday CSV is about 210 MB
(`/drift` samples at most 20k rows and peaks at about 270 MB). This fits the 512 MB free plan.

Docker (any machine):

```bash
docker build -t fl-nids-api .
docker run -p 8000:8000 -e FLNIDS_API_KEY=change-me fl-nids-api
```

**Render.** `render.yaml` at the repo root is a Render Blueprint. It builds `deploy/api/Dockerfile`
on the free plan and checks `/health`. It generates a random `FLNIDS_API_KEY`, which you can see in the
Render dashboard under Environment. It caps uploads at 60 MB and redeploys only when `deploy/api/**` changes.
In Render, choose New → Blueprint → pick the `FED_LEARN` repo → Apply.

Free-plan notes: the service sleeps when idle, and the first request after that is slow.

Environment variables:

- `FLNIDS_API_KEY`: if set, the scoring endpoints need an `X-API-Key` header.
- `FLNIDS_MAX_UPLOAD_MB`: upload limit (default 200).
- `FLNIDS_ARTIFACTS`: which bundle folder to serve.
- `PORT` and `WEB_CONCURRENCY`: server settings.

CI (`.github/workflows/api-ci.yml` at the repo root) runs the tests, then builds the image and smoke-tests `/health`.

## Layout

```
app/      main.py (API) · service.py (bundle loader) · npnet.py (numpy inference) · model.py (torch, tools only) · preprocess.py · scoring.py · drift.py
tools/    fit_artifacts.py (freeze a model; --classifier for hybrid) · evaluate_bundle.py (one-time test report) · make_demo_artifacts.py (synthetic, tests)
tests/    test_core.py · test_api.py · test_parity.py (vs V1 predict.py)
```

## Honest scope

- This serves one global model. Federated *training* stays in `v2/` (Flower + SecAgg+ over TLS).
- The detector flags anomalies; it doesn't name the attack type.
- The threshold and calibration come from benign validation traffic of one dataset
  (CIC-IDS2017). For a new network, re-run `fit_artifacts.py` on that network's benign traffic.
- Authentication is optional: set the `FLNIDS_API_KEY` env var and the scoring endpoints then require an `X-API-Key` header (`/health` stays open). Always set it on a public host.
