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

## Current model (in `artifacts\`, frozen 20 Dec 2026)

**FedAvg-IID V1 model** (`results_grouped\ae_federated_iid.pt`; 5 clients, 5 rounds, 3 local epochs) served with the
**Phase 2 Log1p norm-residual scorer**. The threshold is set at **1% FPR on benign validation rows only**.

| Grouped test split (547,392 rows, evaluated once) | V1 (MSE, p95) | **Deployed (Log1p, 1% val FPR)** |
|---|---|---|
| PR-AUC | 0.9527 | **0.9622** |
| F1 | 0.8645 | **0.8705** |
| Precision | 0.8830 | **0.9714** |
| Recall | 0.8469 | 0.7886 |
| False-positive rate | 4.98% | **1.03%** |

The deployed version has about 5x fewer false alarms than V1, with slightly better F1.

How it was verified:

- Preprocessing (signed log1p, StandardScaler, clip ±5) and MSE scores match V1 `predict.py` on 2,000 raw Friday rows (`tests\test_parity.py`).
- The full Friday-morning CSV (191,033 rows) scores in about 7 s, with 0.78% benign false alarms. 122 invalid rows come back `not_scored`.

**Why V1 FedAvg-IID and not the v2 SecAgg+ model?** The 5-round Flower + SecAgg+ run (20 Dec) matches V1
at the old p95 operating point (test PR-AUC 0.9521, F1 0.8682). At the deployed 1% FPR operating point, though,
it scored lower on **validation**: F1 0.804 vs 0.871. The choice was made on validation, so V1 is the default.
The SecAgg+ bundle is frozen in `artifacts_v2_secagg\` (grouped test, reporting only: PR-AUC 0.9589, F1 0.8049 at 1.01% FPR).
To serve it instead: `$env:FLNIDS_ARTIFACTS = "$PWD\artifacts_v2_secagg"`, then start the API.

**Known weakness at this operating point:** Bot, FTP/SSH-Patator and Web attacks have near-zero recall
(per-attack recall is listed under `/model-info`). That's the next modelling target. It isn't a serving bug.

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

To serve a different model, e.g. the v2 Flower + SecAgg+ model once its 5-round run is final:

```powershell
.\setup_and_run.ps1 -Refreeze -Model ..\..\v2\outputs\ae_fedavg_secagg.pt -Name fedavg-secagg-v2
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

- Raw CIC-IDS2017 headers with leading spaces are accepted.
- Rows with missing or infinite values come back as `not_scored`. The rest of the batch is still scored.
- Missing feature columns return HTTP 422 with the list of columns.

## What the outputs mean

- **`anomaly_score`**: the Phase 2 Log1p norm-residual score by default (MSE if frozen with `-Scorer mse`). Higher means less like normal traffic.
- **`benign_percentile`**: the share of benign validation traffic that scored lower. 0.995 means "more unusual than 99.5% of normal flows". It is calibrated using benign traffic only and is **not** an attack probability.
- **`prediction`**: `suspicious` if the score is at or above the threshold. The threshold is set on benign validation rows at the target FPR (1% by default).

## Drift monitoring

`/drift` compares a batch with the training reference using the PSI per feature:

- below 0.1: stable
- 0.1 to 0.25: moderate drift
- above 0.25: major drift

It also reports `alert_rate_ratio`, the flag rate divided by the design FPR. On mostly
benign traffic, a ratio well above 1 is the Friday-style shift you found in Phase 2.
That is the signal to recalibrate.

## Deploying it

Docker (any machine):

```bash
docker build -t fl-nids-api .
docker run -p 8000:8000 -e FLNIDS_API_KEY=change-me fl-nids-api
# or: docker compose up --build
```

Hosted options, all of which run the same image:

- **Render or Railway**: connect the GitHub repo and pick Docker. The service listens on port 8000.
- **Hugging Face Spaces (Docker SDK)**: add `app_port: 8000` to the Space's README front-matter.
- **Azure Container Apps / AWS App Runner**: push the image to a registry and deploy it.

Commit `artifacts\` (about 0.5 MB) so the image is self-contained. Never commit data or parquet files.

CI (`.github/workflows/ci.yml`) runs the tests on every push, then builds the image and smoke-tests `/health`.

## Layout

```
app/      main.py (API) · service.py (bundle loader) · model.py · preprocess.py · scoring.py · drift.py
tools/    fit_artifacts.py (freeze a model) · evaluate_bundle.py (one-time test report) · make_demo_artifacts.py (synthetic, tests)
tests/    test_core.py · test_api.py · test_parity.py (vs V1 predict.py)
```

## Honest scope

- This serves one global model. Federated *training* stays in `v2/` (Flower + SecAgg+ over TLS).
- The detector flags anomalies; it doesn't name the attack type.
- The threshold and calibration come from benign validation traffic of one dataset
  (CIC-IDS2017). For a new network, re-run `fit_artifacts.py` on that network's benign traffic.
- Authentication is optional: set the `FLNIDS_API_KEY` env var and the scoring endpoints then require an `X-API-Key` header (`/health` stays open). Always set it on a public host.
