# V2 Phase 1 — Real Federated Learning with Flower (`flwr`) + SecAgg+

This folder is completely isolated from the verified V1 VIT submission. It reads
`../data/processed_grouped/` **read-only** and writes all outputs under `v2/outputs/`.

## What Changed vs. V1
- **Real FL framework:** Replaced the single-script Python loop with **Flower (`flwr`)** `ServerApp` / `ClientApp` architecture.
- **Cryptographic Secure Aggregation (`SecAgg+`):** Enabled `SecAggPlusWorkflow` (server) + `secaggplus_mod` (clients). Individual client model updates are masked via Shamir secret sharing and quantized integer arithmetic so the server only observes the **aggregated sum**.
- **Weight scaling for CIC-IDS2017:** Each client scales `num_examples` by `1 / 1000` (`~228` for IID) so weights stay safely inside `SecAgg+` `max_weight=1000.0` while preserving exact FedAvg proportions (`<0.2%` rounding difference).
- **Network + TLS ready:** Includes a self-signed TLS cert generator so you can run a real `flower-superlink` server and separate `flower-supernode` client processes over encrypted gRPC.

---

## 1. Run Real Multi-Process Networked FL over HTTPS/TLS + SecAgg+ (Recommended)

Works natively on Windows Python 3.13 with **no Ray required**. Uses `flower-superlink` + 5 independent `flower-supernode` processes over local HTTPS/TLS (`v2/certs/`, generated automatically in pure Python via `generate_tls_certs.py`) and keeps all Flower state isolated inside `v2/.flwr/`.

```powershell
cd "c:\Users\koush\Desktop\VIT\FED LEARN\v2"

# Quick 1-round, 1-epoch smoke test (already verified!)
powershell -ExecutionPolicy Bypass -File .\run_network_fl.ps1 -Rounds 1 -LocalEpochs 1

# Full 5-round, 3-epoch benchmark matching V1 hyperparameters
powershell -ExecutionPolicy Bypass -File .\run_network_fl.ps1 -Rounds 5 -LocalEpochs 3

# Optional ablation: plain FedAvg (SecAgg+ disabled)
powershell -ExecutionPolicy Bypass -File .\run_network_fl.ps1 -Rounds 5 -LocalEpochs 3 -Plain

# Feature-skew partition (Dirichlet alpha=0.3)
powershell -ExecutionPolicy Bypass -File .\run_network_fl.ps1 -Rounds 5 -LocalEpochs 3 -Partition feature-skew
```

Outputs are saved to `v2/outputs/ae_fedavg_secagg.pt` and `v2/outputs/results_secagg.json` (or `*_plain.*` with `-Plain`). Per-process logs are written under `v2/logs/`.

### Verified Smoke Test (`1 round, 1 local epoch, 5 SuperNodes, HTTPS/TLS + SecAgg+`)
- `5/5` clients completed with `0` failures in `185.25s`
- **PR-AUC:** `0.8558` | **ROC-AUC:** `0.9465`
- **p95 F1:** `0.8290` | **p95 Precision:** `0.8757` | **p95 Recall:** `0.7871` | **p95 FPR:** `0.0495`

---

## 2. Environment Setup (already created at `v2/v2-env`)

```powershell
cd "c:\Users\koush\Desktop\VIT\FED LEARN\v2"
python -m venv v2-env
.\v2-env\Scripts\Activate.ps1
pip install -e .
```

*(Note: `run_sim.py` / Ray simulation requires `flwr[simulation]` / Ray, which is not installed in `v2-env` on Windows Python 3.13; use `run_network_fl.ps1` instead for real multi-process execution.)*

---

## 3. Manual Multi-Terminal TLS Run

Generate TLS certs once (no OpenSSL needed):
```powershell
.\v2-env\Scripts\python.exe .\generate_tls_certs.py
```

If starting manually with Flower `1.47+`, add `v2\v2-env\Scripts` to `PATH`, set `PYTHONUTF8=1` and `FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1`, and pass `--host 127.0.0.1 --port 8000 --ssl-certfile certs\server.pem --ssl-keyfile certs\server.key --ssl-ca-certfile certs\ca.crt` to `flower-superlink` (and `--superlink 127.0.0.1:8000 --root-certificates certs\ca.crt` with unique `--port 9094..9098` to each `flower-supernode`).

---

## Honest Security Scope (What SecAgg+ Covers vs. Doesn't)
- **Protected:** Transport encryption (TLS) + individual client model updates masked from the central server during aggregation (**SecAgg+**).
- **Not yet protected (upcoming phases):**
  - **Phase 2:** Lower cross-day Friday FPR (`~12%` → target `≤ 1–2%`), probability calibration, and stronger detection on SSH-Patator / Web Attacks / Bot.
  - **Phase 3:** Production **FastAPI + Docker** serving, drift monitoring, and automated `pytest` CI suite.
  - **Phase 4:** Properly scoped end-to-end DP (including DP preprocessing/quantiles) to protect against inference attacks on the released global model, plus Byzantine/poisoning defenses.
