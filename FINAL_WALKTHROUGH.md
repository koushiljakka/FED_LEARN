# Final Project Walkthrough & Reproduction Guide

**Project:** Federated Learning for Privacy-Preserving Network Anomaly Detection (CIC-IDS2017)  
**Closeout date:** 18 December 2026  
**Status:** Core project frozen and complete; optional DP-SGD extension closed as unresolved (no DP model selected).

---

## 1. End-to-End Architecture

```text
CIC-IDS2017 raw CSVs (8 named files in data/raw/)
  -> Preprocess.py        (clean, dedupe, remove conflicting labels, split with 0 feature-group overlap)
  -> baseline.py          (centralized autoencoder + Isolation Forest baselines)
  -> federated.py         (5-client benign-only FedAvg: IID & feature-skew alpha=0.3)
  -> compare_results.py   (JSON/CSV metrics at validation benign p95 & f1 thresholds)
  -> client_analysis.py   (synthetic 5-partition test sensitivity check)
  -> plot_results.py      (detection, per-attack recall, runtime & communication plots)
  -> predict.py / app.py  (CLI & local Streamlit CSV scoring demo)

Optional extension (separate outputs under results_dp/):
  -> federated_dp.py      (Opacus DP-SGD FedAvg with RDP privacy accounting)
  -> privacy_analysis.py  (validation-only epsilon/threshold selection @ <=10% benign FPR)
  -> run_secure_dp_screen.ps1 (WSL Ubuntu 22.04 Python 3.9 + torchcsprng secure-RNG runner)
```

---

## 2. Data Pipeline (`Preprocess.py`)

- **Source:** Reads only the 8 named CIC-IDS2017 CSVs inside `data/raw/` (ignores generated prediction/eval CSVs).
- **Grouped split (canonical, `data/processed_grouped/`):**
  - 2,830,743 raw rows → 2,867 invalid removed → 594,712 exact full-row duplicates removed → 270 conflicting feature groups (540 rows) removed → **2,232,624 rows**, **68 numeric features**.
  - Identical feature vectors are hashed and kept in one split (**0 overlap** between train/val/test).
  - Train: 1,137,841 benign rows only. Val: 547,391 rows (168,111 attacks). Test: 547,392 rows (168,111 attacks).
- **Capture-day holdout (`data/processed_capture/`):**
  - Trains on benign Mon–Wed (1,178,790), validates on Thu (328,705 w/ 2,179 attacks), tests on Fri (479,150 w/ 131,273 attacks). Removes 46,022 cross-day feature groups (123,829 rows), **0 overlap**.

---

## 3. Model, FedAvg & Thresholding

- **Autoencoder:** `68 → 64 → 32 → 16 → 32 → 64 → 68` (14,100 parameters), trained only on benign traffic with MSE reconstruction loss. Anomalies produce higher reconstruction error.
- **FedAvg (`federated.py`):** 5 simulated clients, 5 rounds, 3 local epochs/round, batch size 512, Adam LR `0.001`, seed `42`.
  - **IID:** Balanced random split of benign rows (~227.6k rows/client).
  - **Feature-skew:** Random-projection bins allocated via Dirichlet (`α = 0.3`; 148k–335k rows/client).
  - **Communication:** `14,100 params × 4 bytes × 2 (up+down) × 5 clients × 5 rounds = 2.82 MB` per run (weights only, excluding transport overhead).
- **Thresholds:** Calibrated strictly on **validation** data:
  - Default `p95`: 95th percentile of benign validation reconstruction errors (no attack labels used).
  - Diagnostic `f1`: maximizes validation F1 (uses attack labels; optimistic).

---

## 4. Frozen Final Results

### A. Canonical Grouped Split (Test set, benign `p95` threshold)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | Fit Time (CPU) | Comm Est. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Centralized Autoencoder | 0.9700 | 0.9846 | 0.8934 | 0.9351 | 0.9138 | 0.0495 | 277.4 s | — |
| FedAvg (IID) | 0.9527 | 0.9773 | 0.8830 | 0.8469 | 0.8645 | 0.0498 | 269.9 s | 2.82 MB |
| FedAvg (Feature-Skew) | 0.9360 | 0.9721 | 0.8806 | 0.8294 | 0.8542 | 0.0498 | 194.7 s | 2.82 MB |
| Isolation Forest | 0.6617 | 0.9041 | 0.5660 | 0.1457 | 0.2317 | 0.0495 | 1.3 s | — |

**Key takeaway:** FedAvg stays close to the centralized autoencoder while keeping raw data local in simulation (~2.82 MB weight transfer). Weak attack families remain hard at `p95` on IID FedAvg: FTP-Patator (0.7%), SSH-Patator (1.1%), Web Attack - Brute Force (5.6%), and Bot (3.0%).

### B. Capture-Day Holdout (Thursday `p95` → Friday test)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Centralized Autoencoder | 0.6081 | 0.9070 | 0.7414 | 0.9209 | 0.8215 | 0.1212 |
| FedAvg (IID) | 0.6610 | 0.9210 | 0.7287 | 0.8427 | 0.7815 | 0.1184 |
| FedAvg (Feature-Skew) | 0.6148 | 0.9094 | 0.7439 | 0.9192 | 0.8223 | 0.1194 |
| Isolation Forest | 0.5024 | 0.8416 | 0.5379 | 0.3824 | 0.4470 | 0.1240 |

**Key takeaway:** Friday FPR rises to ~12% (vs. 5% on Thursday), showing substantial day-to-day traffic shift.

### C. Optional DP-SGD Privacy Extension (Closed — No Model Selected)

- **Selection rule (validation-only):** Maximize macro attack recall at ≤ 10% benign FPR; require within 5 points of non-private baseline mean (`0.6755 − 0.05 = 0.6255`).
- **Non-secure 12-run sweep (`results_dp/grouped/`):** Mean val macro recall was `0.5926` (`ε = 1`), `0.5870` (`ε = 3`), `0.5973` (`ε = 8`). None qualified.
- **Validation-only tuning (test split untouched):** Best single seed-42 score was `0.6182` (`clip=0.5`, `lr=0.0005`, `5 rounds`, `batch=512`, `MSE`, `64-32-16`); 3-seed mean was **`0.5832` (SD `0.0343`)**. Alternative rounds (3/8), Smooth L1 (`0.4797`), compact/wide architectures (`0.5626`/`0.5783`), and batch 1,024 (`0.5786`) all scored lower.
- **Secure-RNG WSL runs (`results_dp/secure_tuning/secure_summary.json`, `secure_mode=True`, `δ = 8.79e-7`):**
  - Baseline, 5 rounds, LR `0.0005`: **`0.5805`** @ 9.98% FPR (`ε = 7.9949`)
  - Baseline, 3 rounds, LR `0.0005`: **`0.5714`** @ 9.98% FPR (`ε = 7.9918`)
  - Compact, 5 rounds, LR `0.0002`: **`0.5020`** @ 9.99% FPR (`ε = 7.9949`)
  - `baseline_lr001`: excluded (WSL stopped responding before saving).
- **Important privacy limits:**
  - Single-PC simulation; **no secure aggregation**; non-private FedAvg updates are unprotected.
  - DP-SGD accounting covers **fixed preprocessed tensors only** (excludes cleaning, feature selection, scaler fitting, and artifact release) — **not** an end-to-end record-level guarantee.

---

## 5. How to Verify & Rerun Everything

Run these commands from `c:\Users\koush\Desktop\VIT\FED LEARN` in PowerShell:

```powershell
# 1. Read-only health check (verifies files, 0 overlap, secure DP metadata, predict.py --help)
powershell -ExecutionPolicy Bypass -File .\check_project.ps1

# 2. Reproduce grouped-split pipeline safely in a separate folder
powershell -ExecutionPolicy Bypass -File .\run_project.ps1 -OutputRoot .\repro_check

# 3. Reproduce capture-day holdout pipeline
powershell -ExecutionPolicy Bypass -File .\run_capture_project.ps1

# 4. Run prediction CLI on a flow CSV
& .\fl-env\Scripts\python.exe .\predict.py --input .\new_flows.csv --experiment grouped --model fedavg-iid --threshold p95

# 5. Launch local Streamlit demo
& .\fl-env\Scripts\python.exe -m streamlit run .\app.py
```

---

## 6. Viva / Defense Cheat Sheet (Quick Answers)

- **Why benign-only training?** In real networks, new/zero-day attacks aren't known in advance. Training an autoencoder only on normal traffic lets it flag unfamiliar patterns via high reconstruction error.
- **Why feature-group splitting?** Standard random row splits leak duplicate flow records between train and test, inflating accuracy. Grouping identical feature rows ensures zero overlap.
- **Why didn't DP-SGD beat the threshold?** Per-record gradient clipping + Gaussian noise at `ε ≈ 8` hurts subtle/minority attack families (e.g., SSH-Patator, Web Attacks), keeping macro recall below the internal `0.6255` target. Reporting this honestly as a privacy–utility gap is stronger than tuning on test data.
- **Is it ready for real deployment?** No — it is a single-machine academic prototype without secure aggregation, showing ~12% FPR on cross-day traffic and weak recall on low-error attacks like SSH-Patator and Web Attacks.
