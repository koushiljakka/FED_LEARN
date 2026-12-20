"""Parity with V1 predict.py. Runs only when the real files are present.

1. Score a few hundred rows with V1:
     & ..\\..\\fl-env\\Scripts\\python.exe ..\\..\\predict.py --input golden_in.csv `
         --experiment grouped --model fedavg-iid --threshold p95 --output golden_out.csv
2. Point these env vars at the files and run pytest:
     $env:FLNIDS_PARITY_ARTIFACTS = "artifacts"
     $env:FLNIDS_PARITY_CSV = "golden_out.csv"

If this fails, the bundle's activations or pre_transform don't match baseline.py.
"""
import os

import numpy as np
import pandas as pd
import pytest

ART = os.environ.get("FLNIDS_PARITY_ARTIFACTS")
CSV = os.environ.get("FLNIDS_PARITY_CSV")


@pytest.mark.skipif(not (ART and CSV), reason="set FLNIDS_PARITY_ARTIFACTS and FLNIDS_PARITY_CSV")
def test_mse_scores_match_predict_py():
    from app.service import Detector

    det = Detector(ART)
    det.scorer = "mse"  # predict.py uses plain MSE
    golden = pd.read_csv(CSV, low_memory=False)
    score_col = next(c for c in golden.columns if "score" in c.lower())
    ours, _ = det.score_frame(golden)
    ok = ours["prediction"].ne("not_scored").to_numpy()
    np.testing.assert_allclose(ours["anomaly_score"].to_numpy()[ok],
                               golden[score_col].to_numpy(float)[ok], rtol=1e-4, atol=1e-6)
