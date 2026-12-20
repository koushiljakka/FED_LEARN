import io

import numpy as np
import pandas as pd


def _sample(demo_bundle, n=50):
    return pd.read_csv(demo_bundle["sample_csv"]).head(n)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["n_features"] == 68
    assert info["layer_sizes"] == [68, 64, 32, 16, 32, 64, 68]
    assert info["scorer"] == "log1p_norm_residual"
    assert info["calibrated"] and info["drift_monitoring"]


def test_score_json(client, demo_bundle):
    df = _sample(demo_bundle).drop(columns=["Label"])
    r = client.post("/score", json={"records": df.to_dict(orient="records")})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["rows"] == len(df)
    assert body["summary"]["scored"] == len(df)
    for row in body["results"]:
        assert row["prediction"] in {"suspicious", "likely_benign"}
        assert 0.0 <= row["benign_percentile"] <= 1.0


def test_attacks_score_higher(client, demo_bundle):
    df = pd.read_csv(demo_bundle["sample_csv"])
    labels = df.pop("Label").ne("BENIGN").to_numpy()
    res = client.post("/score", json={"records": df.to_dict(orient="records")}).json()["results"]
    s = np.array([r["anomaly_score"] for r in res])
    assert s[labels].mean() > s[~labels].mean()


def test_bad_rows_are_not_scored(client, demo_bundle):
    df = _sample(demo_bundle, 10).drop(columns=["Label"])
    df.iloc[0, 0] = np.inf
    df.iloc[1, 3] = np.nan
    csv = df.to_csv(index=False).replace("inf", "Infinity")
    r = client.post("/score/csv", files={"file": ("flows.csv", csv, "text/csv")})
    assert r.status_code == 200
    out = pd.read_csv(io.StringIO(r.text))
    assert list(out["prediction"][:2]) == ["not_scored", "not_scored"]
    assert r.headers["X-Not-Scored"] == "2"
    assert out["prediction"][2:].isin(["suspicious", "likely_benign"]).all()


def test_cic_header_spaces_accepted(client, demo_bundle):
    df = _sample(demo_bundle, 5).drop(columns=["Label"])
    df.columns = [" " + c for c in df.columns]  # CIC-IDS2017 style headers
    r = client.post("/score/csv", files={"file": ("f.csv", df.to_csv(index=False), "text/csv")})
    assert r.status_code == 200


def test_missing_columns_rejected(client, demo_bundle):
    df = _sample(demo_bundle, 5).drop(columns=["Label", "feat_00"])
    r = client.post("/score", json={"records": df.to_dict(orient="records")})
    assert r.status_code == 422
    assert "feat_00" in r.json()["detail"]


def test_drift_endpoint(client, demo_bundle):
    df = pd.read_csv(demo_bundle["sample_csv"]).drop(columns=["Label"])
    r = client.post("/drift", files={"file": ("f.csv", df.to_csv(index=False), "text/csv")})
    assert r.status_code == 200
    rep = r.json()
    assert rep["rows"] == len(df)
    assert rep["status"] in {"stable", "moderate_drift", "major_drift"}


def test_stats_counts(client):
    s = client.get("/stats").json()
    assert s["requests"] >= 1 and s["rows"] >= 1


def test_api_key_enforced_when_set(client, demo_bundle, monkeypatch):
    df = _sample(demo_bundle, 3).drop(columns=["Label"])
    body = {"records": df.to_dict(orient="records")}
    monkeypatch.setenv("FLNIDS_API_KEY", "s3cret")
    assert client.post("/score", json=body).status_code == 401
    assert client.post("/score", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/score", json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200  # health stays open
