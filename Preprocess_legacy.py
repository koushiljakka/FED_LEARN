"""
Preprocess CIC-IDS2017 (MachineLearningCVE CSVs) for benign-only anomaly detection.

Usage:
    python preprocess.py --raw data/raw --out data/processed

Splits:
    train: 60% of benign only (autoencoder trains here)
    val:   20% of benign + 50% of attacks (pick threshold here)
    test:  20% of benign + 50% of attacks (report metrics here, once)
"""
import argparse
import glob
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
ID_COLS = {"flow id", "source ip", "src ip", "destination ip", "dst ip",
           "timestamp", "source port", "src port", "destination port", "dst port"}


def load(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    assert files, f"No CSVs found in {raw_dir}"
    dfs = []
    for f in files:
        d = pd.read_csv(f, low_memory=False, encoding="latin1")
        d.columns = [c.strip() for c in d.columns]
        dfs.append(d)
        print(f"loaded {os.path.basename(f)}: {len(d):,} rows")
    return pd.concat(dfs, ignore_index=True)


def clean(df):
    n0 = len(df)
    # Drop identifier columns so the model can't memorize hosts/time
    df = df.drop(columns=[c for c in df.columns if c.lower() in ID_COLS])
    # Known duplicate column in this release
    df = df.drop(columns=[c for c in df.columns if c.endswith(".1")], errors="ignore")

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df.drop_duplicates()  # before splitting, to avoid train/test leakage
    print(f"rows after cleaning: {len(df):,} (dropped {n0 - len(df):,})")

    df = df.rename(columns={"Label": "attack_type"})
    df["attack_type"] = df["attack_type"].astype(str).str.strip().str.replace(r"[^\x00-\x7F]+","-",regex=True)
    df["is_attack"] = (df["attack_type"].str.upper() != "BENIGN").astype(int)

    feats = [c for c in df.columns if c not in ("attack_type", "is_attack")]
    # Drop constant columns
    feats = [c for c in feats if df[c].nunique() > 1]
    return df[feats + ["attack_type", "is_attack"]], feats


def main(raw, out):
    os.makedirs(out, exist_ok=True)
    df, feats = clean(load(raw))
    print(df["attack_type"].value_counts())

    benign = df[df.is_attack == 0]
    attack = df[df.is_attack == 1]

    b_train, b_rest = train_test_split(benign, train_size=0.6, random_state=SEED)
    b_val, b_test = train_test_split(b_rest, test_size=0.5, random_state=SEED)
    # Stratify attacks by type so rare attacks appear in both val and test where possible
    counts = attack["attack_type"].value_counts()
    strat = attack["attack_type"].where(attack["attack_type"].map(counts) >= 2, "rare")
    a_val, a_test = train_test_split(attack, test_size=0.5, random_state=SEED, stratify=strat)

    train = b_train
    val = pd.concat([b_val, a_val]).sample(frac=1, random_state=SEED)
    test = pd.concat([b_test, a_test]).sample(frac=1, random_state=SEED)

    # Heavy-tailed flow features: log1p on non-negative columns, then standardize.
    # Scaler is fit on benign TRAIN only.

    def transform(d, scaler=None):
        x = d[feats].copy()
        x = np.sign(x) * np.log1p(np.abs(x))
        if scaler is None:
            scaler = StandardScaler().fit(x)
        x = pd.DataFrame(np.clip(scaler.transform(x), -5, 5), columns=feats, index=d.index)
        x["attack_type"] = d["attack_type"].values
        x["is_attack"] = d["is_attack"].values
        return x, scaler

    train_p, scaler = transform(train)
    val_p, _ = transform(val, scaler)
    test_p, _ = transform(test, scaler)

    for name, d in [("train", train_p), ("val", val_p), ("test", test_p)]:
        d.reset_index(drop=True).to_parquet(os.path.join(out, f"{name}.parquet"))
        print(f"{name}: {len(d):,} rows, attack rate {d.is_attack.mean():.3f}")

    joblib.dump({"scaler": scaler, "features": feats},
                os.path.join(out, "preproc.joblib"))
    print(f"n_features = {len(feats)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    main(a.raw, a.out)