"""Prepare CIC-IDS2017 for benign-only anomaly detection.

Duplicate feature rows are kept in one split as a group. Feature signatures
that carry conflicting attack labels are removed because the model cannot
distinguish identical features with different labels.

Example:
    python Preprocess.py --raw data/raw --out data/processed_grouped
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
ID_COLS = {"flow id", "source ip", "src ip", "destination ip", "dst ip",
           "timestamp", "source port", "src port", "destination port", "dst port"}
LABEL_COL = "Label"
RAW_FILES = (
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
)
GROUP_COL = "_feature_group"
CAPTURE_COL = "_capture_source"


def load(raw_dir: str | Path) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    files = [raw_dir / name for name in RAW_FILES]
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required CIC-IDS2017 source CSV file(s) under {raw_dir}: "
            + ", ".join(missing))
    frames = []
    for file_path in files:
        frame = pd.read_csv(file_path, low_memory=False, encoding="latin1")
        frame.columns = [str(column).strip() for column in frame.columns]
        frame[CAPTURE_COL] = file_path.name
        frames.append(frame)
        print(f"loaded {file_path.name}: {len(frame):,} rows", flush=True)
    return pd.concat(frames, ignore_index=True)

def clean(frame: pd.DataFrame, *, deduplicate_across_captures: bool = True
          ) -> tuple[pd.DataFrame, list[str], dict]:
    starting_rows = len(frame)
    frame = frame.drop(columns=[column for column in frame.columns
                                if column.lower() in ID_COLS])
    frame = frame.drop(columns=[column for column in frame.columns
                                if column.endswith(".1")], errors="ignore")
    if LABEL_COL not in frame.columns:
        raise ValueError(f"Expected a '{LABEL_COL}' column in the CIC-IDS2017 CSVs")

    capture_sources = frame.pop(CAPTURE_COL).astype(str)
    labels = (frame.pop(LABEL_COL).astype(str).str.strip()
              .str.replace(r"[^\x00-\x7F]+", "-", regex=True))
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    valid = numeric.notna().all(axis=1) & labels.notna()
    numeric, labels = numeric.loc[valid], labels.loc[valid]
    capture_sources = capture_sources.loc[valid]
    combined = numeric.copy()
    combined["attack_type"] = labels
    combined[CAPTURE_COL] = capture_sources.to_numpy()
    before_dedup = len(combined)
    # Capture provenance is metadata, not part of a flow record. In the
    # grouped experiment, remove exact feature/label copies even when they
    # came from different CSVs. The chronological experiment keeps provenance
    # so split_capture can detect and exclude cross-day feature groups.
    dedup_columns = (None if not deduplicate_across_captures else
                     [column for column in combined.columns if column != CAPTURE_COL])
    combined = combined.drop_duplicates(subset=dedup_columns, ignore_index=True)
    duplicate_rows_removed = before_dedup - len(combined)
    combined["is_attack"] = (combined["attack_type"].str.upper() != "BENIGN").astype(np.int8)

    feature_columns = [column for column in numeric.columns
                       if combined[column].nunique(dropna=False) > 1]
    combined = combined[feature_columns + ["attack_type", "is_attack", CAPTURE_COL]]
    # The row hash is used only as a compact grouping key; labels are excluded.
    feature_hashes = pd.util.hash_pandas_object(
        combined[feature_columns], index=False).to_numpy(dtype=np.uint64)
    combined[GROUP_COL] = feature_hashes

    unique_group_labels = combined[[GROUP_COL, "attack_type"]].drop_duplicates()
    labels_per_group = unique_group_labels.groupby(GROUP_COL, sort=False)["attack_type"].size()
    conflicting_groups = labels_per_group[labels_per_group > 1].index
    conflicting_rows = int(combined[GROUP_COL].isin(conflicting_groups).sum())
    if len(conflicting_groups):
        combined = combined.loc[~combined[GROUP_COL].isin(conflicting_groups)].copy()
    combined = combined.reset_index(drop=True)

    audit = {
        "raw_rows": int(starting_rows),
        "invalid_rows_removed": int(starting_rows - len(numeric)),
        "exact_full_row_duplicates_removed": int(duplicate_rows_removed),
        "conflicting_feature_groups_removed": int(len(conflicting_groups)),
        "rows_removed_for_conflicting_feature_labels": conflicting_rows,
        "rows_after_cleaning": int(len(combined)),
        "n_features": int(len(feature_columns)),
        "capture_sources": sorted(combined[CAPTURE_COL].unique().tolist()),
        "feature_grouping": "64-bit pandas row hash over features only; labels excluded",
    }
    return combined, feature_columns, audit


def split_grouped(frame: pd.DataFrame, seed: int = SEED):
    benign = frame.loc[frame.is_attack == 0]
    attack = frame.loc[frame.is_attack == 1]

    benign_split = GroupShuffleSplit(n_splits=1, train_size=0.6, random_state=seed)
    b_train_idx, b_rest_idx = next(benign_split.split(benign, groups=benign[GROUP_COL]))
    b_train, b_rest = benign.iloc[b_train_idx], benign.iloc[b_rest_idx]
    benign_val_split = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    b_val_idx, b_test_idx = next(benign_val_split.split(b_rest, groups=b_rest[GROUP_COL]))
    b_val, b_test = b_rest.iloc[b_val_idx], b_rest.iloc[b_test_idx]

    if attack.empty:
        a_val = attack.copy()
        a_test = attack.copy()
    else:
        groups_per_type = attack.groupby("attack_type")[GROUP_COL].nunique()
        strata = attack["attack_type"].where(
            attack["attack_type"].map(groups_per_type) >= 2, "__RARE__")
        splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
        a_val_idx, a_test_idx = next(splitter.split(attack, strata, groups=attack[GROUP_COL]))
        a_val, a_test = attack.iloc[a_val_idx], attack.iloc[a_test_idx]

    partitions = {
        "train": b_train,
        "val": pd.concat([b_val, a_val]).sample(frac=1, random_state=seed),
        "test": pd.concat([b_test, a_test]).sample(frac=1, random_state=seed),
    }
    group_ids = {name: part[GROUP_COL].unique() for name, part in partitions.items()}
    overlaps = {
        "train_val": int(np.intersect1d(group_ids["train"], group_ids["val"]).size),
        "train_test": int(np.intersect1d(group_ids["train"], group_ids["test"]).size),
        "val_test": int(np.intersect1d(group_ids["val"], group_ids["test"]).size),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Feature groups cross split boundaries: {overlaps}")
    return partitions, overlaps


def split_capture(frame: pd.DataFrame):
    source = frame[CAPTURE_COL].str.casefold()
    train_days = source.str.startswith(("monday-", "tuesday-", "wednesday-"))
    validation_day = source.str.startswith("thursday-")
    test_day = source.str.startswith("friday-")
    assigned = train_days | validation_day | test_day
    if not assigned.all():
        unexpected = sorted(frame.loc[~assigned, CAPTURE_COL].unique().tolist())
        raise ValueError(f"Capture files not assigned to a split: {unexpected}")

    # A feature row can be present on multiple capture days. Remove any such
    # signature so this chronological evaluation remains strictly disjoint.
    day_names = source.str.extract(r"^(monday|tuesday|wednesday|thursday|friday)-", expand=False)
    group_days = frame.assign(_day=day_names).groupby(GROUP_COL)["_day"].nunique()
    cross_day_groups = group_days[group_days > 1].index
    cross_day_rows = int(frame[GROUP_COL].isin(cross_day_groups).sum())
    if len(cross_day_groups):
        frame = frame.loc[~frame[GROUP_COL].isin(cross_day_groups)].copy()
        source = frame[CAPTURE_COL].str.casefold()
        train_days = source.str.startswith(("monday-", "tuesday-", "wednesday-"))
        validation_day = source.str.startswith("thursday-")
        test_day = source.str.startswith("friday-")

    partitions = {
        "train": frame.loc[train_days & (frame.is_attack == 0)],
        "val": frame.loc[validation_day],
        "test": frame.loc[test_day],
    }
    roles = {
        "train": {"monday", "tuesday", "wednesday"},
        "val": {"thursday"},
        "test": {"friday"},
    }
    group_ids = {name: part[GROUP_COL].unique() for name, part in partitions.items()}
    overlaps = {
        "train_val": int(np.intersect1d(group_ids["train"], group_ids["val"]).size),
        "train_test": int(np.intersect1d(group_ids["train"], group_ids["test"]).size),
        "val_test": int(np.intersect1d(group_ids["val"], group_ids["test"]).size),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Feature groups cross capture-day splits: {overlaps}")
    excluded_train_day_attacks = int(
        (train_days & (frame.is_attack == 1)).sum())
    return partitions, overlaps, {
        "training_days": sorted(roles["train"]),
        "validation_days": sorted(roles["val"]),
        "test_days": sorted(roles["test"]),
        "training_day_attacks_excluded": excluded_train_day_attacks,
        "cross_day_feature_groups_removed": int(len(cross_day_groups)),
        "rows_removed_for_cross_day_feature_groups": cross_day_rows,
        "source_files_by_split": {
            name: sorted(part[CAPTURE_COL].unique().tolist())
            for name, part in partitions.items()
        },
    }


def main(raw: str, out: str, split_mode: str = "grouped", seed: int = SEED) -> None:
    output_dir = Path(out)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, features, audit = clean(
        load(raw), deduplicate_across_captures=(split_mode == "grouped"))
    print(frame["attack_type"].value_counts(), flush=True)
    if split_mode == "capture":
        partitions, overlaps, capture_audit = split_capture(frame)
        audit["capture_split"] = capture_audit
    else:
        partitions, overlaps = split_grouped(frame, seed)

    def transform(part: pd.DataFrame, scaler: StandardScaler | None = None):
        x = part[features].copy()
        x = np.sign(x) * np.log1p(np.abs(x))
        if scaler is None:
            scaler = StandardScaler().fit(x)
        scaled = pd.DataFrame(np.clip(scaler.transform(x), -5, 5),
                              columns=features, index=part.index)
        scaled["attack_type"] = part["attack_type"].to_numpy()
        scaled["is_attack"] = part["is_attack"].to_numpy()
        return scaled, scaler

    train_data, scaler = transform(partitions["train"])
    val_data, _ = transform(partitions["val"], scaler)
    test_data, _ = transform(partitions["test"], scaler)
    written = {}
    for name, data in (("train", train_data), ("val", val_data), ("test", test_data)):
        data.reset_index(drop=True).to_parquet(output_dir / f"{name}.parquet", index=False)
        written[name] = {
            "rows": int(len(data)),
            "benign": int((data.is_attack == 0).sum()),
            "attacks": int((data.is_attack == 1).sum()),
            "attack_rate": float(data.is_attack.mean()),
            "unique_feature_groups": int(partitions[name][GROUP_COL].nunique()),
        }
        print(f"{name}: {len(data):,} rows, attack rate {data.is_attack.mean():.3f}", flush=True)

    joblib.dump({"scaler": scaler, "features": features}, output_dir / "preproc.joblib")
    audit["seed"] = seed
    audit["split_mode"] = split_mode
    audit["split_overlap_groups"] = overlaps
    audit["splits"] = written
    (output_dir / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"saved {split_mode} splits and audit to {output_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default=None)
    parser.add_argument("--split-mode", choices=("grouped", "capture"), default="grouped")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    output = args.out or ("data/processed_capture" if args.split_mode == "capture"
                          else "data/processed_grouped")
    main(args.raw, output, args.split_mode, args.seed)
