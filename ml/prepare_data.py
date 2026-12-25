"""Download, audit, deduplicate, and create leakage-resistant splits for Dreaddit."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.config import (
    HF_DATASET_CANDIDATES,
    PRIMARY_SEED,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    VAL_SIZE,
)
from ml.preprocessing import clean_text, normalize_for_dedup


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dreaddit() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    last_err = None
    for candidate in HF_DATASET_CANDIDATES:
        try:
            print(f"[prepare_data] Attempting to load HuggingFace dataset: {candidate}")
            ds = load_dataset(candidate)
            if "train" in ds and "test" in ds:
                train_df = ds["train"].to_pandas()
                test_df = ds["test"].to_pandas()
                return train_df, test_df, candidate
            elif "train" in ds:
                full = ds["train"].to_pandas()
                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=PRIMARY_SEED)
                tr_idx, te_idx = next(sss.split(full, full["label"]))
                return full.iloc[tr_idx].reset_index(drop=True), full.iloc[te_idx].reset_index(drop=True), candidate
        except Exception as exc:
            print(f"[prepare_data] Failed loading {candidate}: {exc}")
            last_err = exc
    raise RuntimeError(f"Could not load Dreaddit dataset from any candidate. Last error: {last_err}")


def detect_columns(df: pd.DataFrame) -> tuple[str, str, str | None, str | None]:
    text_col = next((c for c in ["text", "sentence", "post", "content"] if c in df.columns), None)
    label_col = next((c for c in ["label", "target", "y"] if c in df.columns), None)
    group_col = next((c for c in ["post_id", "id", "reddit_id"] if c in df.columns), None)
    sub_col = next((c for c in ["subreddit", "domain", "community"] if c in df.columns), None)
    if text_col is None or label_col is None:
        raise ValueError(f"Missing required text/label columns. Found: {list(df.columns)}")
    return text_col, label_col, group_col, sub_col


def main() -> None:
    raw_train_df, raw_test_df, source_name = load_dreaddit()
    print(f"[prepare_data] Loaded from {source_name}: raw train={len(raw_train_df)}, raw test={len(raw_test_df)}")
    print(f"[prepare_data] Columns: {list(raw_train_df.columns)}")

    raw_train_path = RAW_DATA_DIR / "dreaddit_raw_train.csv"
    raw_test_path = RAW_DATA_DIR / "dreaddit_raw_test.csv"
    raw_train_df.to_csv(raw_train_path, index=False)
    raw_test_df.to_csv(raw_test_path, index=False)

    text_col, label_col, group_col, sub_col = detect_columns(raw_train_df)

    def standardize(df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame()
        out["text_raw"] = df[text_col].astype(str)
        out["text_minimal"] = out["text_raw"].apply(lambda x: clean_text(x, "minimal"))
        out["text_full"] = out["text_raw"].apply(lambda x: clean_text(x, "full"))
        out["text_norm"] = out["text_raw"].apply(normalize_for_dedup)
        out["label"] = df[label_col].astype(int)
        out["post_id"] = df[group_col].astype(str) if group_col and group_col in df.columns else [f"row_{i}" for i in range(len(df))]
        out["subreddit"] = df[sub_col].astype(str) if sub_col and sub_col in df.columns else "unknown"
        if "confidence" in df.columns:
            out["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
        if "sentiment" in df.columns:
            out["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce")
        out["char_len"] = out["text_raw"].str.len()
        out["word_len"] = out["text_raw"].str.split().str.len()
        return out

    tr = standardize(raw_train_df)
    te = standardize(raw_test_df)

    # Drop empty texts
    empty_tr = int((tr["text_norm"] == "").sum())
    empty_te = int((te["text_norm"] == "").sum())
    tr = tr[tr["text_norm"] != ""].reset_index(drop=True)
    te = te[te["text_norm"] != ""].reset_index(drop=True)

    # Audit duplicates inside train & test
    dup_within_tr = int(tr.duplicated(subset=["text_norm"]).sum())
    dup_within_te = int(te.duplicated(subset=["text_norm"]).sum())
    tr = tr.drop_duplicates(subset=["text_norm"], keep="first").reset_index(drop=True)
    te = te.drop_duplicates(subset=["text_norm"], keep="first").reset_index(drop=True)

    # Audit cross-split leakage (exact normalized text AND post_id)
    tr_norms = set(tr["text_norm"])
    tr_posts = set(tr["post_id"]) if group_col else set()
    cross_text_overlap = int(te["text_norm"].isin(tr_norms).sum())
    cross_post_overlap = int(te["post_id"].isin(tr_posts).sum()) if group_col else 0

    # Remove any cross-split overlap from train or test (drop from test to keep train pool intact, or drop from train?)
    # Keeping the official test set size as large as possible while guaranteeing zero leakage:
    # if a post_id/text overlaps, drop the overlapping rows from the test partition and report exact count.
    before_te = len(te)
    if group_col:
        mask_leak = te["text_norm"].isin(tr_norms) | te["post_id"].isin(tr_posts)
    else:
        mask_leak = te["text_norm"].isin(tr_norms)
    te = te[~mask_leak].reset_index(drop=True)
    removed_cross_leak = before_te - len(te)

    # Group-aware train/validation split
    if group_col and tr["post_id"].nunique() > 10:
        gss = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=PRIMARY_SEED)
        train_idx, val_idx = next(gss.split(tr, tr["label"], groups=tr["post_id"]))
        split_method = f"GroupShuffleSplit(group={group_col}, val_size={VAL_SIZE}, seed={PRIMARY_SEED})"
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=PRIMARY_SEED)
        train_idx, val_idx = next(sss.split(tr, tr["label"]))
        split_method = f"StratifiedShuffleSplit(val_size={VAL_SIZE}, seed={PRIMARY_SEED})"

    train_split = tr.iloc[train_idx].reset_index(drop=True)
    val_split = tr.iloc[val_idx].reset_index(drop=True)
    test_split = te.reset_index(drop=True)

    # Final leakage assertions
    assert set(train_split["text_norm"]).isdisjoint(set(val_split["text_norm"])), "Train/Val text leak!"
    assert set(train_split["text_norm"]).isdisjoint(set(test_split["text_norm"])), "Train/Test text leak!"
    assert set(val_split["text_norm"]).isdisjoint(set(test_split["text_norm"])), "Val/Test text leak!"
    if group_col:
        assert set(train_split["post_id"]).isdisjoint(set(val_split["post_id"])), "Train/Val post_id leak!"
        assert set(train_split["post_id"]).isdisjoint(set(test_split["post_id"])), "Train/Test post_id leak!"
        assert set(val_split["post_id"]).isdisjoint(set(test_split["post_id"])), "Val/Test post_id leak!"

    # Save processed splits (drop internal text_norm helper)
    save_cols = [c for c in train_split.columns if c != "text_norm"]
    train_path = PROCESSED_DATA_DIR / "train.csv"
    val_path = PROCESSED_DATA_DIR / "val.csv"
    test_path = PROCESSED_DATA_DIR / "test.csv"
    train_split[save_cols].to_csv(train_path, index=False)
    val_split[save_cols].to_csv(val_path, index=False)
    test_split[save_cols].to_csv(test_path, index=False)

    def summarize(df: pd.DataFrame) -> dict:
        return {
            "n_samples": int(len(df)),
            "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
            "stress_rate": round(float(df["label"].mean()), 4),
            "unique_post_ids": int(df["post_id"].nunique()),
            "word_len_mean": round(float(df["word_len"].mean()), 2),
            "word_len_median": round(float(df["word_len"].median()), 2),
            "word_len_p95": round(float(df["word_len"].quantile(0.95)), 2),
            "subreddit_counts": {str(k): int(v) for k, v in df["subreddit"].value_counts().items()},
        }

    manifest = {
        "dataset_name": "Dreaddit (Stress Analysis in Social Media)",
        "source_identifier": source_name,
        "text_column_source": text_col,
        "label_column_source": label_col,
        "group_column_source": group_col,
        "subreddit_column_source": sub_col,
        "seed": PRIMARY_SEED,
        "split_method": split_method,
        "raw_counts": {"train": int(len(raw_train_df)), "test": int(len(raw_test_df))},
        "leakage_audit": {
            "empty_removed_train": empty_tr,
            "empty_removed_test": empty_te,
            "duplicates_removed_within_train": dup_within_tr,
            "duplicates_removed_within_test": dup_within_te,
            "cross_split_text_overlap_found": cross_text_overlap,
            "cross_split_post_id_overlap_found": cross_post_overlap,
            "cross_split_rows_removed_from_test": removed_cross_leak,
            "post_split_zero_leakage_verified": True,
        },
        "splits": {
            "train": summarize(train_split),
            "val": summarize(val_split),
            "test": summarize(test_split),
        },
        "sha256": {
            "raw_train": sha256_file(raw_train_path),
            "raw_test": sha256_file(raw_test_path),
            "train": sha256_file(train_path),
            "val": sha256_file(val_path),
            "test": sha256_file(test_path),
        },
    }

    manifest_path = PROCESSED_DATA_DIR / "split_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("[prepare_data] SUCCESS. Split summary:")
    for split_name in ("train", "val", "test"):
        s = manifest["splits"][split_name]
        print(f"  {split_name:5s}: n={s['n_samples']}, stress_rate={s['stress_rate']}, unique_posts={s['unique_post_ids']}")
    print(f"[prepare_data] Leakage audit: {manifest['leakage_audit']}")
    print(f"[prepare_data] Saved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
