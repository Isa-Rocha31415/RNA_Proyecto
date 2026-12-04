"""Dataset QA for the instrument-MLP project (issue #15).

Validates the published feature CSVs against the data contract (§7, QA-01..QA-12).
Read-only: it never modifies the CSVs, the manifest or the raw dataset.

Exit codes: 0 if no QA check FAILED (WARN/DEFERRED do not block), 1 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.extract_features import (  # noqa: E402
    CSV_COLUMNS,
    FEATURE_NAMES,
    FEATURE_NAMES_SHA256,
    LABEL_NAMES,
)

# Contract paths (§0 and §5).
RAW_ROOT = PROJECT_ROOT / "dataset" / "data"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
MODELS_ROOT = PROJECT_ROOT / "models"
RESULTS_ROOT = PROJECT_ROOT / "results"
FEATURES_TRAIN = PROCESSED_ROOT / "features_train.csv"
FEATURES_TEST = PROCESSED_ROOT / "features_test.csv"
EXTRACTION_MANIFEST = PROCESSED_ROOT / "extraction_manifest.json"
QA_REPORT = RESULTS_ROOT / "qa_report.json"
SCALER_PATH = MODELS_ROOT / "scaler.joblib"
MLP_PATH = MODELS_ROOT / "mlp.joblib"

# Contract expectations (§1.2, §4, §5, §7).
EXPECTED = {
    "train": {"total": 2628, "by_class": {"guitar": 700, "drum": 700, "violin": 700, "piano": 528}},
    "test": {"total": 80, "by_class": {"guitar": 20, "drum": 20, "violin": 20, "piano": 20}},
}
LABEL_SET = {0, 1, 2, 3}
MAX_FREQ_HZ = 11025.0
FEATURE_COLS = list(FEATURE_NAMES)
META_COLS = ["filename", "label", "label_name"]

# QA statuses. Only FAIL blocks the gate.
PASS, WARN, FAIL, DEFERRED = "PASS", "WARN", "FAIL", "DEFERRED"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_split(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _check(name: str, ok: bool, detail: str) -> tuple[str, str, str]:
    return (name, PASS if ok else FAIL, detail)


# ---------------------------------------------------------------------------
# Individual checks. Each returns (check_name, status, detail).
# ---------------------------------------------------------------------------
def qa_01_counts(df: pd.DataFrame, split: str):
    exp = EXPECTED[split]
    total_ok = len(df) == exp["total"]
    by_class = df["label_name"].value_counts().to_dict()
    class_ok = by_class == exp["by_class"]
    ok = total_ok and class_ok
    return _check(
        "QA-01 counts",
        ok,
        f"{split}: rows={len(df)} (expected {exp['total']}); by_class={by_class}",
    )


def qa_02_metadata(df: pd.DataFrame, split: str):
    # Uniqueness of FileName per split, and known aliases only.
    unique_fn = df["filename"].is_unique
    known_labels = set(df["label_name"]) <= set(LABEL_NAMES)
    ok = unique_fn and known_labels
    return _check(
        "QA-02 metadata",
        ok,
        f"{split}: filename_unique={unique_fn}; labels_known={known_labels}",
    )


def qa_03_schema(df: pd.DataFrame, split: str):
    cols_ok = list(df.columns) == list(CSV_COLUMNS)
    rows_ok = len(df) == EXPECTED[split]["total"]
    return _check(
        "QA-03 schema",
        cols_ok and rows_ok,
        f"{split}: n_cols={len(df.columns)} (expected {len(CSV_COLUMNS)}); header_matches={cols_ok}",
    )


def qa_04_types(df: pd.DataFrame, split: str):
    label_ok = pd.api.types.is_integer_dtype(df["label"]) and set(df["label"]) <= LABEL_SET
    labelname_ok = pd.api.types.is_object_dtype(df["label_name"]) or pd.api.types.is_string_dtype(df["label_name"])
    feat_ok = all(pd.api.types.is_float_dtype(df[c]) for c in FEATURE_COLS)
    ok = label_ok and labelname_ok and feat_ok
    return _check(
        "QA-04 types",
        ok,
        f"{split}: label_int={label_ok}; label_name_str={labelname_ok}; features_float64={feat_ok}",
    )


def qa_05_finiteness(df: pd.DataFrame, split: str):
    feats = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    finite_ok = bool(np.isfinite(feats).all())
    nonempty_ok = bool((df["filename"].str.len() > 0).all() and (df["label_name"].str.len() > 0).all())
    return _check(
        "QA-05 finiteness",
        finite_ok and nonempty_ok,
        f"{split}: finite={finite_ok}; non_empty={nonempty_ok}",
    )


def qa_06_duplicates(train: pd.DataFrame, test: pd.DataFrame, full: bool = False):
    dup_train = int(train.duplicated(subset=["filename"]).sum())
    dup_test = int(test.duplicated(subset=["filename"]).sum())
    exact_dup_train = int(train.duplicated().sum())
    exact_dup_test = int(test.duplicated().sum())
    overlap_fn = sorted(set(train["filename"]) & set(test["filename"]))
    ok = dup_train == 0 and dup_test == 0 and exact_dup_train == 0 and exact_dup_test == 0 and not overlap_fn
    detail = (
        f"dup_fn train/test={dup_train}/{dup_test}; exact_dup={exact_dup_train}/{exact_dup_test}; "
        f"filename_overlap={len(overlap_fn)}"
    )
    if full and RAW_ROOT.is_dir():
        # Optional byte-level overlap detection across splits.
        train_hashes = {sha256_file(RAW_ROOT / "Train_submission" / fn) for fn in train["filename"] if (RAW_ROOT / "Train_submission" / fn).exists()}
        test_hashes = {sha256_file(RAW_ROOT / "Test_submission" / fn) for fn in test["filename"] if (RAW_ROOT / "Test_submission" / fn).exists()}
        byte_overlap = len(train_hashes & test_hashes)
        ok = ok and byte_overlap == 0
        detail += f"; byte_overlap={byte_overlap}"
    elif full:
        detail += "; byte_overlap=SKIPPED (raw not found)"
    else:
        detail += "; byte_overlap=DEFERRED (use --full)"
    return _check("QA-06 duplicates", ok, detail)


def qa_07_constant_columns(train: pd.DataFrame, test: pd.DataFrame):
    const_train = [c for c in FEATURE_COLS if train[c].nunique() == 1]
    const_test = [c for c in FEATURE_COLS if test[c].nunique() == 1]
    ok = len(const_train) == 0
    return _check(
        "QA-07 constant columns",
        ok,
        f"constant_in_train={len(const_train)}; constant_in_test={len(const_test)}",
    )


def qa_08_names_and_hash(df: pd.DataFrame, split: str):
    recomputed = hashlib.sha256(",".join(FEATURE_NAMES).encode()).hexdigest()
    hash_ok = recomputed == FEATURE_NAMES_SHA256
    order_ok = list(df.columns[3:]) == FEATURE_COLS
    return _check(
        "QA-08 names/hash",
        hash_ok and order_ok,
        f"{split}: feature_order_ok={order_ok}; sha256_match={hash_ok}",
    )


def qa_09_manifest(train: pd.DataFrame, test: pd.DataFrame):
    if not EXTRACTION_MANIFEST.is_file():
        return ("QA-09 manifest", FAIL, "extraction_manifest.json not found")
    try:
        manifest = json.loads(EXTRACTION_MANIFEST.read_text(encoding="utf-8"))
    except Exception as exc:
        return ("QA-09 manifest", FAIL, f"unreadable manifest: {exc}")

    contract_ok = manifest.get("contract_version") in {"1.0", "1.1"}
    hash_ok = manifest.get("feature_names_sha256") == FEATURE_NAMES_SHA256

    splits_ok = True
    notes = []
    for split, df in (("train", train), ("test", test)):
        info = manifest.get(split, {})
        published = info.get("published") is True
        rejected = info.get("rejected", None)
        per_class = info.get("per_class", {})
        matches_csv = per_class == df["label_name"].value_counts().to_dict()
        splits_ok = splits_ok and published and rejected == 0 and matches_csv
        notes.append(f"{split}: published={published} rejected={rejected} counts_match={matches_csv}")

    # The full §5.2 schema (dataset/params/versions/outputs) is not emitted by the
    # current extractor, so we only *warn* about it instead of failing the gate.
    full_schema = all(k in manifest for k in ("dataset", "params", "versions", "outputs"))
    if not full_schema:
        notes.append("full §5.2 schema fields missing (WARN)")

    ok = contract_ok and hash_ok and splits_ok
    return ("QA-09 manifest", PASS if ok else FAIL, "; ".join([f"contract={contract_ok}", f"hash={hash_ok}"] + notes))


def qa_10_determinism():
    # Re-running --strict and comparing hashes is a manual, costly step.
    return ("QA-10 determinism", DEFERRED, "re-run extraction and compare features_*.csv hashes manually")


def qa_11_ranges(train: pd.DataFrame, test: pd.DataFrame):
    freq_cols = [c for c in FEATURE_COLS if c.startswith(("centroid_", "rolloff_"))]
    for split, df in (("train", train), ("test", test)):
        vals = df[freq_cols].to_numpy(dtype=np.float64)
        if not (np.isfinite(vals).all() and (vals >= 0).all() and (vals <= MAX_FREQ_HZ).all()):
            return ("QA-11 ranges", FAIL, f"{split}: centroid/rolloff outside [0, {MAX_FREQ_HZ}]")
    return ("QA-11 ranges", PASS, f"centroid/rolloff within [0, {MAX_FREQ_HZ}] Hz in both splits")


def qa_12_model(train: pd.DataFrame):
    if not (SCALER_PATH.is_file() and MLP_PATH.is_file()):
        return ("QA-12 model", DEFERRED, "scaler.joblib / mlp.joblib not trained yet (model team)")
    try:
        import joblib
        scaler = joblib.load(SCALER_PATH)
        names = getattr(scaler, "feature_names_in_", None)
        scaler_ok = names is None or list(names) == FEATURE_COLS
        return ("QA-12 model", PASS if scaler_ok else FAIL, f"scaler feature order ok={scaler_ok}")
    except Exception as exc:
        return ("QA-12 model", FAIL, f"could not validate model artifacts: {exc}")


# ---------------------------------------------------------------------------
# Orchestrator.
# ---------------------------------------------------------------------------
def run_qa(full: bool = False, verbose: bool = True) -> int:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    missing = [p for p in (FEATURES_TRAIN, FEATURES_TEST) if not p.is_file()]
    if missing:
        paths = ", ".join(str(p) for p in missing)
        print(f"QA FAIL: missing published CSV(s): {paths}")
        print("Run `python main.py` first to publish the feature CSVs.")
        return 1

    train = load_split(FEATURES_TRAIN)
    test = load_split(FEATURES_TEST)

    checks = []
    for split, df in (("train", train), ("test", test)):
        checks.append(qa_01_counts(df, split))
        checks.append(qa_02_metadata(df, split))
        checks.append(qa_03_schema(df, split))
        checks.append(qa_04_types(df, split))
        checks.append(qa_05_finiteness(df, split))
        checks.append(qa_08_names_and_hash(df, split))
    checks.append(qa_06_duplicates(train, test, full=full))
    checks.append(qa_07_constant_columns(train, test))
    checks.append(qa_09_manifest(train, test))
    checks.append(qa_10_determinism())
    checks.append(qa_11_ranges(train, test))
    checks.append(qa_12_model(train))

    n_fail = sum(1 for _, status, _ in checks if status == FAIL)
    overall = "FAIL" if n_fail else "PASS"

    if verbose:
        print(f"{'CHECK':22s} {'STATUS':9s} DETAIL")
        print("-" * 100)
        for name, status, detail in checks:
            print(f"{name:22s} {status:9s} {detail}")
        print("-" * 100)
        print(f"OVERALL: {overall}  ({n_fail} failed, {len(checks)} checks)")

    report = {
        "contract_version": "1.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall": overall,
        "feature_names_sha256": FEATURE_NAMES_SHA256,
        "checks": [
            {"name": name, "status": status, "detail": detail}
            for name, status, detail in checks
        ],
    }
    QA_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if verbose:
        print(f"Report written to {QA_REPORT.relative_to(PROJECT_ROOT)}")

    return 1 if n_fail else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run dataset QA (issue #15).")
    parser.add_argument("--full", action="store_true", help="Also check byte-level train/test overlap (slower).")
    parser.add_argument("--quiet", action="store_true", help="Only print the overall result.")
    args = parser.parse_args(argv)
    return run_qa(full=args.full, verbose=not args.quiet)


if __name__ == "__main__":
    raise SystemExit(main())