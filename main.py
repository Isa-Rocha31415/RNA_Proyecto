"""Project entry point for the instrument-MLP pipeline.

Implemented stages
#1  Repository structure (`data/processed/` and `models/`)
#7  `load_audio`: mono, 22 050 Hz, max 30 s, min 0.5 s
#8  MFCC: 13 coefficients, Hamming window, contract parameters
#9  Spectral centroid from the magnitude STFT (S=S)
#10 Spectral rolloff 85 % from the same magnitude STFT
#12 Temporal aggregation mean/std/min/max -> 60 features
#13 features_train.csv (2628 x 63) - v1.1 multi-criteria labels
#14 features_test.csv (80 x 63)

Examples
    python main.py
    python main.py --split test
    python main.py --split train --quiet
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
import pandas as pd
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.extract_features import (  # noqa: E402
    AudioLoadError,
    CSV_COLUMNS,
    FEATURE_NAMES_SHA256,
    LabelMappingError,
    extract_features,
    label_from_class,
    load_audio,
    write_features_csv,
)

from models.scaler import (
    scale_features,
    load_or_create_scaler
    )

from models.mlp import (
    MLP,
    get_device
)

RAW_ROOT = PROJECT_ROOT / "dataset" / "data"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
MODELS_ROOT = PROJECT_ROOT / "models"
FEATURES_TRAIN = PROCESSED_ROOT / "features_train.csv"
FEATURES_TEST = PROCESSED_ROOT / "features_test.csv"
EXTRACTION_MANIFEST = PROCESSED_ROOT / "extraction_manifest.json"
SCALER_PATH = MODELS_ROOT / "scaler.joblib"
MLP_PATH = MODELS_ROOT / "mlp.joblib"

SPLITS: dict[str, tuple[str, str]] = {
    "train": ("Metadata_Train.csv", "Train_submission"),
    "test": ("Metadata_Test.csv", "Test_submission"),
}

EXPECTED_TRAIN_COUNTS: dict[str, int] = {
    "guitar": 700, "drum": 700, "violin": 700, "piano": 528,
}
CLASS_KEYWORDS: tuple[str, ...] = ("guitar", "drum", "violin", "piano")


def ensure_project_structure() -> None:
    """Create the output directories required by the contract (issue #1)."""
    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    MODELS_ROOT.mkdir(parents=True, exist_ok=True)


def read_metadata(split: str) -> list[dict[str, str]]:
    """Read `Metadata_Train.csv` or `Metadata_Test.csv`."""
    metadata_name, _ = SPLITS[split]
    metadata_path = RAW_ROOT / metadata_name
    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def index_audio_files(audio_root: Path) -> dict[str, list[Path]]:
    """Index WAV files recursively by exact basename."""
    index: dict[str, list[Path]] = {}
    for path in audio_root.rglob("*"):
        if path.is_file() and path.suffix.lower() == ".wav":
            index.setdefault(path.name, []).append(path)
    return index


def _filename_keyword(filename: str) -> str | None:
    hits = [k for k in CLASS_KEYWORDS if k in filename.lower()]
    return hits[0] if len(hits) == 1 else None


def assign_train_label(
    filename: str, metadata_classes: tuple[str, ...]
) -> tuple[int, str, str]:
    """v1.1 §3 multi-criteria train labeling.

    Priority: (1) filename keyword; (2) unique metadata row; (3) multiple
    metadata rows containing Sound_Drum -> drum; (4) no metadata row ->
    violin.  Returns (label, label_name, rule).
    """
    keyword = _filename_keyword(filename)
    if keyword is not None:
        label, label_name = label_from_class(keyword)
        return label, label_name, "keyword"
    unique = tuple(sorted(set(metadata_classes)))
    if len(unique) == 1:
        label, label_name = label_from_class(unique[0])
        return label, label_name, "unique_metadata"
    if len(unique) > 1 and any("drum" in c.lower() for c in unique):
        label, label_name = label_from_class("drum")
        return label, label_name, "drum_conflict"
    if len(unique) == 0:
        label, label_name = label_from_class("violin")
        return label, label_name, "no_metadata"
    raise LabelMappingError(" | ".join(unique))


def resolve_rows(split: str, audio_root: Path, metadata_rows: list[dict[str, str]]):
    """Resolve (filename, path, label, label_name, rule) for every file.

    Returns (resolved, rejected, info).
    """
    resolved: list[dict[str, object]] = []
    rejected = 0

    if split == "test":
        index = index_audio_files(audio_root)
        counts = Counter((r.get("FileName") or "").strip() for r in metadata_rows)
        duplicates = {n for n, c in counts.items() if c > 1}
        if duplicates:
            examples = ", ".join(repr(n) for n in sorted(duplicates)[:5])
            print(
                f"[test] contract violation: {len(duplicates)} duplicated "
                f"FileName value(s) (e.g. {examples})"
            )
        for r in metadata_rows:
            filename = (r.get("FileName") or "").strip()
            raw_class = (r.get("Class") or "").strip()
            if not filename:
                print("[test] REJECT <empty>: missing FileName")
                rejected += 1
                continue
            if filename in duplicates:
                rejected += 1
                continue
            matches = index.get(filename, [])
            if len(matches) != 1:
                print(
                    f"[test] REJECT {filename!r}: "
                    f"expected 1 WAV file, found {len(matches)}"
                )
                rejected += 1
                continue
            try:
                label, label_name = label_from_class(raw_class)
            except LabelMappingError as exc:
                print(f"[test] REJECT {filename!r}: {exc}")
                rejected += 1
                continue
            resolved.append(
                {
                    "filename": filename,
                    "path": matches[0],
                    "label": label,
                    "label_name": label_name,
                    "rule": "metadata",
                    "raw_class": raw_class,
                }
            )
        return resolved, rejected, {"metadata_rows": len(metadata_rows)}

    # train (v1.1): flat enumeration + multi-criteria labels; the corrupted
    # metadata is an input, never a rejection source.
    meta_by_name: dict[str, list[str]] = {}
    for r in metadata_rows:
        fn = (r.get("FileName") or "").strip()
        if fn:
            meta_by_name.setdefault(fn, []).append((r.get("Class") or "").strip())
    wav_paths = sorted(
        p for p in audio_root.rglob("*")
        if p.is_file() and p.suffix.lower() == ".wav"
    )
    on_disk = {p.name for p in wav_paths}
    for path in wav_paths:
        classes = tuple(meta_by_name.get(path.name, ()))
        try:
            label, label_name, rule = assign_train_label(path.name, classes)
        except LabelMappingError as exc:
            print(f"[train] REJECT {path.name!r}: {exc}")
            rejected += 1
            continue
        resolved.append(
            {
                "filename": path.name,
                "path": path,
                "label": label,
                "label_name": label_name,
                "rule": rule,
                "raw_class": " | ".join(classes),
            }
        )
    info = {
        "metadata_rows": len(metadata_rows),
        "wav_files": len(wav_paths),
        "files_without_metadata_row": sum(1 for p in wav_paths if p.name not in meta_by_name),
        "duplicated_metadata_filenames": sum(1 for cs in meta_by_name.values() if len(cs) > 1),
        "metadata_rows_without_file": sum(1 for n in meta_by_name if n not in on_disk),
    }
    return resolved, rejected, info


def select_resolved(
    resolved: list[dict[str, object]],
    *,
    one_per_class: bool = False,
    class_name: str | None = None,
    limit: int | None = None,
) -> list[dict[str, object]]:
    """Debugging filters (never used on complete contract runs)."""
    selected: list[dict[str, object]] = []
    seen: set[str] = set()
    for item in resolved:
        name = str(item["label_name"])
        if class_name and class_name.lower() not in name.lower():
            continue
        if one_per_class:
            if name in seen:
                continue
            seen.add(name)
        selected.append(item)
        if limit is not None and len(selected) >= limit:
            break
    return selected


def write_manifest_split(split: str, payload: dict[str, object]) -> None:
    """Merge one split's run info into extraction_manifest.json (v1.1)."""
    data: dict[str, object] = {}
    if EXTRACTION_MANIFEST.is_file():
        try:
            data = json.loads(EXTRACTION_MANIFEST.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    data["contract_version"] = "1.1"
    data["feature_names_sha256"] = FEATURE_NAMES_SHA256
    data[split] = payload
    EXTRACTION_MANIFEST.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def process_split(
    split: str,
    *,
    limit: int | None = None,
    one_per_class: bool = False,
    class_name: str | None = None,
    quiet: bool = False,
) -> tuple[int, int]:
    """Extract features for one split and publish its contract CSV."""
    metadata_name, audio_dir_name = SPLITS[split]
    metadata_path = RAW_ROOT / metadata_name
    audio_root = RAW_ROOT / audio_dir_name
    output_path = FEATURES_TRAIN if split == "train" else FEATURES_TEST

    if not audio_root.is_dir() or not metadata_path.is_file():
        print(f"[{split}] dataset not found under {RAW_ROOT}")
        print("        run: python dataset/Musical_instruments.py")
        return 0, 1

    metadata_rows = read_metadata(split)
    resolved, rejected, split_info = resolve_rows(split, audio_root, metadata_rows)
    if split == "train":
        print(
            f"[train] metadata cross-check: "
            f"{split_info['files_without_metadata_row']} WAVs without row, "
            f"{split_info['duplicated_metadata_filenames']} duplicated names "
            "(logged to manifest; no rejections)"
        )

    selected = select_resolved(
        resolved,
        one_per_class=one_per_class,
        class_name=class_name,
        limit=limit,
    )
    if not selected:
        print(f"[{split}] no files selected")
        return 0, rejected

    processed = 0
    records: list[dict[str, object]] = []
    rule_stats: Counter = Counter()
    for item in selected:
        # issues #7-#10 and #12: load -> MFCC + STFT centroid/rolloff -> stats.
        try:
            y, sr = load_audio(item["path"])
            features = extract_features(y, sr)
        except AudioLoadError as exc:
            print(f"[{split}] REJECT {item['filename']!r}: {exc.reason} ({exc.detail})")
            rejected += 1
            continue
        records.append(
            {
                "filename": item["filename"],
                "label": item["label"],
                "label_name": item["label_name"],
                "features": features,
            }
        )
        rule_stats[str(item["rule"])] += 1
        processed += 1
        if not quiet:
            duration = y.size / sr
            raw_class = str(item["raw_class"])
            fname = str(item["filename"])
            print(
                f"[{split}] {raw_class[:14]:14s} {fname[:52]:52s} "
                f"{duration:6.2f}s  features={features.shape[0]}  rule={item['rule']}"
            )

    print(
        f"[{split}] processed={processed} "
        f"rejected={rejected} selected={len(selected)}"
    )
    if split == "train":
        print(f"[train] label rules: {dict(rule_stats)}")

    is_complete_run = limit is None and not one_per_class and class_name is None

    counts_ok = True
    if is_complete_run and split == "train" and rejected == 0:
        per_class = Counter(str(r["label_name"]) for r in records)
        if dict(per_class) != EXPECTED_TRAIN_COUNTS:
            print(
                f"[train] contract violation: per-class counts {dict(per_class)} "
                f"!= expected {EXPECTED_TRAIN_COUNTS}; CSV not published"
            )
            counts_ok = False

    if is_complete_run and rejected == 0 and processed > 0 and counts_ok:
        written = write_features_csv(output_path, records)
        print(
            f"[{split}] wrote {written.relative_to(PROJECT_ROOT)} "
            f"({len(records)} x {len(CSV_COLUMNS)}) "
            f"feature_names_sha256={FEATURE_NAMES_SHA256}"
        )
    elif is_complete_run:
        print(
            f"[{split}] features not published "
            "(contract §5.3: zero rejections + hard count check required)"
        )
    else:
        print(f"[{split}] filtered run: features not written")

    if is_complete_run:
        write_manifest_split(
            split,
            {
                "processed": processed,
                "rejected": rejected,
                "published": rejected == 0 and processed > 0 and counts_ok,
                "per_class": dict(Counter(str(r["label_name"]) for r in records)),
                "label_rules": dict(rule_stats),
                "counts_ok": counts_ok,
                "metadata_crosscheck": split_info if split == "train" else None,
            },
        )
    return processed, rejected + (0 if counts_ok else 1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the implemented stages of the instrument-MLP pipeline."
    )
    parser.add_argument(
        "--split",
        choices=("train", "test", "both"),
        default="both",
        help="Dataset split to process. Default: both.",
    )
    parser.add_argument("--limit", type=int, default=None, metavar="N")
    parser.add_argument("--one-per-class", action="store_true")
    parser.add_argument("--class-name", default=None, metavar="TEXT")
    parser.add_argument("--quiet", action="store_true")
    return parser


def run_pipeline(args: argparse.Namespace) -> int:
    ensure_project_structure()
    splits = ["train", "test"] if args.split == "both" else [args.split]
    total_processed = 0
    total_rejected = 0
    for split in splits:
        processed, rejected = process_split(
            split,
            limit=args.limit,
            one_per_class=args.one_per_class,
            class_name=args.class_name,
            quiet=args.quiet,
        )
        total_processed += processed
        total_rejected += rejected
    print(f"summary: processed={total_processed} rejected={total_rejected}")
    # ------------------------------------------------------------------
    # Feature stage closed: #9 #10 #12 in scripts/extract_features.py,
    # #13 #14 in this file (v1.1 multi-criteria train labels).
    # Pending:
    # issue #15 - QA: NaN/Inf, duplicate filenames, constant columns, hashes.
    # issue #17 - feature figures by class for the report.
    # issue #18 - extractor self-test with synthetic audio.
    # issue #19 - full data loader + automatic contract verification.
    # issue #20 - stratified 85/15 train/validation split (random_state=42).
    # issue #21 - StandardScaler fit only on train -> MODELS_ROOT/scaler.joblib.
    # issue #22 - baseline MLP architecture and loss.
    # issue #23 - training loop: Adam, epochs, early stopping.
    # issue #24 - hyperparameter search (layers, lr, dropout, batch).
    # issue #25 - imbalance handling with compute_sample_weight("balanced").
    # issue #26 - metrics: accuracy, precision, recall, macro-F1.
    # issue #27 - confusion matrices for validation and test.
    # issue #28 - final evaluation on the official 80-file test set.
    # issue #29 - error analysis: confused pairs and example files.
    # issue #30 - persist model + scaler + training config -> MLP_PATH.
    #
    # Contract outputs already reserved above:
    #   FEATURES_TRAIN, FEATURES_TEST, EXTRACTION_MANIFEST,
    #   SCALER_PATH, MLP_PATH

    # ------------------------------------------------------------------
    return 0 if total_rejected == 0 and total_processed > 0 else 1



def train_mlp(X_train, y_train, X_test, y_val, scaler_path=SCALER_PATH):
    # The DataLoader should be here

    scaler = load_or_create_scaler(X_train, scaler_path)

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    device = get_device()
    model = MLP().to(device)

    criterion = nn.CrossEntropyLoss()



def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())