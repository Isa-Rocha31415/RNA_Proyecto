"""Project entry point for the instrument-MLP pipeline.

This file is the shared starting point for every team member.  It imports the
feature functions from ``scripts/`` and keeps the contract paths in one place.

Implemented stages
------------------
#1  Repository structure (``data/processed/`` and ``models/``)
#7  ``load_audio``: mono, 22 050 Hz, maximum 30 s, minimum 0.5 s
#8  MFCC: 13 coefficients with a Hamming window and the contract parameters
#9  Spectral centroid from the magnitude STFT
#10 Spectral rolloff at 85 % from the same magnitude STFT
#12 Temporal aggregation: mean/std/min/max for 15 descriptors -> 60 features
#13 ``features_train.csv`` (2628 x 63) on a complete, clean train run
#14 ``features_test.csv`` (80 x 63) on a complete, clean test run

Pending stages
--------------
The remaining pipeline steps are intentionally left as issue references at the
end of :func:`run_pipeline`.  Do not implement them inside ``main.py``; add the
logic to ``scripts/`` and call it from here.

Examples
--------
    python main.py                          # full train + test extraction
    python main.py --split test             # only the 80-file test split
    python main.py --split test --one-per-class
    python main.py --split train --limit 5
    python main.py --split both --class-name piano --limit 3
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
import json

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

# Contract paths (§0 and §5).  Keep them relative to the repository root so
# every team member can run this file from anywhere.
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



def ensure_project_structure() -> None:
    """Create the output directories required by the contract.

    This covers the runtime part of issue #1.  The repository folders already
    exist in git; only generated artifacts need their directories here.
    """

    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    MODELS_ROOT.mkdir(parents=True, exist_ok=True)


def read_metadata(split: str) -> list[dict[str, str]]:
    """Read ``Metadata_Train.csv`` or ``Metadata_Test.csv``."""

    metadata_name, _ = SPLITS[split]
    metadata_path = RAW_ROOT / metadata_name
    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def index_audio_files(audio_root: Path) -> dict[str, list[Path]]:
    """Index WAV files recursively by exact basename.

    The contract requires each metadata ``FileName`` to resolve to exactly one
    file.  Keeping a list lets the caller detect zero or multiple matches.
    """

    index: dict[str, list[Path]] = {}
    for path in audio_root.rglob("*"):
        if path.is_file() and path.suffix.lower() == ".wav":
            index.setdefault(path.name, []).append(path)
    return index

def train_rows_from_folders(audio_root: Path) -> list[dict[str, str]]:
    """v1.1 §3: train labels from the WAV's immediate parent folder.

    Returns metadata-shaped rows so the rest of the pipeline is unchanged.
    """
    rows: list[dict[str, str]] = []
    for path in sorted(audio_root.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".wav":
            rows.append({"FileName": path.name, "Class": path.parent.name})
    return rows


def metadata_crosscheck(
    folder_rows: list[dict[str, str]], metadata_rows: list[dict[str, str]]
) -> dict[str, object]:
    """v1.1 §3: Metadata_Train.csv is a cross-check only, never a label source."""
    meta_names = Counter((r.get("FileName") or "").strip() for r in metadata_rows)
    folder_names = {r["FileName"] for r in folder_rows}
    missing = sorted(folder_names - set(meta_names))
    duplicated = sorted(n for n, c in meta_names.items() if c > 1)
    meta_unique = {
        (r.get("FileName") or "").strip(): (r.get("Class") or "").strip()
        for r in metadata_rows
        if meta_names[(r.get("FileName") or "").strip()] == 1
    }
    disagreements = 0
    for r in folder_rows:
        raw = meta_unique.get(r["FileName"])
        if raw is None:
            continue
        try:
            if label_from_class(r["Class"])[1] != label_from_class(raw)[1]:
                disagreements += 1
        except LabelMappingError:
            disagreements += 1
    return {
        "metadata_rows": len(metadata_rows),
        "folder_rows": len(folder_rows),
        "files_without_metadata_row": len(missing),
        "files_without_metadata_row_examples": missing[:10],
        "duplicated_metadata_filenames": len(duplicated),
        "duplicated_metadata_filenames_examples": duplicated[:10],
        "metadata_rows_without_file": len(set(meta_names) - folder_names),
        "class_disagreements": disagreements,
    }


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

def select_rows(
    rows: list[dict[str, str]],
    *,
    one_per_class: bool = False,
    class_name: str | None = None,
    limit: int | None = None,
) -> list[dict[str, str]]:
    """Filter metadata rows for a quick or targeted run.

    ``class_name`` is a case-insensitive substring match against the raw
    ``Class`` column.  It is only a debugging aid: contract label mapping is a
    later pipeline issue.
    """

    selected: list[dict[str, str]] = []
    seen_classes: set[str] = set()

    for row in rows:
        raw_class = (row.get("Class") or "").strip()

        if class_name and class_name.lower() not in raw_class.lower():
            continue

        if one_per_class:
            class_key = raw_class.lower()
            if class_key in seen_classes:
                continue
            seen_classes.add(class_key)

        selected.append(row)
        if limit is not None and len(selected) >= limit:
            break

    return selected


def process_split(
    split: str,
    *,
    limit: int | None = None,
    one_per_class: bool = False,
    class_name: str | None = None,
    quiet: bool = False,
) -> tuple[int, int]:
    """Extract features for one split and publish its contract CSV.

    Returns ``(processed, rejected)``.  A missing dataset counts as one
    rejection so the command exits with a non-zero status.

    A CSV is published only for a complete run (no ``limit``/``class_name``/
    ``one_per_class`` filters) with zero rejections, as required by §5.3.
    Filtered runs are debugging aids and never overwrite the contract outputs.
    """

    metadata_name, audio_dir_name = SPLITS[split]
    metadata_path = RAW_ROOT / metadata_name
    audio_root = RAW_ROOT / audio_dir_name
    output_path = FEATURES_TRAIN if split == "train" else FEATURES_TEST

    if not audio_root.is_dir() or (split == "test" and not metadata_path.is_file()):
        print(f"[{split}] dataset not found under {RAW_ROOT}")
        print("        run: python dataset/Musical_instruments.py")
        return 0, 1

    crosscheck: dict[str, object] | None = None
    if split == "train":
        # v1.1 §3: labels from the containing folder; metadata = cross-check only.
        rows = train_rows_from_folders(audio_root)
        if metadata_path.is_file():
            crosscheck = metadata_crosscheck(rows, read_metadata(split))
            print(
                f"[train] metadata cross-check: "
                f"{crosscheck['files_without_metadata_row']} WAVs without row, "
                f"{crosscheck['duplicated_metadata_filenames']} duplicated names "
                "(logged to manifest; no rejections)"
            )
        else:
            print("[train] Metadata_Train.csv absent: cross-check skipped (v1.1)")
    else:
        rows = read_metadata(split)
    audio_index = index_audio_files(audio_root)
    selected_rows = select_rows(
        rows,
        one_per_class=one_per_class,
        class_name=class_name,
        limit=limit,
    )

    if not selected_rows:
        print(f"[{split}] no files selected")
        return 0, 0

    filename_counts = Counter(
        (row.get("FileName") or "").strip() for row in selected_rows
    )
    duplicate_names = sorted(
        filename for filename, count in filename_counts.items() if count > 1
    )
    if duplicate_names:
        examples = ", ".join(repr(name) for name in duplicate_names[:5])
        print(
            f"[{split}] contract violation: {len(duplicate_names)} FileName "
            f"value(s) appear more than once in the metadata (e.g. {examples})"
        )

    processed = 0
    rejected = 0
    records: list[dict[str, object]] = []

    for row in selected_rows:
        filename = (row.get("FileName") or "").strip()
        raw_class = (row.get("Class") or "").strip()

        if not filename:
            print(f"[{split}] REJECT <empty>: missing FileName")
            rejected += 1
            continue

        if filename_counts[filename] != 1:
            # The summary above lists the duplicate names once; do not flood
            # the log with the same rejection for every affected row.
            rejected += 1
            continue

        matches = audio_index.get(filename, [])

        # issue #19 (pending): the full data loader will enforce the complete
        # metadata contract.  This check already catches the common case.
        if len(matches) != 1:
            print(
                f"[{split}] REJECT {filename!r}: "
                f"expected 1 WAV file, found {len(matches)}"
            )
            rejected += 1
            continue

        try:
            label, label_name = label_from_class(raw_class)
        except LabelMappingError as exc:
            print(f"[{split}] REJECT {filename!r}: {exc}")
            rejected += 1
            continue

        # issues #7-#10 and #12: load -> MFCC + STFT centroid/rolloff -> stats.
        try:
            y, sr = load_audio(matches[0])
            features = extract_features(y, sr)
        except AudioLoadError as exc:
            print(f"[{split}] REJECT {filename!r}: {exc.reason} ({exc.detail})")
            rejected += 1
            continue

        records.append(
            {
                "filename": filename,
                "label": label,
                "label_name": label_name,
                "features": features,
            }
        )
        processed += 1

        if not quiet:
            duration = y.size / sr
            print(
                f"[{split}] {raw_class:14s} {filename[:52]:52s} "
                f"{duration:6.2f}s  features={features.shape[0]}"
            )

    print(
        f"[{split}] processed={processed} "
        f"rejected={rejected} selected={len(selected_rows)}"
    )

    is_complete_run = (
        limit is None and not one_per_class and class_name is None
    )
    if is_complete_run and rejected == 0 and processed > 0:
        written = write_features_csv(output_path, records)
        print(
            f"[{split}] wrote {written.relative_to(PROJECT_ROOT)} "
            f"({len(records)} x {len(CSV_COLUMNS)}) "
            f"feature_names_sha256={FEATURE_NAMES_SHA256}"
        )
    elif is_complete_run:
        print(
            f"[{split}] features not published: rejected={rejected} "
            "(contract §5.3 requires zero rejections)"
        )
    else:
        print(f"[{split}] filtered run: features not written")

    if is_complete_run:
        write_manifest_split(split, {
            "processed": processed,
            "rejected": rejected,
            "published": rejected == 0 and processed > 0,
            "per_class": dict(Counter(r["label_name"] for r in records)),
            "metadata_crosscheck": crosscheck,
        })
    return processed, rejected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the implemented stages of the instrument-MLP pipeline. "
            "Pending stages are documented at the end of run_pipeline()."
        )
    )
    parser.add_argument(
        "--split",
        choices=("train", "test", "both"),
        default="both",
        help=(
            "Dataset split to process. Default: both (full features_train.csv "
            "and features_test.csv). Use 'test' for a quick 80-file run."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N metadata rows per split.",
    )
    parser.add_argument(
        "--one-per-class",
        action="store_true",
        help="Keep only the first metadata row for each raw Class value.",
    )
    parser.add_argument(
        "--class-name",
        default=None,
        metavar="TEXT",
        help="Case-insensitive substring filter on the raw Class column.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only print rejections and the final summary.",
    )
    return parser


def run_pipeline(args: argparse.Namespace) -> int:
    """Execute the stages that are implemented so far."""

    # issue #1 (closed): repository structure.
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
    # Feature stage closed in this file.  The implementation lives in
    # scripts/extract_features.py:
    #   #9  spectral centroid (magnitude STFT, S=S)
    #   #10 spectral rolloff (roll_percent=0.85, same S)
    #   #12 mean/std/min/max for 15 descriptors -> 60 features
    #   #13 features_train.csv (2628 x 63 on a clean full train run)
    #   #14 features_test.csv (80 x 63 on a clean full test run)
    #
    # Pending stages.  Add their implementation in scripts/ and call it from
    # here; keep the issue numbers so the team can trace the work.
    # ------------------------------------------------------------------
    #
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

    return 0 if total_rejected == 0 and total_processed > 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
