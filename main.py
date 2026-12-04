"""Project entry point for the instrument-MLP pipeline.

This file is the shared starting point for every team member.  It imports the
feature functions from ``scripts/`` and keeps the contract paths in one place.

Implemented stages
------------------
#1  Repository structure (``data/processed/`` and ``models/``)
#7  ``load_audio``: mono, 22 050 Hz, maximum 30 s, minimum 0.5 s
#8  MFCC: 13 coefficients with a Hamming window and the contract parameters
#9  Spectral centroid and 85% rolloff
#12 Temporal aggregation of the 15 descriptors into 60 features

Pending stages
--------------
The remaining pipeline steps are intentionally left as issue references at the
end of :func:`run_pipeline`.  Do not implement them inside ``main.py``; add the
logic to ``scripts/`` and call it from here.

Examples
--------
    python main.py
    python main.py --split test --one-per-class
    python main.py --split train --limit 5
    python main.py --split both --class-name piano --limit 3
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.extract_features import (  # noqa: E402
    AudioLoadError,
    SR,
    compute_mfcc,
    load_audio,
    compute_centroid_and_rolloff,
    compute_mean_std_min_and_max,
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

LABEL_NAME = {
    "guitar": (0, "guitar"),
    "guitar_sound": (0, "guitar"),
    "sound_guiatr": (0, "guitar"),
    "sound_guitar": (0, "guitar"),
    "drum": (1, "drum"),
    "drum_souund": (1, "drum"),
    "sound_drum": (1, "drum"),
    "drum_sound": (1, "drum"),
    "violin": (2, "violin"),
    "violin_sound": (2, "violin"),
    "sound_violin": (2, "violin"),
    "piano": (3, "piano"),
    "piano_sound": (3, "piano"),
    "sound_piano": (3, "piano"),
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
    """Run the implemented stages for one split.

    Returns ``(processed, rejected)``.  A missing dataset counts as one
    rejection so the command exits with a non-zero status.
    """

    metadata_name, audio_dir_name = SPLITS[split]
    metadata_path = RAW_ROOT / metadata_name
    audio_root = RAW_ROOT / audio_dir_name

    if not metadata_path.is_file() or not audio_root.is_dir():
        print(f"[{split}] dataset not found under {RAW_ROOT}")
        print("        run: python dataset/Musical_instruments.py")
        return 0, 1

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

    processed = 0
    rejected = 0
    records = []

    for row in selected_rows:
        filename = (row.get("FileName") or "").strip()
        raw_class = (row.get("Class") or "").strip()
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

        # issue #7 (closed): load_audio.
        # issue #8 (closed): compute_mfcc.
        # issue #9
        # issue #10
        # issue #12
        try:
            y, sr = load_audio(matches[0])
            mfcc = compute_mfcc(y, sr)
            centroid, rolloff = compute_centroid_and_rolloff(y, sr)

            label, label_name = LABEL_NAME[raw_class.lower()]
            features: dict[str, object] = {
                "filename": filename,
                "label": label,
                "label_name": label_name,
            }

            for index, coefficient in enumerate(mfcc, start=1):
                mean, std, mini, maxi = compute_mean_std_min_and_max(coefficient)
                prefix = f"mfcc_{index:02d}"
                features[f"{prefix}_mean"] = mean
                features[f"{prefix}_std"] = std
                features[f"{prefix}_min"] = mini
                features[f"{prefix}_max"] = maxi

            for name, values in (("centroid", centroid), ("rolloff", rolloff)):
                mean, std, mini, maxi = compute_mean_std_min_and_max(values)
                features[f"{name}_mean"] = mean
                features[f"{name}_std"] = std
                features[f"{name}_min"] = mini
                features[f"{name}_max"] = maxi

            records.append(features)
        except AudioLoadError as exc:
            print(f"[{split}] REJECT {filename!r}: {exc.reason} ({exc.detail})")
            rejected += 1
            continue

        processed += 1
        if not quiet:
            duration = y.size / sr
            print(
                f"[{split}] {raw_class:14s} {filename[:52]:52s} "
                f"{duration:6.2f}s  MFCC={mfcc.shape} Centroid={centroid.shape} Rolloff={rolloff.shape}"
            )
    df = pd.DataFrame(records)

    print(
        f"[{split}] processed={processed} "
        f"rejected={rejected} selected={len(selected_rows)}"
    )
    path = FEATURES_TEST if split == "test" else FEATURES_TRAIN
    df.to_csv(path, index=False)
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
        default="test",
        help=(
            "Dataset split to inspect. Default: test (80 files, clean labels). "
            "Use 'both' to run train and test sequentially."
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
    # Pending stages.  Add the implementation in scripts/ and call it from
    # here; keep the issue numbers so the team can trace the work.
    # ------------------------------------------------------------------
    #
    # issue #9  - spectral centroid:
    #             STFT magnitude + librosa.feature.spectral_centroid(S=S).
    # issue #10 - spectral rolloff 85%:
    #             librosa.feature.spectral_rolloff(S=S, roll_percent=0.85).
    # issue #12 - temporal aggregation:
    #             mean/std/min/max for the 15 descriptors -> 60 columns.
    # issue #13 - write PROCESSED_ROOT/features_train.csv (2628 x 63).
    # issue #14 - write PROCESSED_ROOT/features_test.csv (80 x 63).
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
