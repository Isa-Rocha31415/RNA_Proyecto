"""Audio loading and MFCC extraction for the instrument-MLP project.

The parameters in this module implement the frozen data contract in
``docs/data_contract.md`` (v1.0).  Do not change them silently: any change
requires a contract bump, re-extraction and a new QA run.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Final, Sequence

import librosa
import numpy as np

# Contract v1.0 - audio loading (§2.1)
SR: Final[int] = 22050
MAX_DURATION_S: Final[float] = 30.0
MIN_DURATION_S: Final[float] = 0.5
RES_TYPE: Final[str] = "soxr_hq"

# Contract v1.0 - MFCC / STFT parameters (§2.2-§2.3)
N_FFT: Final[int] = 2048
HOP_LENGTH: Final[int] = 512
WIN_LENGTH: Final[int] = 2048
WINDOW: Final[str] = "hamming"
N_MFCC: Final[int] = 13
N_MELS: Final[int] = 128
FMIN: Final[float] = 0.0
FMAX: Final[float] = SR / 2.0

# Contract v1.0 - centroid / rolloff / temporal aggregation (§2.4-§2.5)
ROLL_PERCENT: Final[float] = 0.85
STATS: Final[tuple[str, ...]] = ("mean", "std", "min", "max")
N_DESCRIPTORS: Final[int] = N_MFCC + 2

FEATURE_NAMES: Final[tuple[str, ...]] = tuple(
    [f"mfcc_{index:02d}_{stat}" for index in range(1, N_MFCC + 1) for stat in STATS]
    + [f"centroid_{stat}" for stat in STATS]
    + [f"rolloff_{stat}" for stat in STATS]
)
FEATURE_NAMES_SHA256: Final[str] = (
    "9fa18b2a383895d1efe394f77176c860480dffb30f4c306593033f229cae3528"
)
CSV_COLUMNS: Final[tuple[str, ...]] = ("filename", "label", "label_name") + FEATURE_NAMES

# Contract v1.0 - fixed label mapping (§3).  Do not use LabelEncoder.
LABEL_NAMES: Final[tuple[str, ...]] = ("guitar", "drum", "violin", "piano")
LABEL_ALIASES: Final[dict[str, str]] = {
    "guitar": "guitar",
    "guitar_sound": "guitar",
    "sound_guiatr": "guitar",
    "sound_guitar": "guitar",
    "drum": "drum",
    "drum_souund": "drum",
    "sound_drum": "drum",
    "drum_sound": "drum",
    "violin": "violin",
    "violin_sound": "violin",
    "sound_violin": "violin",
    "piano": "piano",
    "piano_sound": "piano",
    "sound_piano": "piano",
}

__all__ = [
    "AudioLoadError",
    "LabelMappingError",
    "SR",
    "MAX_DURATION_S",
    "MIN_DURATION_S",
    "RES_TYPE",
    "ROLL_PERCENT",
    "STATS",
    "N_DESCRIPTORS",
    "FEATURE_NAMES",
    "FEATURE_NAMES_SHA256",
    "CSV_COLUMNS",
    "LABEL_NAMES",
    "LABEL_ALIASES",
    "load_audio",
    "compute_mfcc",
    "compute_stft_magnitude",
    "compute_spectral_centroid",
    "compute_spectral_rolloff",
    "aggregate_temporal_stats",
    "extract_features",
    "normalize_class_name",
    "label_from_class",
    "write_features_csv",
]


class AudioLoadError(Exception):
    """Raised when a file cannot be used under contract v1.0.

    Attributes
    ----------
    reason:
        Stable, machine-readable rejection reason.  The extractor writes this
        value into the manifest's ``rejected`` entries.
    path:
        File that failed validation.
    detail:
        Optional human-readable information for logs and debugging.
    """

    def __init__(self, reason: str, path: str | Path, detail: str = "") -> None:
        self.reason = reason
        self.path = Path(path)
        self.detail = detail

        message = f"{reason}: {self.path}"
        if detail:
            message = f"{message} ({detail})"
        super().__init__(message)


class LabelMappingError(ValueError):
    """Raised when a raw ``Class`` value is not in the v1.0 alias table."""

    def __init__(self, raw_class: str) -> None:
        self.raw_class = raw_class
        super().__init__(f"unknown class label: {raw_class!r}")


def normalize_class_name(raw_class: object) -> str:
    """Normalize a raw metadata ``Class`` value as specified in §3."""

    normalized = str(raw_class).strip().lower()
    normalized = normalized.replace(" ", "_").replace("-", "_")
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized


def label_from_class(raw_class: object) -> tuple[int, str]:
    """Map a raw metadata ``Class`` value to its fixed ``(label, label_name)``.

    The mapping is the frozen v1.0 contract mapping, not an alphabetical
    ``LabelEncoder``.  Unknown aliases raise :class:`LabelMappingError`.
    """

    normalized = normalize_class_name(raw_class)
    try:
        label_name = LABEL_ALIASES[normalized]
    except KeyError as exc:
        raise LabelMappingError(str(raw_class)) from exc

    return LABEL_NAMES.index(label_name), label_name


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Load one audio file according to contract v1.0.

    The file is converted to mono, resampled to 22 050 Hz with ``soxr_hq`` and
    truncated to its first 30 seconds.  No amplitude normalization, silence
    trimming or zero-padding is applied.

    Parameters
    ----------
    path:
        Audio file to load.

    Returns
    -------
    tuple[np.ndarray, int]
        ``y`` as a 1-D ``float32`` array and the sampling rate (22 050).

    Raises
    ------
    AudioLoadError
        If the file is unreadable, empty, not mono, not 22 050 Hz, contains
        NaN/Inf, or is shorter than 0.5 seconds.  The ``reason`` attribute
        identifies the rejection cause.
    """

    audio_path = Path(path)

    if not audio_path.is_file():
        raise AudioLoadError(
            "unreadable",
            audio_path,
            "file does not exist or is not a regular file",
        )

    try:
        y, sr = librosa.load(
            audio_path,
            sr=SR,
            mono=True,
            duration=MAX_DURATION_S,
            res_type=RES_TYPE,
        )
    except Exception as exc:
        raise AudioLoadError("unreadable", audio_path, str(exc)) from exc

    if int(sr) != SR:
        raise AudioLoadError("unexpected_sr", audio_path, f"sr={sr}")
    sr = int(sr)

    y = np.asarray(y)

    if y.ndim != 1:
        raise AudioLoadError("not_mono", audio_path, f"shape={y.shape}")

    if y.size == 0:
        raise AudioLoadError("empty", audio_path)

    if y.dtype != np.float32:
        raise AudioLoadError("unexpected_dtype", audio_path, str(y.dtype))

    if not np.isfinite(y).all():
        raise AudioLoadError("non_finite", audio_path)

    duration_s = y.size / sr
    if duration_s < MIN_DURATION_S:
        raise AudioLoadError(
            "too_short",
            audio_path,
            f"{duration_s:.6f}s < {MIN_DURATION_S}s",
        )

    # ``duration=30.0`` already truncates reads.  This guard makes the maximum
    # explicit if a resampler ever returns one sample beyond the boundary.
    max_samples = int(MAX_DURATION_S * sr)
    if y.size > max_samples:
        y = y[:max_samples]

    return y, sr


def compute_mfcc(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Compute the 13 MFCCs defined by contract v1.0.

    The computation uses the time-domain signal ``y`` directly.  It does not
    reuse the STFT magnitude used later for centroid/rolloff, because
    ``librosa.feature.mfcc(S=...)`` expects a log-power mel spectrogram.

    Parameters
    ----------
    y:
        Mono audio signal, normally produced by :func:`load_audio`.
    sr:
        Sampling rate.  Contract v1.0 only allows 22 050 Hz.

    Returns
    -------
    np.ndarray
        MFCC matrix with shape ``(13, T)``, where
        ``T = 1 + len(y) // 512`` for ``center=True``.
    """

    if sr != SR:
        raise ValueError(f"contract v1.0 requires sr={SR}, got {sr}")

    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D, got shape {y.shape}")
    if y.size == 0:
        raise ValueError("y must not be empty")
    if not np.isfinite(y).all():
        raise ValueError("y contains NaN or Inf")

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        dct_type=2,
        norm="ortho",
        lifter=0,
        mel_norm="slaney",
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
        center=True,
        pad_mode="constant",
        power=2.0,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        htk=False,
    )

    expected_frames = 1 + y.size // HOP_LENGTH
    expected_shape = (N_MFCC, expected_frames)
    if mfcc.shape != expected_shape:
        raise RuntimeError(
            f"unexpected MFCC shape {mfcc.shape}; expected {expected_shape}"
        )

    return mfcc


def compute_stft_magnitude(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Compute the magnitude STFT defined by contract v1.0 (§2.2).

    Returns ``S`` with shape ``(1 + n_fft // 2, T)``.  The caller reuses this
    matrix for both spectral centroid and spectral rolloff.
    """

    if sr != SR:
        raise ValueError(f"contract v1.0 requires sr={SR}, got {sr}")

    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D, got shape {y.shape}")
    if y.size == 0:
        raise ValueError("y must not be empty")
    if not np.isfinite(y).all():
        raise ValueError("y contains NaN or Inf")

    spectrum = librosa.stft(
        y,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
        center=True,
        pad_mode="constant",
    )
    magnitude = np.abs(spectrum)

    expected_frames = 1 + y.size // HOP_LENGTH
    expected_shape = (1 + N_FFT // 2, expected_frames)
    if magnitude.shape != expected_shape:
        raise RuntimeError(
            f"unexpected STFT magnitude shape {magnitude.shape}; "
            f"expected {expected_shape}"
        )

    return magnitude


def compute_spectral_centroid(S: np.ndarray, sr: int = SR) -> np.ndarray:
    """Return the per-frame spectral centroid computed from ``S`` (§2.4)."""

    if sr != SR:
        raise ValueError(f"contract v1.0 requires sr={SR}, got {sr}")

    S = np.asarray(S)
    if S.ndim != 2 or S.shape[1] == 0:
        raise ValueError(f"S must be a non-empty 2-D magnitude STFT, got {S.shape}")
    if not np.isfinite(S).all():
        raise ValueError("S contains NaN or Inf")

    centroid = librosa.feature.spectral_centroid(S=S, sr=sr, freq=None)[0]
    return np.asarray(centroid)


def compute_spectral_rolloff(S: np.ndarray, sr: int = SR) -> np.ndarray:
    """Return the per-frame 85 % spectral rolloff computed from ``S`` (§2.4)."""

    if sr != SR:
        raise ValueError(f"contract v1.0 requires sr={SR}, got {sr}")

    S = np.asarray(S)
    if S.ndim != 2 or S.shape[1] == 0:
        raise ValueError(f"S must be a non-empty 2-D magnitude STFT, got {S.shape}")
    if not np.isfinite(S).all():
        raise ValueError("S contains NaN or Inf")

    rolloff = librosa.feature.spectral_rolloff(
        S=S,
        sr=sr,
        freq=None,
        roll_percent=ROLL_PERCENT,
    )[0]
    return np.asarray(rolloff)


def aggregate_temporal_stats(descriptors: np.ndarray) -> np.ndarray:
    """Aggregate 15 descriptors over frames into the 60 contract features.

    ``descriptors`` must have shape ``(15, T)``.  The returned vector follows
    the exact descriptor-major, stat-minor order of §4, with ``float64``
    population statistics (``ddof=0``).
    """

    values = np.asarray(descriptors, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != N_DESCRIPTORS:
        raise ValueError(
            f"descriptors must have shape ({N_DESCRIPTORS}, T), got {values.shape}"
        )
    if values.shape[1] == 0:
        raise ValueError("descriptors must contain at least one frame")
    if not np.isfinite(values).all():
        raise ValueError("descriptors contain NaN or Inf")

    stats = np.stack(
        [
            np.mean(values, axis=1, dtype=np.float64),
            np.std(values, axis=1, dtype=np.float64, ddof=0),
            np.min(values, axis=1).astype(np.float64),
            np.max(values, axis=1).astype(np.float64),
        ],
        axis=1,
    )
    return stats.reshape(-1)


def extract_features(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Extract the complete 60-dimensional feature vector for one signal.

    This is the end-to-end path for issues #8, #9, #10 and #12: MFCC, centroid
    and rolloff are aggregated with mean/std/min/max.
    """

    mfcc = compute_mfcc(y, sr)
    stft_magnitude = compute_stft_magnitude(y, sr)
    centroid = compute_spectral_centroid(stft_magnitude, sr)
    rolloff = compute_spectral_rolloff(stft_magnitude, sr)

    if mfcc.shape[1] != centroid.size or centroid.size != rolloff.size:
        raise RuntimeError(
            "inconsistent frame counts: "
            f"mfcc={mfcc.shape[1]}, centroid={centroid.size}, "
            f"rolloff={rolloff.size}"
        )

    descriptors = np.vstack([mfcc, centroid[np.newaxis, :], rolloff[np.newaxis, :]])
    features = aggregate_temporal_stats(descriptors)
    if features.shape != (len(FEATURE_NAMES),):
        raise RuntimeError(
            f"unexpected feature vector shape {features.shape}; "
            f"expected {(len(FEATURE_NAMES),)}"
        )
    return features


def write_features_csv(path: str | Path, rows: Sequence[dict[str, object]]) -> Path:
    """Write one contract v1.0 feature CSV atomically (§5.1).

    Each row must provide ``filename``, ``label``, ``label_name`` and
    ``features`` (a 60-element sequence).  Rows are sorted by ``filename`` using
    Python's Unicode string order, and float values use ``%.17g``.
    """

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    filenames: list[str] = []
    for row in rows:
        filename = str(row["filename"])
        if filename in filenames:
            raise ValueError(f"duplicate filename in feature rows: {filename!r}")
        filenames.append(filename)

    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        try:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(CSV_COLUMNS)

            for row in sorted(rows, key=lambda item: str(item["filename"])):
                features = np.asarray(row["features"], dtype=np.float64)
                if features.shape != (len(FEATURE_NAMES),):
                    raise ValueError(
                        "each row must contain "
                        f"{len(FEATURE_NAMES)} features, got {features.shape}"
                    )
                if not np.isfinite(features).all():
                    raise ValueError(
                        f"non-finite features for {row['filename']!r}"
                    )

                label = int(row["label"])
                label_name = str(row["label_name"])
                if label not in range(len(LABEL_NAMES)):
                    raise ValueError(f"invalid label {label} for {row['filename']!r}")
                if label_name != LABEL_NAMES[label]:
                    raise ValueError(
                        f"label {label} and label_name {label_name!r} disagree"
                    )

                writer.writerow(
                    [
                        str(row["filename"]),
                        label,
                        label_name,
                        *(format(float(value), ".17g") for value in features),
                    ]
                )
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    temporary_path.replace(output_path)
    return output_path
