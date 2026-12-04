"""Audio loading and MFCC extraction for the instrument-MLP project.

The parameters in this module implement the frozen data contract in
``docs/data_contract.md`` (v1.0).  Do not change them silently: any change
requires a contract bump, re-extraction and a new QA run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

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

__all__ = [
    "AudioLoadError",
    "SR",
    "MAX_DURATION_S",
    "MIN_DURATION_S",
    "RES_TYPE",
    "load_audio",
    "compute_mfcc",
    "compute_centroid_and_rolloff",
    "compute_mean_std_min_and_max"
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


def compute_stft(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Return the magnitude STFT specified by contract v1.0."""
    if sr != SR:
        raise ValueError(f"contract v1.0 requires sr={SR}, got {sr}")

    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D, got shape {y.shape}")
    if y.size == 0:
        raise ValueError("y must not be empty")
    if not np.isfinite(y).all():
        raise ValueError("y contains NaN or Inf")

    sftf = librosa.stft(
        y=y,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
        center=True,
        pad_mode="constant",
    )
    sftf = np.abs(sftf)
    return sftf

def compute_centroid_and_rolloff(
    y: np.ndarray, sr: int = SR
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spectral centroid and 85% rolloff from the STFT magnitude."""
    if sr != SR:
        raise ValueError(f"contract v1.0 requires sr={SR}, got {sr}")
    sftf = compute_stft(y, sr)
    centroid = librosa.feature.spectral_centroid(S=sftf, sr=sr, freq=None)[0]
    rolloff = librosa.feature.spectral_rolloff(
        S=sftf, sr=sr, freq=None, roll_percent=0.85
    )[0]
    return centroid, rolloff

def compute_mean_std_min_and_max(
    y: np.ndarray,
) -> tuple[np.float64, np.float64, np.float64, np.float64]:
    """Return population mean/std and extrema as float64 values."""
    y = np.asarray(y)
    if y.size == 0:
        raise ValueError("y must not be empty")
    if not np.isfinite(y).all():
        raise ValueError("y contains NaN or Inf")

    mean = np.float64(np.mean(y, dtype=np.float64))
    std = np.float64(np.std(y, dtype=np.float64, ddof=0))
    mini = np.float64(np.min(y))
    maxi = np.float64(np.max(y))
    return mean, std, mini, maxi