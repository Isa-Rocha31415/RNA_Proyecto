from __future__ import annotations

import csv
from pathlib import Path

import librosa
import numpy as np
import pytest

from scripts.extract_features import (
    HOP_LENGTH,
    N_DESCRIPTORS,
    ROLL_PERCENT,
    SR,
    load_audio,
    compute_stft,
    compute_centroid_and_rolloff,
    compute_mean_std_min_and_max,
    WIN_LENGTH,
    WINDOW,
    aggregate_temporal_stats,
    compute_spectral_centroid,
    compute_spectral_rolloff,
    compute_stft_magnitude,
    load_audio,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "dataset" / "data"
TEST_METADATA = RAW_ROOT / "Metadata_Test.csv"
TEST_AUDIO_ROOT = RAW_ROOT / "Test_submission"

def make_tone(samples: int = 22050, sr: int = SR) -> np.ndarray:
    t = np.arange(samples, dtype=np.float64) / sr
    return (0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

#test para compute sftf
def test_compute_sftf_equals_sftf(write_wav):
    path = write_wav(duration=1)
    y, sr = load_audio(path)
    actual = compute_stft(y, sr)
    expected = np.abs(
        librosa.stft(
            y=y,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window=WINDOW,
            center=True,
            pad_mode="constant",
        )
    )

    np.testing.assert_array_equal(actual, expected)

def test_does_not_modified_input_signal():
    y = make_tone()
    original = y.copy()

    compute_stft(y)
    np.testing.assert_array_equal(original, y)

def test_stft_rejects_wrong_sr():
    y = make_tone()
    with pytest.raises(ValueError, match="22050"):
        compute_stft(y, 16000)

def test_rejects_empy_signal():
    with pytest.raises(ValueError, match="empty"):
        compute_stft(np.array([], dtype=np.float32))

def test_rejects_multi_chanel():
    y = np.zeros((22050, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="1-D"):
        compute_stft(y, sr=SR)

def test_rejects_non_finite_signal():
    y = make_tone()
    y[0] = np.nan

    with pytest.raises(ValueError, match="NaN"):
        compute_stft(y, sr=SR)

#test para compute centroid and rolloff

def test_rejects_wrong_sr():
    y = make_tone()
    with pytest.raises(ValueError, match="22050"):
        centroid, rolloff = compute_centroid_and_rolloff(y, 16000)


def test_centroid_and_rolloff_match_contract_stft_input():
    y = make_tone()
    S = compute_stft_magnitude(y, SR)

    expected_centroid = librosa.feature.spectral_centroid(S=S, sr=SR, freq=None)[0]
    expected_rolloff = librosa.feature.spectral_rolloff(
        S=S, sr=SR, freq=None, roll_percent=ROLL_PERCENT
    )[0]

    np.testing.assert_array_equal(compute_spectral_centroid(S, SR), expected_centroid)
    np.testing.assert_array_equal(compute_spectral_rolloff(S, SR), expected_rolloff)


def test_summary_statistics_are_float64():
    mean, std, mini, maxi = compute_mean_std_min_and_max(
        np.array([1.0, 2.0, 3.0], dtype=np.float32)
    )

    assert all(value.dtype == np.float64 for value in (mean, std, mini, maxi))
    
def test_aggregate_temporal_stats_is_float64():
    descriptors = np.ones((N_DESCRIPTORS, 10), dtype=np.float32)
    features = aggregate_temporal_stats(descriptors)

    assert features.shape == (N_DESCRIPTORS * 4,)
    assert features.dtype == np.float64
