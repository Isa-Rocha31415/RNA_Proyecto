"""Contract tests for ``scripts.extract_features.compute_mfcc``."""

from __future__ import annotations

import csv
from pathlib import Path

import librosa
import numpy as np
import pytest

from scripts.extract_features import (
    HOP_LENGTH,
    SR,
    compute_mfcc,
    load_audio,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "dataset" / "data"
TEST_METADATA = RAW_ROOT / "Metadata_Test.csv"
TEST_AUDIO_ROOT = RAW_ROOT / "Test_submission"


def make_tone(samples: int = 22050, sr: int = SR) -> np.ndarray:
    t = np.arange(samples, dtype=np.float64) / sr
    return (0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def test_matches_literal_contract_call(write_wav):
    path = write_wav(duration=1.0)
    y, sr = load_audio(path)

    actual = compute_mfcc(y, sr)

    expected = librosa.feature.mfcc(
        y=y,
        sr=22050,
        n_mfcc=13,
        dct_type=2,
        norm="ortho",
        lifter=0,
        mel_norm="slaney",
        n_fft=2048,
        hop_length=512,
        win_length=2048,
        window="hamming",
        center=True,
        pad_mode="constant",
        power=2.0,
        n_mels=128,
        fmin=0.0,
        fmax=11025.0,
        htk=False,
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("samples", "expected_frames"),
    [
        (11025, 22),      # 0.5 s
        (22050, 44),      # 1 s
        (661500, 1292),   # 30 s
    ],
)
def test_shape_is_13_by_t(samples, expected_frames):
    y = make_tone(samples)

    mfcc = compute_mfcc(y)

    assert mfcc.shape == (13, expected_frames)
    assert mfcc.shape[1] == 1 + y.size // HOP_LENGTH
    assert np.isfinite(mfcc).all()


def test_does_not_modify_input_signal():
    y = make_tone()
    original = y.copy()

    compute_mfcc(y)

    np.testing.assert_array_equal(y, original)


def test_rejects_wrong_sample_rate():
    y = make_tone()

    with pytest.raises(ValueError, match="22050"):
        compute_mfcc(y, sr=16000)


def test_rejects_multi_channel_input():
    y = np.zeros((22050, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="1-D"):
        compute_mfcc(y)


def test_rejects_empty_signal():
    with pytest.raises(ValueError, match="empty"):
        compute_mfcc(np.array([], dtype=np.float32))


def test_rejects_non_finite_signal():
    y = make_tone()
    y[0] = np.nan

    with pytest.raises(ValueError, match="NaN"):
        compute_mfcc(y)


@pytest.mark.skipif(
    not (TEST_METADATA.is_file() and TEST_AUDIO_ROOT.is_dir()),
    reason="dataset/data not downloaded; run python dataset/Musical_instruments.py",
)
def test_one_audio_per_class_has_shape_13_by_t():
    with TEST_METADATA.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    first_file_by_class: dict[str, str] = {}
    for row in rows:
        first_file_by_class.setdefault(row["Class"], row["FileName"])

    assert len(first_file_by_class) == 4
    assert len(set(first_file_by_class.values())) == 4

    files_by_name: dict[str, list[Path]] = {}
    for path in TEST_AUDIO_ROOT.rglob("*.wav"):
        files_by_name.setdefault(path.name, []).append(path)

    for class_name, filename in sorted(first_file_by_class.items()):
        matches = files_by_name.get(filename, [])
        assert len(matches) == 1, (
            f"{filename} for class {class_name!r} appears {len(matches)} times"
        )

        y, sr = load_audio(matches[0])
        mfcc = compute_mfcc(y, sr)

        assert sr == SR
        assert mfcc.shape == (13, 1 + y.size // HOP_LENGTH)
        assert np.isfinite(mfcc).all()
