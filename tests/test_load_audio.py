"""Contract tests for ``scripts.extract_features.load_audio``."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from scripts.extract_features import AudioLoadError, load_audio


def test_uses_exact_contract_parameters(write_wav):
    path = write_wav()
    y = np.zeros(22050, dtype=np.float32)

    with patch(
        "scripts.extract_features.librosa.load", return_value=(y, 22050)
    ) as mocked:
        loaded_y, loaded_sr = load_audio(path)

    mocked.assert_called_once_with(
        path,
        sr=22050,
        mono=True,
        duration=30.0,
        res_type="soxr_hq",
    )
    assert loaded_sr == 22050
    assert loaded_y.dtype == np.float32


def test_returns_mono_float32_at_22050(write_wav):
    path = write_wav(duration=1.0, channels=1)

    y, sr = load_audio(path)

    assert sr == 22050
    assert y.ndim == 1
    assert y.shape == (22050,)
    assert y.dtype == np.float32
    assert np.isfinite(y).all()


def test_downmixes_stereo(write_wav):
    path = write_wav(duration=1.0, channels=2, amplitude=0.1)

    y, sr = load_audio(path)

    expected = 0.1 * np.sin(
        2.0 * np.pi * 440.0 * np.arange(22050, dtype=np.float64) / 22050
    )
    assert sr == 22050
    np.testing.assert_allclose(y, expected, atol=1e-6)


def test_resamples_44100_to_22050(write_wav):
    path = write_wav(duration=1.0, sr=44100)

    y, sr = load_audio(path)

    assert sr == 22050
    assert abs(y.size - 22050) <= 1


def test_truncates_to_first_30_seconds(write_wav):
    path = write_wav(duration=31.0)

    y, sr = load_audio(path)

    assert sr == 22050
    assert y.size == 30 * 22050


def test_accepts_exactly_half_second(write_wav):
    path = write_wav(samples=11025)

    y, sr = load_audio(path)

    assert sr == 22050
    assert y.size == 11025


def test_rejects_just_below_half_second(write_wav):
    path = write_wav(samples=11024)

    with pytest.raises(AudioLoadError) as exc_info:
        load_audio(path)

    assert exc_info.value.reason == "too_short"


def test_rejects_missing_file(tmp_path):
    path = tmp_path / "does_not_exist.wav"

    with pytest.raises(AudioLoadError) as exc_info:
        load_audio(path)

    assert exc_info.value.reason == "unreadable"


def test_rejects_empty_signal(tmp_path):
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")

    with patch(
        "scripts.extract_features.librosa.load",
        return_value=(np.array([], dtype=np.float32), 22050),
    ):
        with pytest.raises(AudioLoadError) as exc_info:
            load_audio(path)

    assert exc_info.value.reason == "empty"


def test_rejects_non_finite_signal(tmp_path):
    path = tmp_path / "nan.wav"
    path.write_bytes(b"")
    y = np.full(22050, np.nan, dtype=np.float32)

    with patch(
        "scripts.extract_features.librosa.load", return_value=(y, 22050)
    ):
        with pytest.raises(AudioLoadError) as exc_info:
            load_audio(path)

    assert exc_info.value.reason == "non_finite"


def test_rejects_multi_channel_result(tmp_path):
    path = tmp_path / "stereo.wav"
    path.write_bytes(b"")
    y = np.zeros((22050, 2), dtype=np.float32)

    with patch(
        "scripts.extract_features.librosa.load", return_value=(y, 22050)
    ):
        with pytest.raises(AudioLoadError) as exc_info:
            load_audio(path)

    assert exc_info.value.reason == "not_mono"


def test_rejects_wrong_sample_rate(tmp_path):
    path = tmp_path / "wrong_sr.wav"
    path.write_bytes(b"")
    y = np.zeros(22050, dtype=np.float32)

    with patch(
        "scripts.extract_features.librosa.load", return_value=(y, 16000)
    ):
        with pytest.raises(AudioLoadError) as exc_info:
            load_audio(path)

    assert exc_info.value.reason == "unexpected_sr"


def test_rejects_wrong_dtype(tmp_path):
    path = tmp_path / "wrong_dtype.wav"
    path.write_bytes(b"")
    y = np.zeros(22050, dtype=np.float64)

    with patch(
        "scripts.extract_features.librosa.load", return_value=(y, 22050)
    ):
        with pytest.raises(AudioLoadError) as exc_info:
            load_audio(path)

    assert exc_info.value.reason == "unexpected_dtype"


def test_does_not_normalize_amplitude(write_wav):
    path = write_wav(duration=1.0, amplitude=0.1)

    y, _ = load_audio(path)

    expected = 0.1 * np.sin(
        2.0 * np.pi * 440.0 * np.arange(22050, dtype=np.float64) / 22050
    )
    np.testing.assert_allclose(y, expected, atol=1e-6)


def test_does_not_trim_silence(tmp_path):
    sr = 22050
    n_samples = sr
    data = np.zeros(n_samples, dtype=np.float32)
    data[4410:17640] = 0.1 * np.sin(
        2.0 * np.pi * 440.0 * np.arange(13230, dtype=np.float64) / sr
    ).astype(np.float32)
    path = tmp_path / "with_silence.wav"
    sf.write(path, data, sr, subtype="FLOAT")

    y, out_sr = load_audio(path)

    assert out_sr == sr
    assert y.size == n_samples
    assert y[0] == 0.0
    assert y[-1] == 0.0


def test_accepts_string_path(write_wav):
    path = write_wav()

    y, sr = load_audio(str(path))

    assert sr == 22050
    assert y.size == 22050
