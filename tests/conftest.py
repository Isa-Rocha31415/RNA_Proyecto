"""Shared pytest helpers for the feature-extraction tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def write_wav(tmp_path: Path):
    """Return a helper that writes a synthetic WAV file into ``tmp_path``."""

    def _write_wav(
        name: str = "audio.wav",
        *,
        duration: float = 1.0,
        sr: int = 22050,
        channels: int = 1,
        amplitude: float = 0.1,
        frequency: float = 440.0,
        samples: int | None = None,
    ) -> Path:
        n_samples = samples if samples is not None else int(round(duration * sr))
        t = np.arange(n_samples, dtype=np.float64) / sr
        tone = amplitude * np.sin(2.0 * np.pi * frequency * t)

        if channels == 1:
            data = tone.astype(np.float32)
        else:
            data = np.column_stack([tone] * channels).astype(np.float32)

        path = tmp_path / name
        sf.write(path, data, sr, subtype="FLOAT")
        return path

    return _write_wav
