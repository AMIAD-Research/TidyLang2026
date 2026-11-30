"""Audio I/O helpers shared by training, embedding extraction and evaluation."""
from __future__ import annotations

import os
import random

import numpy as np
import soundfile as sf
import torch
import torchaudio


def resolve_path(relative_path: str, dataset_roots: list[str]) -> str | None:
    """Find ``relative_path`` under one of several dataset root directories."""
    for root in dataset_roots:
        candidate = os.path.join(root, relative_path)
        if os.path.exists(candidate):
            return candidate
    return None


def load_waveform(path: str, target_sr: int = 16000) -> torch.Tensor | None:
    """Load a mono waveform resampled to ``target_sr``. Returns ``None`` on
    any I/O error so callers can skip/pad instead of crashing a batch.
    """
    try:
        waveform, sr = sf.read(path, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(waveform.mean(axis=1))  # downmix to mono
        if sr != target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        return waveform
    except Exception:
        return None


def fixed_crop_or_pad(waveform: torch.Tensor, num_samples: int, train: bool) -> torch.Tensor:
    """Crop (random offset if ``train``, else centered) or zero-pad to an
    exact length, as required to batch variable-length utterances.
    """
    length = waveform.shape[0]
    if length >= num_samples:
        start = random.randint(0, length - num_samples) if train else (length - num_samples) // 2
        return waveform[start:start + num_samples]
    pad = num_samples - length
    return torch.nn.functional.pad(waveform, (0, pad))


def sample_segment_length(sr: int, segment_seconds) -> int:
    """``segment_seconds`` is either a fixed float (stage 1) or a
    ``(min_s, max_s)`` tuple sampled uniformly (stage 2 variable-length
    fine-tuning, Section IV-B of the paper).
    """
    if isinstance(segment_seconds, (tuple, list)):
        low, high = segment_seconds
        seconds = random.uniform(low, high)
    else:
        seconds = segment_seconds
    return int(round(seconds * sr))
