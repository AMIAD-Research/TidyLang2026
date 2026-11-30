"""Batched embedding extraction, shared by backend fitting, Task 1/2
evaluation and challenge-submission prediction.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from tqdm import tqdm

from .audio import fixed_crop_or_pad, load_waveform, resolve_path


@torch.no_grad()
def extract_embeddings(model, file_paths: list[str], dataset_roots: list[str], device: str,
                        batch_size: int = 32, audio_len: int = 64600,
                        cache_dir: str | None = None) -> dict[str, np.ndarray]:
    """Extracts one L2-normalized embedding per unique file path.

    Args:
        model: a :class:`tidylang.model.LanguageRecognitionModel` in eval mode.
        file_paths: utterance paths (duplicates are de-duplicated automatically).
        dataset_roots: directories searched (in order) for each relative path.
        audio_len: fixed number of samples utterances are padded/cropped to
            (center crop at inference, unlike the random crop used in training).
        cache_dir: optional directory to persist/reuse per-utterance ``.npy``
            embeddings across repeated evaluation runs.

    Returns:
        ``{file_path: embedding}`` with ``embedding`` of shape ``(D,)``, L2-normalized.
    """
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    unique_paths = sorted(set(file_paths))
    embeddings: dict[str, np.ndarray] = {}
    missing: list[str] = []

    pending = []
    for path in unique_paths:
        cache_file = os.path.join(cache_dir, path.replace("/", "_") + ".npy") if cache_dir else None
        if cache_file and os.path.exists(cache_file):
            embeddings[path] = np.load(cache_file)
        else:
            pending.append((path, cache_file))

    for start in tqdm(range(0, len(pending), batch_size), desc="Extracting embeddings"):
        batch = pending[start:start + batch_size]
        waveforms, valid_paths, valid_caches = [], [], []
        for path, cache_file in batch:
            full_path = resolve_path(path, dataset_roots)
            waveform = load_waveform(full_path) if full_path else None
            if waveform is None:
                missing.append(path)
                continue
            waveforms.append(fixed_crop_or_pad(waveform, audio_len, train=False))
            valid_paths.append(path)
            valid_caches.append(cache_file)

        if not waveforms:
            continue

        batch_tensor = torch.stack(waveforms).to(device)
        emb = torch.nn.functional.normalize(model.embed(batch_tensor), p=2, dim=1)
        emb = emb.cpu().numpy()

        for path, cache_file, vec in zip(valid_paths, valid_caches, emb):
            embeddings[path] = vec
            if cache_file:
                np.save(cache_file, vec)

    if missing:
        print(f"WARNING: {len(missing)} utterance(s) could not be loaded "
              f"(missing file or decode error); their score/prediction will be degraded.")
        zero = np.zeros(next(iter(embeddings.values())).shape, dtype=np.float32) if embeddings else None
        for path in missing:
            embeddings.setdefault(path, zero)

    return embeddings
