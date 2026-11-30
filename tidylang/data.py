"""Manifest, enrollment and trial-list readers for the TidyLang data formats.

Formats (see README.md "Data formats" section for full details):

- **Unified training manifest** (tab-separated): ``flag  file_path  language``
  with flag in {1: train, 2: val (new speakers), 3: val cross-lingual}.
- **Enrollment manifest** (tab-separated, Task 2): ``enrollment_id  file_1 ...
  file_n`` -- all utterances for one enrollment identity (20-65s total).
- **Trial list** (Task 2, dev): ``label  enrollment_id  test_utterance``.
- **Pair list** (Task 2, challenge submission, no label): ``enrollment_id
  test_utterance``.
- **LID file list** (Task 1, challenge submission, no label): one file path
  per line.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.utils.data import Dataset

from .audio import fixed_crop_or_pad, load_waveform, resolve_path, sample_segment_length


def read_unified_manifest(manifest_file: str, split_flag: int | None = None):
    """Returns a list of ``(file_path, language)`` tuples, optionally
    filtered to a single split flag.
    """
    samples = []
    with open(manifest_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            flag, file_path, language = parts
            if split_flag is not None and flag != str(split_flag):
                continue
            samples.append((file_path, language))
    return samples


def build_language_mapping(samples) -> dict[str, int]:
    languages = sorted({language for _, language in samples})
    return {language: idx for idx, language in enumerate(languages)}


def read_enrollment_manifest(manifest_file: str) -> dict[str, list[str]]:
    manifest = {}
    with open(manifest_file) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                manifest[parts[0]] = parts[1:]
    return manifest


def read_trial_list(trials_file: str):
    """Dev trial list with ground-truth labels: ``label enrollment_id
    test_utterance`` (whitespace separated).
    """
    trials = []
    with open(trials_file) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                trials.append((int(parts[0]), parts[1], parts[2]))
    return trials


def read_pair_list(pairs_file: str):
    """Challenge submission pair list (no label): ``enrollment_id
    test_utterance``.
    """
    pairs = []
    with open(pairs_file) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                pairs.append((parts[0], parts[1]))
    return pairs


def read_file_list(list_file: str) -> list[str]:
    with open(list_file) as f:
        return [line.strip() for line in f if line.strip()]


@dataclass
class ManifestDataset(Dataset):
    """Loads full, un-cropped waveforms for one split of the unified manifest.

    Segment cropping/padding is deliberately *not* done here -- see
    :class:`RandomSegmentCollate` -- because stage 2's variable-length
    fine-tuning (Section IV-B) samples a *different* segment length for every
    training step, and all items of a batch must share one length to be
    stacked into a tensor. Sampling per-item (as an earlier version of this
    dataset did) breaks batching; sampling once per batch, in the collate
    function, does not.
    """

    manifest_file: str
    dataset_roots: list[str]
    language_to_idx: dict[str, int]
    split_flag: int | None = None
    sample_rate: int = 16000
    samples: list = field(init=False)

    def __post_init__(self):
        self.samples = [
            (path, lang) for path, lang in read_unified_manifest(self.manifest_file, self.split_flag)
            if lang in self.language_to_idx
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, language = self.samples[idx]
        full_path = resolve_path(file_path, self.dataset_roots)
        waveform = load_waveform(full_path, self.sample_rate) if full_path else None
        if waveform is None:
            waveform = torch.zeros(1)  # cropped/padded to the batch's shared length at collate time
        return waveform, file_path, torch.tensor(self.language_to_idx[language], dtype=torch.long)


class RandomSegmentCollate:
    """Collate function that samples ONE segment length per batch and crops
    (or pads) every item in that batch to it, so they can be stacked.

    ``segment_seconds`` is a fixed float for stage-1 training/validation, or
    a ``(min_s, max_s)`` range re-sampled on every batch for stage-2
    variable-length fine-tuning (Section IV-B).
    """

    def __init__(self, sample_rate: int, segment_seconds: float | tuple[float, float], train: bool):
        self.sample_rate = sample_rate
        self.segment_seconds = segment_seconds
        self.train = train

    def __call__(self, batch):
        waveforms, paths, labels = zip(*batch)
        num_samples = sample_segment_length(self.sample_rate, self.segment_seconds)
        cropped = [fixed_crop_or_pad(w, num_samples, train=self.train) for w in waveforms]
        return torch.stack(cropped), list(paths), torch.stack(labels)
