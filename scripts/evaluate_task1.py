#!/usr/bin/env python3
"""Task 1 -- closed-set language identification (Section II-B, Table I/II/III).

Reports micro and macro accuracy on a manifest split (default: flag=2,
validation on new speakers), using any fitted backend (cosine / PLDA / BA-LR).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from extract_embeddings import load_model
from tidylang.backends import BALRBackend, CosineBackend, PLDABackend
from tidylang.data import read_unified_manifest
from tidylang.embeddings import extract_embeddings
from tidylang.metrics import micro_macro_accuracy

BACKENDS = {"cosine": CosineBackend, "plda": PLDABackend, "balr": BALRBackend}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--manifest_file", required=True)
    p.add_argument("--dataset_roots", nargs="+", required=True)
    p.add_argument("--split_flag", type=int, default=2)
    p.add_argument("--backend", choices=list(BACKENDS), default="cosine")
    p.add_argument("--backend_path", default=None,
                    help="Fitted backend state from fit_backend.py. Not needed for "
                         "--backend cosine (uses the trained classifier centroids directly).")
    p.add_argument("--audio_len", type=int, default=64600)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--results_file", default=None)
    args = p.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    model, idx_to_language = load_model(args.checkpoint_dir, device)
    language_to_idx = {lang: idx for idx, lang in idx_to_language.items()}

    samples = read_unified_manifest(args.manifest_file, split_flag=args.split_flag)
    samples = [(path, lang) for path, lang in samples if lang in language_to_idx]
    paths = [path for path, _ in samples]
    true_labels = np.array([language_to_idx[lang] for _, lang in samples])

    embeddings = extract_embeddings(model, paths, args.dataset_roots, device,
                                     batch_size=args.batch_size, audio_len=args.audio_len)
    test_matrix = np.stack([embeddings[p] for p in paths])

    if args.backend == "cosine" and args.backend_path is None:
        # Use the classifier's own row vectors -- Eq. 2, exactly what was trained.
        keys_order = [idx_to_language[i] for i in range(len(idx_to_language))]
        scores = model.classifier.cosine_logits(torch.from_numpy(test_matrix).to(device))
        scores = scores.detach().cpu().numpy()
    else:
        if args.backend_path is None:
            raise SystemExit(f"--backend_path is required for --backend {args.backend}")
        backend = BACKENDS[args.backend].load(args.backend_path)
        keys_order = backend.keys
        scores = backend.score_matrix(test_matrix)

    key_to_class_idx = {key: language_to_idx[key] for key in keys_order if key in language_to_idx}
    pred_col = scores.argmax(axis=1)
    predictions = np.array([key_to_class_idx[keys_order[c]] for c in pred_col])

    micro, macro = micro_macro_accuracy(true_labels, predictions, len(idx_to_language))
    print(f"Task 1 -- {args.backend} backend, split_flag={args.split_flag}, n={len(paths)}")
    print(f"  Micro accuracy: {micro:.2f}%")
    print(f"  Macro accuracy: {macro:.2f}%")

    if args.results_file:
        with open(args.results_file, "w") as f:
            json.dump({"micro_accuracy": micro, "macro_accuracy": macro, "num_samples": len(paths)}, f, indent=2)


if __name__ == "__main__":
    main()
