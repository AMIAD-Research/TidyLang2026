#!/usr/bin/env python3
"""Task 2 -- few-shot, open-set language verification (Section II-B, Table II/IV).

Scores a trial list (``label enrollment_id test_utterance``) against a
fitted backend (cosine / PLDA / BA-LR, from fit_backend.py with
--enrollment_manifest), and reports EER and minDCF (p_target=0.01, as used
on the official leaderboard).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from extract_embeddings import load_model
from tidylang.backends import BALRBackend, CosineBackend, PLDABackend
from tidylang.data import read_trial_list
from tidylang.embeddings import extract_embeddings
from tidylang.metrics import compute_eer, compute_min_dcf

BACKENDS = {"cosine": CosineBackend, "plda": PLDABackend, "balr": BALRBackend}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--trials_file", required=True)
    p.add_argument("--dataset_roots", nargs="+", required=True)
    p.add_argument("--backend", choices=list(BACKENDS), required=True)
    p.add_argument("--backend_path", required=True,
                    help="Backend fitted on the matching --enrollment_manifest (fit_backend.py).")
    p.add_argument("--audio_len", type=int, default=64600)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--results_file", default=None)
    args = p.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(args.checkpoint_dir, device)

    trials = read_trial_list(args.trials_file)
    test_paths = sorted({utt for _, _, utt in trials})
    embeddings = extract_embeddings(model, test_paths, args.dataset_roots, device,
                                     batch_size=args.batch_size, audio_len=args.audio_len)

    backend = BACKENDS[args.backend].load(args.backend_path)

    labels, scores = [], []
    missing_ids = set()
    for label, enrollment_id, test_utt in trials:
        if enrollment_id not in backend.keys:
            missing_ids.add(enrollment_id)
            continue
        score = backend.verification_score(embeddings[test_utt])[enrollment_id]
        labels.append(label)
        scores.append(score)

    if missing_ids:
        print(f"WARNING: {len(missing_ids)} enrollment id(s) in the trial list were not "
              f"found in the fitted backend (check --enrollment_manifest used by fit_backend.py).")

    labels = np.array(labels)
    scores = np.array(scores)

    eer, eer_threshold = compute_eer(labels, scores)
    min_dcf, dcf_threshold = compute_min_dcf(labels, scores, p_target=0.01)

    print(f"Task 2 -- {args.backend} backend, n_trials={len(labels)}")
    print(f"  EER:    {100 * eer:.2f}%  (threshold={eer_threshold:.4f})")
    print(f"  minDCF: {min_dcf:.4f}  (threshold={dcf_threshold:.4f}, p_target=0.01)")

    if args.results_file:
        with open(args.results_file, "w") as f:
            json.dump({
                "eer": eer, "eer_threshold": eer_threshold,
                "min_dcf": min_dcf, "min_dcf_threshold": dcf_threshold,
                "num_trials": int(len(labels)),
            }, f, indent=2)


if __name__ == "__main__":
    main()
