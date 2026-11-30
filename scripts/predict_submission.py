#!/usr/bin/env python3
"""Produce a Codabench-ready submission for the TidyLang 2026 challenge.

Given the official (unlabeled) evaluation files -- ``tl26_lid.txt``,
``tl26_enroll.tsv`` and ``tl26_pairs.txt`` -- this writes ``tl26_lid.txt``
(predicted language per line) and ``tl26_pairs.txt`` (predicted score per
line), in the same order as the inputs, and optionally zips them together.

Task 1 (identification) uses the trained classifier's cosine backend by
default, or a backend pre-fit with ``fit_backend.py`` (e.g. PLDA on the
training manifest). Task 2 (verification) enrolls the unseen evaluation
languages from ``tl26_enroll.tsv`` into a backend: for cosine, a fresh one
(no shared background needed); for PLDA/BA-LR, an existing background
backend pre-fit on the training manifest (``--task2_background_backend``,
see ``fit_backend.py --manifest_file``).
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from extract_embeddings import load_model
from tidylang.backends import BALRBackend, CosineBackend, PLDABackend
from tidylang.data import read_enrollment_manifest, read_file_list, read_pair_list
from tidylang.embeddings import extract_embeddings
from tidylang.submission import package_submission, write_lid_predictions, write_pair_scores

BACKENDS = {"cosine": CosineBackend, "plda": PLDABackend, "balr": BALRBackend}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--dataset_roots", nargs="+", required=True)

    p.add_argument("--lid_file_list", required=True, help="Official tl26_lid.txt.")
    p.add_argument("--enroll_manifest", required=True, help="Official tl26_enroll.tsv.")
    p.add_argument("--pairs_file", required=True, help="Official tl26_pairs.txt.")

    p.add_argument("--task1_backend", choices=list(BACKENDS), default="cosine")
    p.add_argument("--task1_backend_path", default=None,
                    help="Required unless --task1_backend cosine (see fit_backend.py).")
    p.add_argument("--task2_backend", choices=list(BACKENDS), default="plda")
    p.add_argument("--task2_background_backend", default=None,
                    help="Background backend pre-fit on the training manifest (fit_backend.py "
                         "--manifest_file). Required for --task2_backend plda/balr.")

    p.add_argument("--out_lid", default="tl26_lid.txt")
    p.add_argument("--out_pairs", default="tl26_pairs.txt")
    p.add_argument("--zip_path", default=None, help="If set, package both files into this zip.")

    p.add_argument("--audio_len", type=int, default=64600)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    model, idx_to_language = load_model(args.checkpoint_dir, device)

    # ---- Task 1: language identification ----
    lid_paths = read_file_list(args.lid_file_list)
    lid_embeddings = extract_embeddings(model, lid_paths, args.dataset_roots, device,
                                         batch_size=args.batch_size, audio_len=args.audio_len)
    test_matrix = np.stack([lid_embeddings[p] for p in lid_paths])

    if args.task1_backend == "cosine" and args.task1_backend_path is None:
        keys_order = [idx_to_language[i] for i in range(len(idx_to_language))]
        scores = model.classifier.cosine_logits(torch.from_numpy(test_matrix).to(device)).detach().cpu().numpy()
    else:
        if args.task1_backend_path is None:
            raise SystemExit(f"--task1_backend_path is required for --task1_backend {args.task1_backend}")
        backend1 = BACKENDS[args.task1_backend].load(args.task1_backend_path)
        keys_order = backend1.keys
        scores = backend1.score_matrix(test_matrix)

    lid_predictions = [keys_order[i] for i in scores.argmax(axis=1)]
    write_lid_predictions(lid_predictions, args.out_lid)
    print(f"Task 1: wrote {len(lid_predictions)} predictions to {args.out_lid}")

    # ---- Task 2: few-shot verification ----
    enroll_manifest = read_enrollment_manifest(args.enroll_manifest)
    enroll_paths = sorted({path for paths in enroll_manifest.values() for path in paths})
    pairs = read_pair_list(args.pairs_file)
    test_utt_paths = sorted({utt for _, utt in pairs})

    enroll_embeddings = extract_embeddings(model, enroll_paths, args.dataset_roots, device,
                                            batch_size=args.batch_size, audio_len=args.audio_len)
    test_embeddings = extract_embeddings(model, test_utt_paths, args.dataset_roots, device,
                                          batch_size=args.batch_size, audio_len=args.audio_len)

    group_embeddings = {key: np.stack([enroll_embeddings[path] for path in paths])
                         for key, paths in enroll_manifest.items()}

    if args.task2_backend == "cosine":
        backend2 = CosineBackend()
    else:
        if not args.task2_background_backend:
            raise SystemExit(f"--task2_background_backend is required for --task2_backend {args.task2_backend} "
                              f"(fit it first with fit_backend.py --manifest_file).")
        load_kwargs = {"device": device} if args.task2_backend == "balr" else {}
        backend2 = BACKENDS[args.task2_backend].load(args.task2_background_backend, **load_kwargs)
    backend2.enroll(group_embeddings)

    pair_scores = [backend2.verification_score(test_embeddings[test_utt])[enrollment_id]
                   for enrollment_id, test_utt in pairs]
    write_pair_scores(pair_scores, args.out_pairs)
    print(f"Task 2: wrote {len(pair_scores)} scores to {args.out_pairs}")

    if args.zip_path:
        package_submission(args.out_lid, args.out_pairs, args.zip_path)
        print(f"Packaged submission -> {args.zip_path}")


if __name__ == "__main__":
    main()
