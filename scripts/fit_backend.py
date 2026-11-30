#!/usr/bin/env python3
"""Fit or enroll a scoring backend (cosine / PLDA / BA-LR) on top of frozen
MHFA embeddings (Module 3 of the paper, Section III-C/D, Fig. 2).

Two distinct steps, matching the paper's protocol:

  1. **Background fit** (``--manifest_file``, flag=1 training data): one
     class per training language. For PLDA/BA-LR this estimates the shared
     background parameters (PLDA's ``m, V, Psi`` / BA-LR's Beta prior) *and*
     enrolls the training languages -- the result is immediately usable for
     Task 1 identification.

  2. **Few-shot enrollment** (``--enrollment_manifest``, Task 2): projects a
     handful of utterances per *new, unseen* target language through an
     already-fit backend (``--init_backend``) without re-estimating the
     background. Required for PLDA/BA-LR; optional for cosine (which has no
     shared background to begin with).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from extract_embeddings import load_model
from tidylang.backends import BALRBackend, CosineBackend, PLDABackend
from tidylang.data import read_enrollment_manifest, read_unified_manifest
from tidylang.embeddings import extract_embeddings

BACKENDS = {"cosine": CosineBackend, "plda": PLDABackend, "balr": BALRBackend}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--dataset_roots", nargs="+", required=True)
    p.add_argument("--backend", choices=list(BACKENDS), required=True)
    p.add_argument("--output", required=True, help="Path to save the (re-)fitted backend state.")

    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest_file", help="Unified training manifest -- background fit, one class per language (flag=1).")
    source.add_argument("--enrollment_manifest", help="Few-shot enrollment manifest -- one class per enrollment id.")

    p.add_argument("--init_backend", default=None,
                    help="Existing backend to enroll new classes into (required for "
                         "--enrollment_manifest with --backend plda/balr).")

    p.add_argument("--audio_len", type=int, default=64600)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--gpu", type=int, default=0)

    p.add_argument("--plda_pca_dim", type=int, default=128, help="Only used when fitting a new PLDA background.")
    p.add_argument("--bae_checkpoint", default=None,
                    help="Pretrained BinaryAutoEncoder checkpoint, required when fitting a new BA-LR background.")
    args = p.parse_args()

    if args.enrollment_manifest and args.backend != "cosine" and not args.init_backend:
        raise SystemExit(f"--init_backend is required to enroll few-shot classes into a '{args.backend}' backend "
                          f"(fit its background first with --manifest_file).")

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(args.checkpoint_dir, device)

    if args.manifest_file:
        samples = read_unified_manifest(args.manifest_file, split_flag=1)
        groups: dict[str, list[str]] = {}
        for path, language in samples:
            groups.setdefault(language, []).append(path)
    else:
        groups = {key: list(paths) for key, paths in read_enrollment_manifest(args.enrollment_manifest).items()}

    all_paths = sorted({path for paths in groups.values() for path in paths})
    embeddings = extract_embeddings(model, all_paths, args.dataset_roots, device,
                                     batch_size=args.batch_size, audio_len=args.audio_len)
    group_embeddings = {key: np.stack([embeddings[path] for path in paths]) for key, paths in groups.items()}

    if args.init_backend:
        backend = BACKENDS[args.backend].load(args.init_backend, **(
            {"device": device} if args.backend == "balr" else {}))
        backend.enroll(group_embeddings)
    elif args.backend == "cosine":
        backend = CosineBackend().fit(group_embeddings)
    elif args.backend == "plda":
        backend = PLDABackend(pca_dim=args.plda_pca_dim).fit(group_embeddings)
    else:
        if not args.bae_checkpoint:
            raise SystemExit("--bae_checkpoint is required to fit a new BA-LR background "
                              "(pretrain one with scripts/train_bae.py).")
        backend = BALRBackend.from_pretrained_bae(args.bae_checkpoint, device=device).fit(group_embeddings)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    backend.save(args.output)
    print(f"{args.backend} backend now has {len(backend.keys)} enrolled classes -> {args.output}")


if __name__ == "__main__":
    main()
