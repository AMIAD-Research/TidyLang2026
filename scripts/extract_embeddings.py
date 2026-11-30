#!/usr/bin/env python3
"""Extract and cache utterance embeddings for a manifest or a plain file list.

Used as a shared preprocessing step before fitting a backend or scoring
Task 1 / Task 2, so repeated runs do not re-run the SSL encoder.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from tidylang.data import read_file_list, read_unified_manifest
from tidylang.embeddings import extract_embeddings
from tidylang.model import LanguageRecognitionModel


def load_model(checkpoint_dir: str, device: str) -> LanguageRecognitionModel:
    with open(os.path.join(checkpoint_dir, "language_mapping.json")) as f:
        idx_to_language = {int(k): v for k, v in json.load(f).items()}
    with open(os.path.join(checkpoint_dir, "args.json")) as f:
        train_args = json.load(f)

    model = LanguageRecognitionModel(
        ssl_model=train_args["ssl_model"],
        num_languages=len(idx_to_language),
        mhfa_latent_dim=train_args.get("mhfa_latent_dim", 128),
        mhfa_num_heads=train_args.get("mhfa_num_heads", 8),
        embedding_dim=train_args.get("embedding_dim", 1280),
        arcface_margin=train_args.get("arcface_margin", 0.3),
        arcface_scale=train_args.get("arcface_scale", 30.0),
    ).to(device)

    ckpt_path = os.path.join(checkpoint_dir, "best_checkpoint.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(checkpoint_dir, "last_checkpoint.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, idx_to_language


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--dataset_roots", nargs="+", required=True)
    p.add_argument("--output", required=True, help="Output .npz file (paths + stacked embeddings).")
    p.add_argument("--manifest_file", help="Unified manifest (tab-separated flag/path/lang).")
    p.add_argument("--split_flag", type=int, default=None)
    p.add_argument("--file_list", help="Plain one-path-per-line file list (alternative to --manifest_file).")
    p.add_argument("--audio_len", type=int, default=64600)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    if not args.manifest_file and not args.file_list:
        raise SystemExit("Provide either --manifest_file or --file_list")

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(args.checkpoint_dir, device)

    if args.manifest_file:
        samples = read_unified_manifest(args.manifest_file, split_flag=args.split_flag)
        paths = [path for path, _ in samples]
    else:
        paths = read_file_list(args.file_list)

    embeddings = extract_embeddings(
        model, paths, args.dataset_roots, device,
        batch_size=args.batch_size, audio_len=args.audio_len,
    )

    ordered_paths = list(embeddings.keys())
    matrix = np.stack([embeddings[p] for p in ordered_paths])
    np.savez(args.output, paths=np.array(ordered_paths), embeddings=matrix)
    print(f"Saved {len(ordered_paths)} embeddings to {args.output}")


if __name__ == "__main__":
    main()
