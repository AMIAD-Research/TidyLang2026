#!/usr/bin/env python3
"""Pretrain the Binary AutoEncoder (BAE) used by the BA-LR backend
(Section III-B of the paper) on embeddings from a trained MHFA model.

Unsupervised: only needs a manifest/file list and the already-trained
LanguageRecognitionModel checkpoint, no labels are used beyond grouping by
utterance for embedding extraction.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from extract_embeddings import load_model
from tidylang.bae import BinaryAutoEncoder
from tidylang.data import read_unified_manifest
from tidylang.embeddings import extract_embeddings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint_dir", required=True, help="Trained LanguageRecognitionModel checkpoint directory.")
    p.add_argument("--manifest_file", required=True)
    p.add_argument("--dataset_roots", nargs="+", required=True)
    p.add_argument("--split_flag", type=int, default=1, help="Manifest split to train the BAE on (default: training data).")
    p.add_argument("--output", required=True, help="Output BAE checkpoint (.pt).")

    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--code_dim", type=int, default=320, help="BA-LR attribute dimensionality (paper: 320).")
    p.add_argument("--num_epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--learning_rate", type=float, default=1e-3)

    p.add_argument("--audio_len", type=int, default=64600)
    p.add_argument("--extraction_batch_size", type=int, default=32)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(args.checkpoint_dir, device)

    samples = read_unified_manifest(args.manifest_file, split_flag=args.split_flag)
    paths = [path for path, _ in samples]
    embeddings = extract_embeddings(model, paths, args.dataset_roots, device,
                                     batch_size=args.extraction_batch_size, audio_len=args.audio_len)
    matrix = np.stack(list(embeddings.values())).astype(np.float32)
    input_dim = matrix.shape[1]

    loader = DataLoader(TensorDataset(torch.from_numpy(matrix)), batch_size=args.batch_size, shuffle=True)

    bae = BinaryAutoEncoder(input_dim=input_dim, hidden_dim=args.hidden_dim, code_dim=args.code_dim).to(device)
    optimizer = torch.optim.Adam(bae.parameters(), lr=args.learning_rate)

    for epoch in range(args.num_epochs):
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"BAE epoch {epoch + 1}/{args.num_epochs}")
        for (batch,) in pbar:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = bae.reconstruction_loss(batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(mse=f"{loss.item():.4f}")
        print(f"  Epoch {epoch + 1}: mean MSE = {total_loss / len(loader):.4f}")

    torch.save({
        "model_state_dict": bae.state_dict(),
        "input_dim": input_dim,
        "hidden_dim": args.hidden_dim,
        "code_dim": args.code_dim,
    }, args.output)
    print(f"Saved BAE checkpoint to {args.output}")


if __name__ == "__main__":
    main()
