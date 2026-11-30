#!/usr/bin/env python3
"""Train the MHFA classification head (+ AAM loss) on top of a frozen SSL
encoder (Section IV-B of the paper).

Two-stage recipe:
  - stage 1: fixed-length (e.g. 3 s) segments, higher learning rate.
  - stage 2: variable-length (e.g. 1-10 s) segments, fine-tuned from the
    stage-1 checkpoint with a reduced learning rate, so the model adapts to
    the variable utterance durations seen at evaluation time.

Only the MHFA head and the AAM classifier are trained; the SSL encoder stays
frozen throughout (see tidylang/encoder.py).
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from tidylang.data import ManifestDataset, RandomSegmentCollate, build_language_mapping, read_unified_manifest
from tidylang.metrics import micro_macro_accuracy
from tidylang.model import LanguageRecognitionModel


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--unified_manifest", required=True)
    p.add_argument("--dataset_roots", nargs="+", required=True)
    p.add_argument("--out_dir", required=True)

    p.add_argument("--ssl_model", default="microsoft/wavlm-large",
                    help="Any HF speech encoder (e.g. facebook/wav2vec2-large, "
                         "facebook/mms-1b, microsoft/wavlm-large, facebook/wav2vec2-xls-r-300m).")
    p.add_argument("--mhfa_latent_dim", type=int, default=128)
    p.add_argument("--mhfa_num_heads", type=int, default=8)
    p.add_argument("--embedding_dim", type=int, default=1280)
    p.add_argument("--arcface_margin", type=float, default=0.3)
    p.add_argument("--arcface_scale", type=float, default=30.0)

    p.add_argument("--stage", choices=["1", "2"], default="1",
                    help="Stage 1: fixed-length warmup. Stage 2: variable-length "
                         "fine-tuning, requires --init_checkpoint from stage 1.")
    p.add_argument("--init_checkpoint", default=None)
    p.add_argument("--segment_seconds", type=float, default=3.0,
                    help="Fixed segment length in seconds (stage 1).")
    p.add_argument("--segment_seconds_min", type=float, default=1.0,
                    help="Minimum segment length in seconds (stage 2).")
    p.add_argument("--segment_seconds_max", type=float, default=10.0,
                    help="Maximum segment length in seconds (stage 2).")

    p.add_argument("--batch_size", type=int, default=70)
    p.add_argument("--num_epochs", type=int, default=15)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--adam_beta1", type=float, default=0.90)
    p.add_argument("--adam_beta2", type=float, default=0.98)
    p.add_argument("--adam_eps", type=float, default=1e-8)
    p.add_argument("--weight_decay", type=float, default=2e-6)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def evaluate(model, loader, device, num_languages):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for waveforms, _, labels in loader:
            waveforms, labels = waveforms.to(device), labels.to(device)
            _, logits = model(waveforms)
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return micro_macro_accuracy(all_labels, all_preds, num_languages)


def main():
    args = parse_args()
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    train_samples = read_unified_manifest(args.unified_manifest, split_flag=1)
    language_to_idx = build_language_mapping(train_samples)
    num_languages = len(language_to_idx)
    print(f"Training languages: {num_languages}")

    segment_seconds = (args.segment_seconds_min, args.segment_seconds_max) if args.stage == "2" else args.segment_seconds

    train_ds = ManifestDataset(args.unified_manifest, args.dataset_roots, language_to_idx, split_flag=1)
    val_ds = ManifestDataset(args.unified_manifest, args.dataset_roots, language_to_idx, split_flag=2)
    val_cl_ds = ManifestDataset(args.unified_manifest, args.dataset_roots, language_to_idx, split_flag=3)

    train_collate = RandomSegmentCollate(16000, segment_seconds, train=True)
    eval_collate = RandomSegmentCollate(16000, args.segment_seconds, train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, collate_fn=train_collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, collate_fn=eval_collate)
    val_cl_loader = DataLoader(val_cl_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, collate_fn=eval_collate)

    model = LanguageRecognitionModel(
        ssl_model=args.ssl_model,
        num_languages=num_languages,
        mhfa_latent_dim=args.mhfa_latent_dim,
        mhfa_num_heads=args.mhfa_num_heads,
        embedding_dim=args.embedding_dim,
        arcface_margin=args.arcface_margin,
        arcface_scale=args.arcface_scale,
    ).to(device)

    with open(os.path.join(args.out_dir, "language_mapping.json"), "w") as f:
        json.dump({idx: lang for lang, idx in language_to_idx.items()}, f, indent=2)
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2, default=str)

    if args.init_checkpoint:
        ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        print(f"Initialized from {args.init_checkpoint}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        trainable_params, lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )

    start_epoch = 0
    best_macro_acc = 0.0
    resume_path = os.path.join(args.out_dir, "last_checkpoint.pt")
    if args.resume and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"]
        best_macro_acc = ckpt.get("best_macro_acc", 0.0)
        print(f"Resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.num_epochs}")
        for waveforms, _, labels in pbar:
            waveforms, labels = waveforms.to(device), labels.to(device)

            optimizer.zero_grad()
            _, logits, loss = model(waveforms, labels=labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            total += labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100 * correct / total:.1f}%")

        val_micro, val_macro = evaluate(model, val_loader, device, num_languages)
        val_cl_micro, val_cl_macro = evaluate(model, val_cl_loader, device, num_languages)
        print(f"  Train loss={running_loss / len(train_loader):.4f} acc={100 * correct / total:.1f}%")
        print(f"  Val (flag=2): micro={val_micro:.2f}% macro={val_macro:.2f}%")
        print(f"  Val (flag=3, cross-lingual): micro={val_cl_micro:.2f}% macro={val_cl_macro:.2f}%")

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc_micro": val_micro,
            "val_acc_macro": val_macro,
            "best_macro_acc": max(best_macro_acc, val_macro),
        }
        torch.save(checkpoint, resume_path)

        if val_macro > best_macro_acc:
            best_macro_acc = val_macro
            torch.save(checkpoint, os.path.join(args.out_dir, "best_checkpoint.pt"))
            print(f"  New best checkpoint (macro acc = {val_macro:.2f}%)")

    print(f"\nTraining complete. Best val macro accuracy: {best_macro_acc:.2f}%")


if __name__ == "__main__":
    main()
