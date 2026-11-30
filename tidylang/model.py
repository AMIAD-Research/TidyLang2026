"""End-to-end language recognition model: frozen SSL encoder + MHFA head +
AAM classifier (Modules 1-2-3/cosine of the paper).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import FrozenSSLEncoder
from .losses import AAMClassifier
from .mhfa import MHFA


class LanguageRecognitionModel(nn.Module):
    def __init__(self, ssl_model: str, num_languages: int,
                 mhfa_latent_dim: int = 128, mhfa_num_heads: int = 8,
                 embedding_dim: int = 1280,
                 arcface_margin: float = 0.3, arcface_scale: float = 30.0,
                 local_files_only: bool = False):
        super().__init__()

        self.encoder = FrozenSSLEncoder(ssl_model, local_files_only=local_files_only)
        self.mhfa = MHFA(
            num_layers=self.encoder.num_hidden_states,
            input_dim=self.encoder.hidden_size,
            latent_dim=mhfa_latent_dim,
            output_dim=embedding_dim,
            num_heads=mhfa_num_heads,
        )
        self.classifier = AAMClassifier(
            embedding_dim=embedding_dim,
            num_classes=num_languages,
            margin=arcface_margin,
            scale=arcface_scale,
        )

    def embed(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Utterance-level embedding, L2-unnormalized (raw MHFA output)."""
        hidden_states = self.encoder(waveforms)
        return self.mhfa(hidden_states)

    def forward(self, waveforms: torch.Tensor, labels: torch.Tensor | None = None):
        embeddings = self.embed(waveforms)
        if labels is not None:
            loss, logits = self.classifier(embeddings, labels)
            return embeddings, logits, loss
        logits = self.classifier.cosine_logits(embeddings)
        return embeddings, logits
