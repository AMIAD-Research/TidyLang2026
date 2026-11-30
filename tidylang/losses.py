"""Additive Angular Margin (AAM / ArcFace) loss for the language classifier.

Reference: J. Deng, J. Guo, N. Xue, S. Zafeiriou, "ArcFace: Additive Angular
Margin Loss for Deep Face Recognition", CVPR 2019.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AAMClassifier(nn.Module):
    """Cosine-similarity classifier with an additive angular margin penalty
    on the ground-truth class during training.

    The underlying weight matrix (one row per language) doubles as the
    "cosine backend" described in the paper: at inference the un-margined,
    scaled cosine similarities are returned as per-language log-likelihoods
    (Eq. 2), and the row vectors are the per-language centroids used for
    Task 1 identification.
    """

    def __init__(self, embedding_dim: int, num_classes: int,
                 margin: float = 0.3, scale: float = 30.0, easy_margin: bool = False):
        super().__init__()
        self.margin = margin
        self.scale = scale
        self.easy_margin = easy_margin

        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self._update_margin_terms()

    def _update_margin_terms(self):
        self.cos_m = math.cos(self.margin)
        self.sin_m = math.sin(self.margin)
        self.th = math.cos(math.pi - self.margin)
        self.mm = math.sin(math.pi - self.margin) * self.margin

    def set_margin(self, margin: float):
        self.margin = margin
        self._update_margin_terms()

    def cosine_logits(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Plain (unmargined) scaled cosine similarity to every class
        centroid -- used at inference and for the Task 1 "cosine backend".
        """
        e = F.normalize(embeddings, p=2, dim=1, eps=1e-8)
        w = F.normalize(self.weight, p=2, dim=1, eps=1e-8)
        return self.scale * F.linear(e, w)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor):
        """Training-time forward pass: returns (loss, logits)."""
        e = F.normalize(embeddings, p=2, dim=1, eps=1e-8)
        w = F.normalize(self.weight, p=2, dim=1, eps=1e-8)

        cosine = F.linear(e, w).clamp(-1 + 1e-7, 1 - 1e-7)
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=0.0))
        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = F.one_hot(labels, num_classes=self.weight.size(0)).float()
        logits = self.scale * (one_hot * phi + (1.0 - one_hot) * cosine)

        loss = F.cross_entropy(logits, labels)
        return loss, logits
