"""Binary AutoEncoder (BAE): turns a continuous language embedding into the
binary "attribute activation vector" required by the BA-LR backend.

Following I. Ben-Amor, J.-F. Bonastre, S. Mdhaffar, "Extraction of
interpretable and shared speaker-specific speech attributes through binary
auto-encoder", Interspeech 2024, and Section III-B of the TidyLang paper:
the encoder maps an embedding ``e`` to a latent code through two fully
connected layers with a Tanh activation and a binarization function; the
decoder reconstructs ``e`` from the binary code through two fully connected
layers; the whole module is trained with an MSE reconstruction loss.

Binarization uses a straight-through estimator (hard ``sign`` in the forward
pass, identity gradient in the backward pass) so the encoder remains
trainable end to end despite the non-differentiable threshold.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.sign(x).clamp(min=0)  # tanh in (-1, 1) -> binary in {0, 1}

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # straight-through: identity gradient


def binarize(x: torch.Tensor) -> torch.Tensor:
    return _SignSTE.apply(x)


class BinaryAutoEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512, code_dim: int = 320):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, code_dim),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, e: torch.Tensor, hard: bool = True) -> torch.Tensor:
        """Returns the binary attribute-activation vector (or, with
        ``hard=False``, the continuous pre-binarization code -- useful to
        inspect what the binarization discards).
        """
        z = self.encoder(e)
        return binarize(z) if hard else z

    def forward(self, e: torch.Tensor):
        z = binarize(self.encoder(e))
        reconstruction = self.decoder(z)
        return reconstruction, z

    def reconstruction_loss(self, e: torch.Tensor) -> torch.Tensor:
        reconstruction, _ = self.forward(e)
        return nn.functional.mse_loss(reconstruction, e)
