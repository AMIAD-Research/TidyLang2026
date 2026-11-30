"""Multi-Head Factorized Attention (MHFA) pooling head.

Reference: J. Peng, O. Plchot, T. Stafylakis, L. Mosner, L. Burget,
J. Cernocky, "An attention-based backend allowing efficient fine-tuning of
transformer models for speaker verification", SLT 2022.
https://github.com/JunyiPeng00/SLT22_MultiHead-Factorized-Attentive-Pooling

This is a clean, backbone-agnostic re-implementation: it consumes a stack of
per-layer hidden states ``(B, T, D, L)`` -- one slice per Transformer layer of
the frozen SSL encoder -- instead of a model-specific output object, so it can
sit on top of any HuggingFace encoder that exposes ``output_hidden_states``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MHFA(nn.Module):
    """Layer-wise attentive pooling with factorized key/value projections.

    1. Two learned softmax-weighted combinations of the per-layer hidden
       states are computed (one feeding the attention keys, one the values).
    2. Each of ``num_heads`` heads learns its own attention distribution over
       time from the key stream, and pools the value stream accordingly.
    3. The per-head pooled vectors are concatenated and linearly projected to
       the output embedding dimension.

    Args:
        num_layers: number of Transformer hidden-state layers to combine
            (including the embedding layer, i.e. ``len(hidden_states)``).
        input_dim: dimensionality of each layer's hidden states.
        latent_dim: dimensionality the keys/values are compressed to.
        output_dim: dimensionality of the final utterance embedding.
        num_heads: number of attention heads.
    """

    def __init__(self, num_layers: int, input_dim: int = 1024,
                 latent_dim: int = 128, output_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads

        # Softmax-normalized learned weights over layers, one set for keys
        # and one for values (Eq. "layer-wise aggregation" in the paper).
        self.layer_weights_k = nn.Parameter(torch.ones(num_layers))
        self.layer_weights_v = nn.Parameter(torch.ones(num_layers))

        self.compress_k = nn.Linear(input_dim, latent_dim)
        self.compress_v = nn.Linear(input_dim, latent_dim)
        self.attention = nn.Linear(latent_dim, num_heads)
        self.output_proj = nn.Linear(num_heads * latent_dim, output_dim)

    def forward(self, hidden_states: torch.Tensor, padding_mask: torch.Tensor | None = None):
        """
        Args:
            hidden_states: ``(B, T, D, L)`` stacked per-layer hidden states.
            padding_mask: optional ``(B, T)`` boolean mask, True = valid frame.

        Returns:
            embedding: ``(B, output_dim)`` utterance-level embedding.
        """
        # (B, T, D, L) -> (B, D, T, L)
        x = hidden_states.permute(0, 2, 1, 3)

        k = torch.sum(x * F.softmax(self.layer_weights_k, dim=-1), dim=-1).transpose(1, 2)
        v = torch.sum(x * F.softmax(self.layer_weights_v, dim=-1), dim=-1).transpose(1, 2)

        k = self.compress_k(k)  # (B, T, latent_dim)
        v = self.compress_v(v)  # (B, T, latent_dim)

        att = self.attention(k)  # (B, T, num_heads)
        if padding_mask is not None:
            mask = padding_mask.unsqueeze(-1).expand(-1, -1, self.num_heads)
            att = att.masked_fill(~mask, float("-inf"))
        att = F.softmax(att, dim=1)

        pooled = torch.sum(v.unsqueeze(-2) * att.unsqueeze(-1), dim=1)  # (B, num_heads, latent_dim)
        pooled = pooled.reshape(pooled.size(0), -1)  # (B, num_heads * latent_dim)

        return self.output_proj(pooled)
