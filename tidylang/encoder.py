"""Frozen self-supervised speech encoder.

The encoder is kept frozen: it only produces the per-layer hidden
states that feed the trainable MHFA head. Any HuggingFace model exposing
``output_hidden_states`` works (wav2vec2, WavLM, XLS-R, MMS, ...).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModel


class FrozenSSLEncoder(nn.Module):
    def __init__(self, model_name: str, sampling_rate: int = 16000,
                 local_files_only: bool = False):
        super().__init__()
        self.sampling_rate = sampling_rate

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            model_name, local_files_only=local_files_only,
        )
        self.model = AutoModel.from_pretrained(
            model_name, local_files_only=local_files_only,
        )
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self.hidden_size = self.model.config.hidden_size
        # +1 for the (CNN feature) embedding layer output_hidden_states always
        # includes alongside each Transformer layer.
        self.num_hidden_states = self.model.config.num_hidden_layers + 1

    def train(self, mode: bool = True):
        """Keep the wrapped HF model in eval mode no matter what.
        """
        super().train(False)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveforms: ``(B, T)`` raw audio at ``self.sampling_rate``.

        Returns:
            ``(B, T', D, L)`` stacked hidden states for every layer (``L``),
            ready to be consumed by :class:`tidylang.mhfa.MHFA`.
        """
        device = waveforms.device
        inputs = self.feature_extractor(
            [w.cpu().numpy() for w in waveforms],
            sampling_rate=self.sampling_rate,
            return_tensors="pt",
            padding=True,
        )
        input_values = inputs["input_values"].to(device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        outputs = self.model(
            input_values,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        # tuple of L tensors (B, T', D) -> (B, T', D, L)
        return torch.stack(outputs.hidden_states, dim=-1)
