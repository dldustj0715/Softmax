"""Two Transformer layers with learned positions for 128-sample windows."""

import torch
from torch import nn

from .head import MeanPoolingHead


class Transformer(MeanPoolingHead):
    def __init__(self, in_channels, num_classes):
        super().__init__(num_classes)
        self.input_proj = nn.Linear(in_channels, 128)
        self.positional_embedding = nn.Parameter(torch.empty(1, 128, 128))
        nn.init.normal_(self.positional_embedding, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.10,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(128)

    def forward(self, x):
        z = self.input_proj(x.transpose(1, 2)) + self.positional_embedding
        h = self.norm(self.encoder(z)).transpose(1, 2)
        return self.classify(h)
