"""Two bidirectional LSTM layers with 64 units per direction."""

from torch import nn

from .head import MeanPoolingHead


class BiLSTM(MeanPoolingHead):
    def __init__(self, in_channels, num_classes):
        super().__init__(num_classes)
        self.input_proj = nn.Linear(in_channels, 64)
        self.encoder = nn.LSTM(
            input_size=64, hidden_size=64, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.15,
        )
        self.norm = nn.LayerNorm(128)

    def forward(self, x):
        z = self.input_proj(x.transpose(1, 2))
        z, _ = self.encoder(z)
        h = self.norm(z).transpose(1, 2)
        return self.classify(h)
