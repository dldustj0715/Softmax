"""CNN. Two convolutional blocks followed by a 128-channel projection."""

from torch import nn

from .head import MeanPoolingHead


def conv_bn_relu(in_channels, out_channels, kernel):
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(inplace=True),
    )


def conv_block(in_channels, out_channels, kernel):
    return nn.Sequential(
        conv_bn_relu(in_channels, out_channels, kernel),
        conv_bn_relu(out_channels, out_channels, 3),
        nn.MaxPool1d(2),
    )


class CNN(MeanPoolingHead):
    def __init__(self, in_channels, num_classes):
        super().__init__(num_classes)
        self.encoder = nn.Sequential(
            conv_block(in_channels, 64, 7),  # kernels (7, 3)
            conv_block(64, 96, 5),           # kernels (5, 3)
            conv_bn_relu(96, 128, 3),
        )

    def forward(self, x):
        return self.classify(self.encoder(x))
