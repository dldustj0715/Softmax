"""Temporal Mean Pooling and a Bias-Free Linear Classifier."""

from torch import nn


class MeanPoolingHead(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.classifier = nn.Linear(128, num_classes, bias=False)

    def classify(self, h):
        # h is [batch, 128, length]. Only the temporal axis is pooled.
        logits = self.classifier(h.mean(dim=-1))
        return logits, h
