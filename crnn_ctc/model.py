"""Compact CRNN for grayscale Chinese handwritten text lines."""

import torch
from torch import nn


class CRNN(nn.Module):
    def __init__(self, classes: int, hidden: int = 192):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, None)),
        )
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.2)
        self.classifier = nn.Linear(2 * hidden, classes)

    @staticmethod
    def output_lengths(input_widths: torch.Tensor) -> torch.Tensor:
        # Two 2x2 floor-pooling operations, then width-preserving layers.
        return torch.div(input_widths, 4, rounding_mode="floor")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.cnn(images).squeeze(2).transpose(1, 2)
        sequence, _ = self.rnn(features)
        return self.classifier(sequence)


def greedy_decode(logits: torch.Tensor, characters: list[str],
                  lengths: torch.Tensor | None = None) -> list[str]:
    """CTC collapse: merge repeated IDs, then remove blank ID 0."""
    paths = logits.argmax(-1).detach().cpu().tolist()
    if lengths is not None:
        paths = [path[:int(length)] for path, length in zip(paths, lengths)]
    output = []
    for path in paths:
        old = None
        chars = []
        for idx in path:
            if idx != old and idx != 0:
                chars.append(characters[idx - 1])
            old = idx
        output.append("".join(chars))
    return output
