"""Frozen P10-T03 3-convolution TinyCNN1D, 5 classes, 30 s @100 Hz."""
import torch
import torch.nn as nn


class TinyCNN1D(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=50, stride=5, padding=0),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(kernel_size=4),
            nn.Conv1d(32, 64, kernel_size=20, stride=2, padding=0),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(kernel_size=4),
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != 1 or x.shape[2] != 3000:
            raise ValueError('TinyCNN1D expects [batch,1,3000]')
        return self.classifier(self.features(x).squeeze(-1))
