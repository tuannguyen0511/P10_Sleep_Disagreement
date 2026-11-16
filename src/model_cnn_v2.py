"""T08 TinyCNN1D from frozen T03: only Conv1d input channels differ."""
import torch
from torch import nn

class TinyCNN1DV2(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 5):
        super().__init__()
        if in_channels not in (1,3) or num_classes != 5:
            raise ValueError('T08_REQUIRES_INPUT_1_OR_3_AND_FIVE_CLASSES')
        self.in_channels = int(in_channels)
        self.features = nn.Sequential(
            nn.Conv1d(in_channels,32,kernel_size=50,stride=5,padding=0),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(kernel_size=4),
            nn.Conv1d(32,64,kernel_size=20,stride=2,padding=0),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(kernel_size=4),
            nn.Conv1d(64,128,kernel_size=5,stride=1,padding=0),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(128,num_classes)

    def forward(self, x:torch.Tensor) ->torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.in_channels or x.shape[2] != 3000:
            raise ValueError(f'T08_INPUT_SHAPE_MUST_BE_N_{self.in_channels}_3000')
        return self.classifier(self.features(x).squeeze(-1))
