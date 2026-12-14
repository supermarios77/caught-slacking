"""Time-based network on motion + full CLIP. Run: python -m experiments.temporal"""

import torch
from torch import nn

N_INPUTS = 8 + 512  # motion features + CLIP


class Temporal(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        layers = [nn.Conv1d(N_INPUTS, hidden, 1), nn.ReLU()]
        for gap in (1, 2, 4, 8, 16, 32):
            layers += [nn.Conv1d(hidden, hidden, 3, padding=gap, dilation=gap), nn.ReLU()]
        layers.append(nn.Conv1d(hidden, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # x: (videos, inputs, time)
        return self.net(x).squeeze(1)  # one score per moment


if __name__ == "__main__":
    out = Temporal()(torch.randn(2, N_INPUTS, 300))
    assert out.shape == (2, 300)
    print("ok")