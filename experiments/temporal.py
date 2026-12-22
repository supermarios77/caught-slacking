"""Time-based network on motion + full CLIP. Run: python -m experiments.temporal"""

import torch
from torch import nn

import json
from pathlib import Path

import numpy as np

from tools.extract import CACHE
from slacking.metric import DATA

N_INPUTS = 8 + 512  # motion features + CLIP

def load_videos():
    """Each video with its (time, 520) table of motion + CLIP numbers."""
    clip = {}
    for shard in Path("embeddings").glob("shard*.npz"):
        clip.update(np.load(shard))
    videos = [v for v in json.loads(DATA.read_text()) if v["id"] in clip]

    inputs = []
    for v in videos:
        a, b = np.load(CACHE / f"{v['id']}.npy"), clip[v["id"]]
        n = min(len(a), len(b))
        inputs.append(np.hstack([a[:n], b[:n]]).astype(np.float32))
    return videos, inputs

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
    videos, inputs = load_videos()
    print(len(videos), inputs[0].shape)
    print("ok")