"""A small network tht reads a video as one timeline, second by second."""

import numpy as np
import torch
from torch import nn

from slacking.features import FPS

WEIGHT = 0.25 # share of final probability

class Block(nn.Module):
    """Look at seconds 'dilation' before and after, and add what was found."""

    def __init__(self, width, dilation):
        super().__init__()
        self.conv = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        return x + self.drop(torch.relu(self.conv(x)))

class Net(nn.Module):
    def __init__(self, n_motion, width=64):
        super().__init__()
        self.clip = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 48), nn.ReLU())
        self.inp = nn.Conv1d(48 + n_motion, width, 1)
        self.blocks = nn.Sequential(*[Block(width, d) for d in (1, 2, 4, 8, 16, 32)])
        self.out = nn.Conv1d(width, 1, 1)
        nn.init.constant_(self.out.bias, -3.0)  # start by guessing "rarely slacking"

    def forward(self, e, m):
        x = torch.cat([self.clip(e), m], dim=2).transpose(1, 2)
        return self.out(self.blocks(torch.relu(self.inp(x))))[:, 0]

def network_inputs(table, emb, center, scale, mean):
    """One row per second from the FPS-row motion table and the embeddings."""
    motion = np.clip((table[::FPS] - center) / scale, -5, 5).astype(np.float32)
    if len(emb):
        e = emb[np.minimum(np.arange(len(motion)), len(emb) - 1)].astype(np.float32)
    else:
        e = np.zeros((len(motion), 512), np.float32)
    # times 10 so the unit-length embeddings have values near 1
    return torch.from_numpy((e - mean) * 10), torch.from_numpy(motion)


def load_network(path):
    # one thread: more can hang next to LightGBM (two OpenMP libraries)
    torch.set_num_threads(1)
    saved = torch.load(path, weights_only=True)
    stats = [saved[key].numpy() for key in ("center", "scale", "mean")]
    nets = []
    for state in saved["nets"]:
        net = Net(len(stats[0]))
        net.load_state_dict(state)
        nets.append(net.eval())
    return nets, stats


def network_prob(network, table, emb):
    """Probability for each row of the table."""
    nets, stats = network
    e, m = network_inputs(table, emb, *stats)
    with torch.no_grad():
        probs = [torch.sigmoid(net(e[None], m[None]))[0].numpy() for net in nets]
    return np.repeat(np.mean(probs, axis=0), FPS)