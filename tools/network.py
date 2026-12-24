"""Train the timeline network on every video. Run after train.py."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from slacking.context import add_context
from slacking.features import FPS
from slacking.metric import DATA
from slacking.network import Net, network_inputs
from tools.extract import CACHE

MODELS = Path("models")
EMBEDDINGS = Path("train/embeddings.npz")
EPOCHS, SEEDS, CROP, BATCH = 8, 2, 256, 16
# picked on cross-validation of the 25% blend.
SETTINGS = {"smooth": 2, "threshold": 0.225, "min_len": 2}

def load_videos():
    """Motion table, embeddings and labels for every video."""
    emb = np.load(EMBEDDINGS)
    tables, clips, labels = [], [], []
    for v in json.loads(DATA.read_text()):
        path = CACHE / f"{v['id']}.npy"
        if not path.exists() or not len(one := np.load(path)):
            continue
        n = len(one)  # one cached row a second
        e = emb[v["id"]]
        if len(e):
            e = e[np.minimum(np.arange(n), len(e) - 1)]
        else:
            e = np.zeros((n, 512), np.float16)
        middles = np.arange(n) + 0.5
        y = np.zeros(n, np.float32)
        for start, end in v["segments"]:
            y[(middles >= start) & (middles < end)] = 1
        tables.append(add_context(np.repeat(one, FPS, axis=0)))
        clips.append(e)
        labels.append(y)
    return tables, clips, labels

def fit(inputs, labels, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_motion = inputs[0][1].shape[1]
    net = Net(n_motion)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
    # long videos are cut into pieces of CROP seconds
    pieces = [(i, a) for i in range(len(labels)) for a in range(0, len(labels[i]), CROP)]
    lengths = np.array([min(CROP, len(labels[i]) - a) for i, a in pieces])
    steps = EPOCHS * ((len(pieces) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for epoch in range(EPOCHS):
        order = rng.permutation(len(pieces))
        # batch similar lengths together so little time goes on padding
        order = order[np.argsort(lengths[order] // 16, kind="stable")]
        batches = [order[s : s + BATCH] for s in range(0, len(order), BATCH)]
        total = 0.0
        for b in rng.permutation(len(batches)):
            chosen = batches[b]
            size = lengths[chosen].max()
            e = torch.zeros(len(chosen), size, 512)
            m = torch.zeros(len(chosen), size, n_motion)
            y, mask = torch.zeros(len(chosen), size), torch.zeros(len(chosen), size)
            for row, j in enumerate(chosen):
                (i, a), n = pieces[j], lengths[j]
                ee, mm = inputs[i]
                e[row, :n], m[row, :n] = ee[a : a + n], mm[a : a + n]
                y[row, :n] = torch.from_numpy(labels[i][a : a + n])
                mask[row, :n] = 1
            # padded seconds have mask 0, so they don't count
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(e, m), y, weight=mask, reduction="sum"
            )
            loss = loss / mask.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        print(f"seed {seed} epoch {epoch} loss {total / len(batches):.4f}", flush=True)
    return net


def main():
    tables, clips, labels = load_videos()
    print(f"{len(labels)} videos")

    # center and scale put every motion column on a similar range
    stack = np.vstack([t[::FPS] for t in tables])
    center, scale = stack.mean(axis=0), stack.std(axis=0) + 1e-6
    mean = np.vstack(clips).astype(np.float32).mean(axis=0)
    inputs = [network_inputs(t, e, center, scale, mean) for t, e in zip(tables, clips)]

    nets = [fit(inputs, labels, seed) for seed in range(SEEDS)]
    torch.save(
        {
            "nets": [net.state_dict() for net in nets],
            "center": torch.from_numpy(center),
            "scale": torch.from_numpy(scale),
            "mean": torch.from_numpy(mean),
        },
        MODELS / "net.pt",
    )
    (MODELS / "settings.json").write_text(json.dumps(SETTINGS))
    print("saved models/net.pt and models/settings.json")


if __name__ == "__main__":
    main() 