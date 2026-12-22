"""Does CLIP help? Run: python -m experiments.clip_test"""

import json
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np

from slacking.context import add_context
from tools.extract import CACHE
from slacking.folds import N_FOLDS, make_folds
from slacking.metric import DATA, overlap
from slacking.segments import to_segments
from train import OOF, PARAMS, ROUNDS, labels_for

everyone = json.loads(DATA.read_text())
folds = make_folds(everyone)  # same folds as train.py, so oof.npz stays fair
old = np.load(OOF)

clip = {}
for shard in Path("embeddings").glob("shard*.npz"):
    clip.update(np.load(shard))
videos = [v for v in everyone if v["id"] in clip and v["id"] in old.files]
print(f"{len(videos)} videos")

# PCA: squeeze CLIP's 512 numbers into 32
sample = np.vstack([clip[v["id"]][::20] for v in videos]).astype(np.float32)
center = sample.mean(axis=0)
axes = np.linalg.svd(sample - center, full_matrices=False)[2][:32]


def table(v):
    a = np.load(CACHE / f"{v['id']}.npy")
    b = (clip[v["id"]].astype(np.float32) - center) @ axes.T
    n = min(len(a), len(b))
    return add_context(np.hstack([a[:n], b[:n]]))


tables = [table(v) for v in videos]
lengths = [len(t) for t in tables]
X = np.vstack(tables)
del tables, clip
y = np.concatenate([labels_for(v, n) for v, n in zip(videos, lengths)])
row_fold = np.repeat([folds[v["person"]] for v in videos], lengths)

prob = np.zeros(len(X))
for k in range(N_FOLDS):
    train, test = row_fold != k, row_fold == k
    model = lgb.train(PARAMS, lgb.Dataset(X[train], y[train]), ROUNDS)
    prob[test] = model.predict(X[test])
    print(f"fold {k} done", flush=True)
new = np.split(prob, np.cumsum(lengths)[:-1])


def best(probs):
    """Per-video (overlap, actual + predicted seconds) at the best settings."""
    results = []
    for s in product([2, 5, 10], [0.15, 0.2, 0.25, 0.3], [0, 5]):
        segs = [to_segments(p, v["duration"], *s) for p, v in zip(probs, videos)]
        found = np.array([overlap(v["segments"], p) for v, p in zip(videos, segs)])
        total = np.array(
            [sum(e - a for a, e in v["segments"] + p) for v, p in zip(videos, segs)]
        )
        results.append((2 * found.sum() / total.sum(), found, total))
    return max(results, key=lambda r: r[0])


f_old, found_old, total_old = best([old[v["id"]] for v in videos])
f_new, found_new, total_new = best(new)

# bootstrap: redraw the people many times to see how much the gain moves
people, who = np.unique([v["person"] for v in videos], return_inverse=True)
draws = np.random.default_rng(0).integers(0, len(people), (4000, len(people)))


def redraw(x):
    return np.bincount(who, x)[draws].sum(axis=1)


gain = 2 * redraw(found_new) / redraw(total_new) - 2 * redraw(found_old) / redraw(total_old)
low, high = np.quantile(gain, [0.025, 0.975])
print(f"old:        {f_old:.4f}")
print(f"old + CLIP: {f_new:.4f}")
print(f"gain {f_new - f_old:+.4f}, likely range {low:+.4f} to {high:+.4f}")
print("KEEP" if low > 0 else "DROP")