"""CV F1 with settings picked on other folds. Run: python -m expirements.crossfit"""

import json
from itertools import product

import numpy as np

from slacking.folds import N_FOLDS, make_folds
from slacking.metric import DATA, overlap
from slacking.segments import to_segments
from train import OOF

GRID = list(
    product(
        [2, 5, 10, 20, 30, 60],
        [0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.35, 0.4],
        [0, 2, 5, 10],
    )
)

everyone = json.loads(DATA.read_text())
folds = make_folds(everyone)
oof = np.load(OOF)
videos = [v for v in everyone if v["id"] in oof.files]
fold = np.array([folds[v["person"]] for v in videos])
probs = [oof[v["id"]] for v in videos]

# For every setting and video: seconds found, and true plus predicted seconds.
found = np.zeros((len(GRID), len(videos)))
total = np.zeros((len(GRID), len(videos)))
for i, setting in enumerate(GRID):
    for j, (p, v) in enumerate(zip(probs, videos)):
        predicted = to_segments(p, v["duration"], *setting)
        found[i, j] = overlap(v["segments"], predicted)
        total[i, j] = sum(e - s for s, e in v["segments"] + predicted)


def pooled(i, rows):
    return 2 * found[i, rows].sum() / total[i, rows].sum()


def best(rows):
    return max(range(len(GRID)), key=lambda i: pooled(i, rows))


hits = seconds = 0
for k in range(N_FOLDS):
    test = fold == k
    i = best(~test)  # picked without this fold
    hits += found[i, test].sum()
    seconds += total[i, test].sum()
    print(f"fold {k}: settings {GRID[i]} F1 {pooled(i, test):.4f}")

i = best(slice(None))
print(f"tuned on everything: {pooled(i, slice(None)):.4f} {GRID[i]}")
print(f"cross-fitted:        {2 * hits / seconds:.4f}")
