"""Do grid features help? Run: python -m experiments.grid_test"""

import json
from itertools import product

import lightgbm as lgb
import numpy as np

from slacking.context import add_context
from experiments.grid import OUT
from tools.extract import CACHE
from slacking.folds import N_FOLDS, make_folds
from slacking.metric import DATA, f1
from slacking.segments import to_segments
from train import PARAMS, ROUNDS, labels_for


def evaluate(videos, folds, rows):
    """Cross-validated F1 for one list of per-video feature tables."""
    tables = [add_context(r) for r in rows]
    X = np.vstack(tables)
    y = np.concatenate([labels_for(v, len(t)) for v, t in zip(videos, tables)])
    row_fold = np.concatenate(
        [np.full(len(t), folds[v["person"]]) for v, t in zip(videos, tables)]
    )

    prob = np.zeros(len(X))
    for k in range(N_FOLDS):
        train, test = row_fold != k, row_fold == k
        model = lgb.train(PARAMS, lgb.Dataset(X[train], y[train]), ROUNDS)
        prob[test] = model.predict(X[test])
    per_video = np.split(prob, np.cumsum([len(t) for t in tables])[:-1])

    actual = [v["segments"] for v in videos]
    return max(
        f1(actual, [to_segments(p, v["duration"], *s) for p, v in zip(per_video, videos)])
        for s in product([2, 5, 10], [0.15, 0.2, 0.25, 0.3], [0, 5])
    )


if __name__ == "__main__":
    videos = [
        v
        for v in json.loads(DATA.read_text())
        if (OUT / f"{v['id']}.npy").exists() and (CACHE / f"{v['id']}.npy").exists()
    ]
    folds = make_folds(videos)

    old, new = [], []
    for v in videos:
        a = np.load(CACHE / f"{v['id']}.npy")
        b = np.load(OUT / f"{v['id']}.npy")
        n = min(len(a), len(b))
        old.append(a[:n])
        new.append(np.hstack([a[:n], b[:n]]))

    print(f"{len(videos)} videos")
    print(f"old features:  {evaluate(videos, folds, old):.4f}")
    print(f"old + grid:    {evaluate(videos, folds, new):.4f}")