import json
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np

from slacking.clip_features import (
    CHANGE_WEIGHT,
    change_table,
    clip_table,
    load_assets,
)
from slacking.context import STILL_COL, add_context
from tools.extract import CACHE
from slacking.features import FPS
from slacking.folds import N_FOLDS, make_folds
from slacking.metric import DATA, f1
from slacking.segments import to_segments

MODELS = Path("models")
EMBEDDINGS = Path("train/embeddings.npz")
OOF = CACHE / "oof.npz"
ROUNDS = 300
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.02,
    "num_leaves": 31,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.8,
    "lambda_l2": 5.0,
    "seed": 0,
    "verbosity": -1,
}


def labels_for(video, n_rows):
    """1 for each row whose middle falls inside a slack segment."""
    middles = (np.arange(n_rows) + 0.5) / FPS
    y = np.zeros(n_rows, np.int8)
    for start, end in video["segments"]:
        y[(middles >= start) & (middles < end)] = 1
    return y


if __name__ == "__main__":
    everyone = json.loads(DATA.read_text())
    folds = make_folds(everyone)
    videos = [v for v in everyone if (CACHE / f"{v['id']}.npy").exists()]

    tables = [
        # one cached row a second, repeated to FPS rows just as predict.py does
        add_context(np.repeat(np.load(CACHE / f"{v['id']}.npy"), FPS, axis=0))
        for v in videos
    ]
    X = np.vstack(tables)
    y = np.concatenate([labels_for(v, len(t)) for v, t in zip(videos, tables)])
    row_fold = np.concatenate(
        [np.full(len(t), folds[v["person"]]) for v, t in zip(videos, tables)]
    )
    print(f"{len(videos)} videos, {len(X)} rows, {y.mean():.1%} slack")

    # Moving-screen rows get a second model that also sees the CLIP columns.
    embeddings, assets = np.load(EMBEDDINGS), load_assets(MODELS)
    clip = np.vstack(
        [
            clip_table(embeddings[v["id"]], len(t), assets)
            for v, t in zip(videos, tables)
        ]
    )
    X_clip = np.hstack([X, clip])
    X_change = np.vstack(
        [
            change_table(embeddings[v["id"]], len(t), assets)
            for v, t in zip(videos, tables)
        ]
    )
    moving = X[:, STILL_COL] == 0

    # each row is predicted by models that never saw that person
    prob = np.zeros(len(X))
    prob_change = np.zeros(len(X))
    MODELS.mkdir(exist_ok=True)
    for k in range(N_FOLDS):
        train, test = row_fold != k, row_fold == k
        model = lgb.train(PARAMS, lgb.Dataset(X[train], y[train]), ROUNDS)
        prob[test] = model.predict(X[test])
        model.save_model(str(MODELS / f"fold{k}.txt"))

        train, test = train & moving, test & moving
        model = lgb.train(PARAMS, lgb.Dataset(X_clip[train], y[train]), ROUNDS)
        prob[test] = model.predict(X_clip[test])
        model.save_model(str(MODELS / f"moving{k}.txt"))

        train, test = row_fold != k, row_fold == k
        model = lgb.train(PARAMS, lgb.Dataset(X_change[train], y[train]), ROUNDS)
        prob_change[test] = model.predict(X_change[test])
        model.save_model(str(MODELS / f"change{k}.txt"))
        print(f"fold {k} trained")

    prob = (1 - CHANGE_WEIGHT) * prob + CHANGE_WEIGHT * prob_change
    ends = np.cumsum([len(t) for t in tables])
    per_video = np.split(prob, ends[:-1])
    actual = [v["segments"] for v in videos]
    np.savez(OOF, **{v["id"]: p for v, p in zip(videos, per_video)})

    def score(smooth, threshold, min_len):
        predicted = [
            to_segments(p, v["duration"], smooth, threshold, min_len)
            for p, v in zip(per_video, videos)
        ]
        return f1(actual, predicted)

    grid = product(
        [2, 5, 10, 20, 30, 60],
        [0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.35, 0.4],
        [0, 2, 5, 10],
    )
    best_score, best = max((score(*setting), setting) for setting in grid)
    smooth, threshold, min_len = best

    settings = {"smooth": smooth, "threshold": threshold, "min_len": min_len}
    (MODELS / "settings.json").write_text(json.dumps(settings))
    print("best settings:", settings)
    print(f"cross-validation F1: {best_score:.4f}")

    for k in range(N_FOLDS):
        chosen = [i for i, v in enumerate(videos) if folds[v["person"]] == k]
        predicted = [
            to_segments(per_video[i], videos[i]["duration"], smooth, threshold, min_len)
            for i in chosen
        ]
        print(f"fold {k} F1: {f1([actual[i] for i in chosen], predicted):.4f}")
