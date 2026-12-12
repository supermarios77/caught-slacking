import json
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np

from context import add_context, rolling_mean
from extract import CACHE
from features import FPS
from folds import N_FOLDS, make_folds
from metric import DATA, f1, overlap

MODELS = Path("models")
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


def to_segments(prob, duration, smooth, threshold, min_len):
    """Turn one video's row probabilities into [start, end] segments."""
    if len(prob) == 0:
        return []
    if smooth:
        prob = rolling_mean(prob[:, None], smooth)[:, 0]

    flags = np.concatenate([[False], prob > threshold, [False]])
    edges = np.flatnonzero(flags[1:] != flags[:-1])

    segments = []
    for first, after in zip(edges[::2], edges[1::2]):
        start, end = float(first / FPS), float(min(after / FPS, duration))
        if end > start and end - start >= min_len:
            segments.append([start, end])
    return segments


if __name__ == "__main__":
    everyone = json.loads(DATA.read_text())
    folds = make_folds(everyone)
    videos = [v for v in everyone if (CACHE / f"{v['id']}.npy").exists()]

    tables = [add_context(np.load(CACHE / f"{v['id']}.npy")) for v in videos]
    X = np.vstack(tables)
    y = np.concatenate([labels_for(v, len(t)) for v, t in zip(videos, tables)])
    row_fold = np.concatenate(
        [np.full(len(t), folds[v["person"]]) for v, t in zip(videos, tables)]
    )
    print(f"{len(videos)} videos, {len(X)} rows, {y.mean():.1%} slack")

    # each row is predicted by a model that never saw that person
    prob = np.zeros(len(X))
    MODELS.mkdir(exist_ok=True)
    for k in range(N_FOLDS):
        train, test = row_fold != k, row_fold == k
        model = lgb.train(PARAMS, lgb.Dataset(X[train], y[train]), ROUNDS)
        prob[test] = model.predict(X[test])
        model.save_model(str(MODELS / f"fold{k}.txt"))
        print(f"fold {k} trained")

    ends = np.cumsum([len(t) for t in tables])
    per_video = np.split(prob, ends[:-1])
    actual = [v["segments"] for v in videos]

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

    def seconds(segments):
        return sum(end - start for start, end in segments)

    predicted = [
        to_segments(p, v["duration"], smooth, threshold, min_len)
        for p, v in zip(per_video, videos)
    ]
    found = [overlap(a, p) for a, p in zip(actual, predicted)]
    false_alarm = [seconds(p) - f for p, f in zip(predicted, found)]
    missed = [seconds(a) - f for a, f in zip(actual, found)]

    for name, errors in [("false alarms", false_alarm), ("missed", missed)]:
        print(f"\nworst {name}:")
        for i in np.argsort(errors)[::-1][:5]:
            print(f"  {errors[i]:5.0f}s  {videos[i]['id']}  true={actual[i]}")
            print(f"         predicted={predicted[i]}")
            print(f"         {videos[i]['video_url']}")
