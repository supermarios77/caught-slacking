import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from pipeline.features import find_freezes
from pipeline.network import predict_network, train_network
from pipeline.score import f1_score

SEEDS = [0, 1]
CUTOFFS = np.arange(0.10, 0.70, 0.05)


def load_videos():
    with open("data/train.json", encoding="utf-8") as f:
        return json.load(f)


def load_tables():
    movement = np.load("data/movement.npz")
    clip = np.load("data/clip.npz")
    return {i: np.concatenate([movement[i], clip[i]], axis=1) for i in movement}


def marked_part(marks, seconds):
    part = np.zeros(seconds, dtype=np.float32)
    second = np.arange(seconds)
    for start, end in marks:
        part += np.clip(np.minimum(end, second + 1) - np.maximum(start, second), 0, 1)
    return part.clip(0, 1)


def make_folds(videos):
    people = [video["person"] for video in videos]
    splits = GroupKFold(n_splits=5).split(videos, groups=people)
    return [{videos[k]["id"] for k in val} for _, val in splits]


def run_fold(job):
    fold, seed = job
    torch.set_num_threads(2)
    videos, tables = load_videos(), load_tables()
    val_ids = make_folds(videos)[fold]
    marks = {video["id"]: video["segments"] for video in videos}

    train_tables = {i: t for i, t in tables.items() if i not in val_ids}
    marked = {i: marked_part(marks[i], len(t)) for i, t in train_tables.items()}
    trained = train_network(train_tables, marked, seed)
    print(f"fold {fold + 1}, network {seed + 1} trained", flush=True)
    return seed, {i: predict_network(trained, tables[i]) for i in tables if i in val_ids}


def to_marks(guess, cutoff, duration):
    runs = find_freezes(guess > cutoff)
    return [[s, min(e, duration)] for s, e in runs if s < duration]


def cross_validate(guesses, true, durations, folds):
    final, cutoffs, scores = {}, [], []
    options = {
        c: {i: to_marks(g, c, durations[i]) for i, g in guesses.items()}
        for c in CUTOFFS
    }

    def score(pred, ids):
        return f1_score(
            {i: true[i] for i in ids}, {i: pred[i] for i in ids if i in pred}
        )

    for val_ids in folds:
        train_ids = set(true) - val_ids
        cutoff = max(CUTOFFS, key=lambda c: score(options[c], train_ids))
        final.update({i: m for i, m in options[cutoff].items() if i in val_ids})
        cutoffs.append(round(float(cutoff), 2))
        scores.append(round(score(final, val_ids), 3))
    return f1_score(true, final), scores, cutoffs


if __name__ == "__main__":
    assert list(marked_part([[1, 2.5]], 4)) == [0, 1, 0.5, 0]
    assert to_marks(np.array([0.1, 0.9, 0.9]), 0.5, 2.5) == [[1, 2.5]]

    videos = load_videos()
    true = {video["id"]: video["segments"] for video in videos}
    durations = {video["id"]: video["duration"] for video in videos}
    folds = make_folds(videos)

    networks = {seed: {} for seed in SEEDS}
    jobs = [(fold, seed) for seed in SEEDS for fold in range(5)]
    with ProcessPoolExecutor(5) as pool:
        for seed, guesses in pool.map(run_fold, jobs):
            networks[seed].update(guesses)

    average = {
        i: np.mean([networks[seed][i] for seed in SEEDS], axis=0) for i in networks[0]
    }
    np.savez("data/oof.npz", **average)

    for name, guesses in (("One network", networks[0]), ("Average", average)):
        f1, scores, cutoffs = cross_validate(guesses, true, durations, folds)
        print(f"{name}: F1 {f1:.3f}  folds {scores}  cutoffs {cutoffs}")