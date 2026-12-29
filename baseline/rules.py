import json

import numpy as np

from pipeline.features import long_freezes
from pipeline.score import f1_score

STILL_BELOW = 0.003
MIN_SECONDS = 8


def predict_marks(changes, duration):
    still = changes < STILL_BELOW
    marks = []
    for start, end in long_freezes(still, MIN_SECONDS):
        marks.append([max(0, start - 1), min(end, duration)])
    return marks


if __name__ == "__main__":
    with open("data/train.json", encoding="utf-8") as f:
        videos = json.load(f)
    changes = np.load("data/changes.npz")

    true = {}
    pred = {}
    for video in videos:
        video_id = video["id"]
        true[video_id] = video["segments"]
        if video_id in changes:
            pred[video_id] = predict_marks(changes[video_id], video["duration"])
    print(f"F1: {f1_score(true, pred):.3f}")
