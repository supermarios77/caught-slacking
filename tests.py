"""Quick checks for the code every score depends on. Run: python tests.py"""

import numpy as np

from context import add_context
from features import FPS, NAMES, frame_features
from folds import make_folds
from metric import f1, overlap
from segments import to_segments


def test_metric():
    assert overlap([[0, 10]], [[5, 20]]) == 5
    assert overlap([[0, 10]], [[10, 20]]) == 0
    assert f1([[[0, 10]]], [[[0, 10]]]) == 1.0
    assert f1([[[0, 10]]], [[]]) == 0.0
    # 5 s shared, 10 s true, 10 s predicted: 2 * 5 / 20
    assert f1([[[0, 10]]], [[[5, 15]]]) == 0.5


def test_segments():
    prob = np.array([0, 1, 1, 1, 1, 0], float)  # one row per 1 / FPS seconds
    assert to_segments(prob, 10, 0, 0.5, 0) == [[1 / FPS, 5 / FPS]]
    assert to_segments(prob, 2, 0, 0.5, 0) == [[1 / FPS, 2.0]]  # cut at duration
    assert to_segments(prob, 10, 0, 0.5, 5 / FPS) == []  # too short
    assert to_segments(np.empty(0), 3, 0, 0.5, 0) == []


def test_folds():
    videos = [
        {"person": person, "duration": 60, "segments": [[0, 5]]}
        for person in "abcdefghij"
    ]
    folds = make_folds(videos + videos)
    assert set(folds) == set("abcdefghij")  # everyone has exactly one fold
    assert set(folds.values()) == set(range(5))  # no fold is empty


def test_features():
    frames = np.zeros((4, 90, 160, 3), np.uint8)
    frames[2:] = 255  # black, then white
    features = frame_features(frames)
    assert features.shape == (4, len(NAMES))
    changed = features[:, NAMES.index("changed")]
    assert changed.tolist() == [0, 0, 1, 0]
    assert add_context(features).shape == (4, 5 * len(NAMES) + 2)


if __name__ == "__main__":
    test_metric()
    test_segments()
    test_folds()
    test_features()
    print("all tests passed")