import json
from pathlib import Path

DATA = Path("data/train.json")


def overlap(a, b):
    """Seconds shared between two lists of [start, end] segments."""
    return sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)


def f1(actual, predicted):
    """Pooled F1 over all videos. One list of segments per video, same order."""
    found = sum(overlap(a, p) for a, p in zip(actual, predicted))
    total = sum(e - s for v in actual + predicted for s, e in v)
    return 2 * found / total if total else 1.0


if __name__ == "__main__":
    videos = json.loads(DATA.read_text())
    actual = [v["segments"] for v in videos]
    nothing = [[] for _ in videos]
    everything = [[[0, v["duration"]]] for v in videos]

    print(f"perfect: {f1(actual, actual):.4f}")
    print(f"nothing: {f1(actual, nothing):.4f}")
    print(f"flag all: {f1(actual, everything):.4f}")
