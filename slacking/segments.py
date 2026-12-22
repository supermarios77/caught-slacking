"""Turn row probabilities into [start, end] segments."""

import numpy as np

from slacking.context import rolling_mean
from slacking.features import FPS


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
