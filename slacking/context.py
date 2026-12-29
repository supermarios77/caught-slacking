import numpy as np

from slacking.features import FPS

SHORT, LONG = 5, 30  # window sizes in seconds
STILL_COL = 24  # add_context column holding the frozen stretch length


def rolling_mean(x, half):
    """Average each row with 'half' rows before and after it."""
    padded = np.pad(x, ((half, half), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1, axis=0)
    return windows.mean(axis=-1)


def still_seconds(features):
    """For each row, the length of the frozen stretch it belongs to."""
    still = features[:, 1] < 0.005  # column 1 is "changed"
    length = np.zeros(len(still), np.float32)
    start = 0
    for i in range(1, len(still) + 1):
        if i == len(still) or still[i] != still[start]:
            if still[start]:
                length[start:i] = (i - start) / FPS
            start = i
    return length


def add_context(features):
    """Each row: itself, its surroundings, and a summary of the whole video."""
    if len(features) == 0:
        return np.empty((0, 5 * features.shape[1] + 2), np.float32)

    short = rolling_mean(features, SHORT * FPS // 2)
    long = rolling_mean(features, LONG * FPS // 2)
    still = still_seconds(features)[:, None]
    whole = np.tile(features.mean(axis=0), (len(features), 1))
    length = np.full((len(features), 1), len(features) / FPS)
    relative = short - whole
    return np.hstack([features, short, long, still, whole, length, relative]).astype(
        np.float32
    )


if __name__ == "__main__":
    toy = np.array([[0, 0, 0, 10, 10, 10]]).T
    print(rolling_mean(toy, 1).ravel().round(2))
