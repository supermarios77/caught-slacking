import numpy as np

from features import FPS

SHORT, LONG = 5, 30  # window sizes in seconds


def rolling_mean(x, half):
    """Average each row with 'half' rows before and after it."""
    padded = np.pad(x, ((half, half), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1, axis=0)
    return windows.mean(axis=-1)


def add_context(features):
    """Put each row's own values next to its short and long averages."""
    if len(features) == 0:
        return np.empty((0, 3 * features.shape[1]), np.float32)

    short = rolling_mean(features, SHORT * FPS // 2)
    long = rolling_mean(features, LONG * FPS // 2)
    return np.hstack([features, short, long]).astype(np.float32)

if __name__ == "__main__":
    toy = np.array([[0, 0, 0, 10, 10, 10]]).T
    print(rolling_mean(toy, 1).ravel().round(2))