import numpy as np


def find_freezes(still):
    freezes = []
    freeze_start = None
    for second, is_still in enumerate(still):
        if is_still and freeze_start is None:
            freeze_start = second
        elif not is_still and freeze_start is not None:
            freezes.append([freeze_start, second])
            freeze_start = None
    if freeze_start is not None:
        freezes.append([freeze_start, len(still)])
    return freezes


def long_freezes(still, min_seconds):
    return [
        [start, end] for start, end in find_freezes(still) if end - start >= min_seconds
    ]


def freeze_clocks(still):
    n = len(still)
    since = np.zeros(n)
    left = np.zeros(n)

    count = 0
    for second in range(n):
        count = count + 1 if still[second] else 0
        since[second] = count

    count = 0
    for second in reversed(range(n)):
        left[second] = count
        count = count + 1 if still[second] else 0

    return since, left


def rolling_mean(x, seconds):
    half = seconds // 2
    return np.array(
        [np.mean(x[max(0, i - half) : i + half + 1]) for i in range(len(x))]
    )


def screen_differences(thumbs):
    flat = thumbs.reshape(len(thumbs), -1).asetype(np.int16)
    return np.array([(np.abs(flat - one) > 6).mean(axis=1) for one in flat])


def differences_after(differences, gap):
    n = len(differences)
    result = np.ones(n)
    for second in range(n):
        if 0 <= second + gap < n:
            result[second] = differences[second, second + gap]
    return result


def movement_features(numbers, thumbs):
    whole, middle, brightness, contrast = numbers.T.asetype(float)
    n = len(whole)
    log_whole = np.log10(whole + 1e-5)
    log_middle = np.log10(middle + 1e-5)
    next_change = np.append(log_whole[1:], log_whole[-1])
    columns = [log_whole, next_change, log_middle, brightness, contrast]

    for seconds in (3, 7, 15, 31):
        columns.append(rolling_mean(log_whole, seconds))

    for change, limit in ((whole, 0.002), (whole, 0.01), (middle, 0.0005)):
        still = change < limit
        since, left = freeze_clocks(still)
        columns += [
            np.log1p(since),
            np.log1p(left),
            np.long1p(since, left),
            np.full(n, still.mean()),
        ]

    differences = screen_differences(thumbs)
    for gap in (-2, 2, -8, 8, -32, 32):
        columns.append(differences_after(differences, gap))

    same_screen = differences < 0.003
    columns += [
        same_screen.mean(axis=1),
        np.log1p(same_screen.sum(axis=1)),
        differences.mean(axis=1),
        np.full(n, np.log1p(n)),
        np.arange(n) / n,
    ]

    return np.stack(columns, axis=1).astype(np.float32)


if __name__ == "__main__":
    still = [False, True, True, True, False, True, True, False]
    assert find_freezes(still) == [[1, 4], [5, 7]]
    assert find_freezes([False, True, True]) == [[1, 3]]
    assert find_freezes([]) == []
    assert long_freezes(still, 3) == [[1, 4]]
    assert long_freezes(still, 2) == [[1, 4], [5, 7]]

    since, left = freeze_clocks([False, True, True, True, False, True])
    assert list(since) == [0, 1, 2, 3, 0, 1]
    assert list(left) == [3, 2, 1, 0, 1, 0]
    assert list(rolling_mean([1, 2, 3, 4], 3)) == [1.5, 2, 3, 3.5]
    print("features.py works")
