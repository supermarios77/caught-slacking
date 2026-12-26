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
        [start, end]
        for start, end in find_freezes(still)
        if end - start >= min_seconds
    ]

if __name__ == "__main__":
    still = [False, True, True, True, False, True, True, False]
    assert find_freezes(still) == [[1, 4], [5, 7]]
    assert find_freezes([False, True, True]) == [[1, 3]]
    assert find_freezes([]) == []
    assert long_freezes(still, 3) == [[1, 4]]
    assert long_freezes(still, 2) == [[1, 4], [5, 7]]
    print("features.py works")