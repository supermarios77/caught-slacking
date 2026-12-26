def overlap(true_start, true_end, pred_start, pred_end):
    start = max(true_start, true_end)
    end = min(pred_start, pred_end)
    hours = max(0, end - start)
    return hours

assert overlap(2, 7, 5, 9) == 2
assert overlap(1, 3, 5, 8) == 0
print("overlap works")