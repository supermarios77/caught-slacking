def overlap(true_start, true_end, pred_start, pred_end):
    start = max(true_start, pred_start)
    end = min(true_end, pred_end)
    hours = max(0, end - start)
    return hours

def total_overlap(true_marks, pred_marks):
    total = 0
    for true_start, true_end in true_marks:
        for pred_start, pred_end in pred_marks:
            total += overlap(true_start, true_end, pred_start, pred_end)
    return total

def total_length(marks):
    return sum(end - start for start, end in marks)

def f1_score(true, pred):
    assert set(pred) <= set(true), "pred has a video id that isn't in true"
    right = flagged = marked = 0
    for video_id in true:
        true_marks = true[video_id]
        pred_marks = pred.get(video_id, [])
        right += total_overlap(true_marks, pred_marks)
        flagged += total_length(pred_marks)
        marked += total_length(true_marks)
    if flagged + marked == 0:
        return 0.0
    return 2 * right / (flagged + marked)

if __name__ == "__main__":
    assert overlap(2, 7, 5, 9) == 2
    assert overlap(1, 3, 5, 8) == 0
    assert total_overlap([[10, 20], [30, 40]], [[15, 35]]) == 10
    assert total_overlap([[10, 20], [30, 40]], [[15, 18], [35, 50]]) == 8

    true = {"A": [[10, 20]], "B": []}
    assert f1_score(true, true) == 1
    assert f1_score(true, {}) == 0
    assert abs(f1_score(true, {"A": [[15, 25]], "B": [[0, 10]]}) - 1 / 3) < 1e-9
    print("score.py works")