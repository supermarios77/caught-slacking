import json
from collections import defaultdict

from slacking.metric import DATA

N_FOLDS = 5


def slack_seconds(video):
    return sum(end - start for start, end in video["segments"])


def make_folds(videos, n_folds=N_FOLDS):
    """Map each person to one fold, balancing slack seconds and footage."""
    slack = defaultdict(float)
    footage = defaultdict(float)
    for v in videos:
        slack[v["person"]] += slack_seconds(v)
        footage[v["person"]] += v["duration"]

    total_slack = sum(slack.values())
    total_footage = sum(footage.values())
    weight = {p: slack[p] / total_slack + footage[p] / total_footage for p in footage}

    load = [0.0] * n_folds
    folds = {}
    for person in sorted(weight, key=lambda p: (-weight[p], p)):
        fold = load.index(min(load))
        folds[person] = fold
        load[fold] += weight[person]
    return folds


if __name__ == "__main__":
    videos = json.loads(DATA.read_text())
    folds = make_folds(videos)

    for k in range(N_FOLDS):
        group = [v for v in videos if folds[v["person"]] == k]
        people = len({v["person"] for v in group})
        hours = sum(v["duration"] for v in group) / 3600
        slack = sum(slack_seconds(v) for v in group)
        print(
            f"fold {k}: {people:3d} people, {len(group):4d} videos, "
            f"{hours:5.1f} h, {slack:6.0f} slack s"
        )
