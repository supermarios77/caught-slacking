import json
from sklearn.model_selection import GroupKFold

DATA = "./data/train.json"

with open(DATA, 'r', encoding="utf-8") as f:
    data = json.load(f)

people = [video["person"] for video in data]
splitter = GroupKFold(n_splits=5)

for fold, (train_indices, val_indices) in enumerate(splitter.split(data, groups=people), start = 1):
    print(f"Fold {fold}: {len(train_indices)} train videos, {len(val_indices)} val videos")

    train_people = {data[i]["person"] for i in train_indices}
    val_people = {data[i]["person"] for i in val_indices}

    assert train_people.isdisjoint(val_people), f"Data leakage in fold {fold}: {train_people & val_people}"