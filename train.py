import json
from sklearn.model_selection import GroupKFold

DATA = "./data/train.json"

with open(DATA, 'r', encoding="utf-8") as f:
    data = json.load(f)

people = [video["person"] for video in data]
splitter = GroupKFold(n_splits=5)

