"""List the videos where the model makes its biggest mistakes."""

import json

import numpy as np

from slacking.metric import DATA, overlap
from slacking.segments import to_segments
from train import MODELS, OOF

TOP = 5


def seconds(segments):
    return sum(end - start for start, end in segments)


if __name__ == "__main__":
    settings = json.loads((MODELS / "settings.json").read_text())
    probs = np.load(OOF)
    saved = set(probs.files)
    videos = [v for v in json.loads(DATA.read_text()) if v["id"] in saved]

    actual = [v["segments"] for v in videos]
    predicted = [to_segments(probs[v["id"]], v["duration"], **settings) for v in videos]
    found = [overlap(a, p) for a, p in zip(actual, predicted)]
    false_alarm = [seconds(p) - f for p, f in zip(predicted, found)]
    missed = [seconds(a) - f for a, f in zip(actual, found)]

    for name, errors in [("false alarms", false_alarm), ("missed", missed)]:
        print(f"\nworst {name}:")
        for i in np.argsort(errors)[::-1][:TOP]:
            print(f"  {errors[i]:5.0f}s  {videos[i]['id']}  true={actual[i]}")
            print(f"         predicted={predicted[i]}")
            print(f"         {videos[i]['video_url']}")