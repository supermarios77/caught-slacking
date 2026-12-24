import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np

from slacking.clip_features import (
    CHANGE_WEIGHT,
    change_table,
    clip_table,
    load_assets,
)
from slacking.context import STILL_COL, add_context
from slacking.features import FPS, box_features
from slacking.network import WEIGHT, load_network, network_prob
from slacking.segments import to_segments

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
WORKERS = 8


def video_features(frame_dir):
    """Features for one video from its 1-per-second JPEGs, or None if unreadable."""
    try:
        # The models see FPS rows a second; the frames come at 1.
        return np.repeat(box_features(frame_dir), FPS, axis=0)
    except Exception as error:
        print(f"failed {frame_dir}: {error}")
        return None

def load_models(pattern):
    return [lgb.Booster(model_file=str(p)) for p in sorted(MODELS.glob(pattern))]


def predict(rows, test_dir):
    """Return {video id: [[start, end], ...]} for rows from videos.csv."""
    frames_dir = test_dir / "frames"
    models, moving_models = load_models("fold*.txt"), load_models("moving*.txt")
    change_models = load_models("change*.txt")
    network = load_network(MODELS / "net.pt")
    assets = load_assets(MODELS)
    embeddings = np.load(test_dir / "embeddings.npz")
    settings = json.loads((MODELS / "settings.json").read_text())

    failed = rescored = 0
    ids = [row["id"] for row in rows]
    results = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for row, features in zip(
            rows, pool.map(video_features, [frames_dir / i for i in ids])
        ):
            segments = []
            if features is not None:
                table = add_context(features)
                prob = np.mean([m.predict(table) for m in models], axis=0)
                # Moving-screen rows are rescored with the CLIP columns added.
                moving = table[:, STILL_COL] == 0
                if moving.any() and row["id"] in embeddings.files:
                    clip = clip_table(embeddings[row["id"]], len(table), assets)
                    full = np.hstack([table[moving], clip[moving]])
                    prob[moving] = np.mean(
                        [m.predict(full) for m in moving_models], axis=0
                    )
                    rescored += 1
                # Blend in the models that watch how the embeddings change.
                if len(table) and row["id"] in embeddings.files:
                    change = change_table(embeddings[row["id"]], len(table), assets)
                    other = np.mean([m.predict(change) for m in change_models], axis=0)
                    prob = (1 - CHANGE_WEIGHT) * prob + CHANGE_WEIGHT * other
                    # Then in the network that reads the whole timeline
                    timeline = network_prob(network, table, embeddings[row["id"]])
                    prob = (1 - WEIGHT) * prob + WEIGHT * timeline
                duration = float(row.get("duration") or len(table) / FPS)
                segments = to_segments(prob, duration, **settings)
            else:
                failed += 1
            results[row["id"]] = segments
    print(f"{failed} failed, {rescored} rescored with CLIP, of {len(rows)} videos.")
    return results


if __name__ == "__main__":
    test = HERE / "test"
    with open(test / "videos.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    results = predict(rows, test)
    with open(HERE / "predictions.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["id", "start", "end"])
        for video_id, segments in results.items():
            out.writerows([video_id, start, end] for start, end in segments)
    print(f"wrote {sum(map(len, results.values()))} segments for {len(results)} videos")
