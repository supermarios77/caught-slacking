import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
from PIL import Image

from context import add_context
from features import FPS, HEIGHT, WIDTH, frame_features
from segments import to_segments

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
WORKERS = 8


def video_features(frame_dir):
    """Features for one video from its 1-per-second JPEGs, or None if unreadable."""
    try:
        files = sorted(Path(frame_dir).glob("*.jpg"))
        frames = np.stack(
            [np.asarray(Image.open(f).convert("RGB").resize((WIDTH, HEIGHT), Image.BOX)) for f in files]
        )
        # The models were trained at FPS rows a second; the test frames come at 1.
        return np.repeat(frame_features(frames), FPS, axis=0)
    except Exception as error:
        print(f"failed {frame_dir}: {error}")
        return None


def predict(rows, frames_dir):
    """Return {video id: [[start, end], ...]} for rows from videos.csv."""
    models = [lgb.Booster(model_file=str(p)) for p in sorted(MODELS.glob("fold*.txt"))]
    settings = json.loads((MODELS / "settings.json").read_text())

    ids = [row["id"] for row in rows]
    results = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for row, features in zip(rows, pool.map(video_features, [frames_dir / i for i in ids])):
            segments = []
            if features is not None:
                table = add_context(features)
                prob = np.mean([m.predict(table) for m in models], axis=0)
                duration = float(row.get("duration") or len(table) / FPS)
                segments = to_segments(prob, duration, **settings)
            results[row["id"]] = segments
    return results


if __name__ == "__main__":
    test = HERE / "test"
    with open(test / "videos.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    results = predict(rows, test / "frames")
    with open(HERE / "predictions.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["id", "start", "end"])
        for video_id, segments in results.items():
            out.writerows([video_id, start, end] for start, end in segments)
    print(f"wrote {sum(map(len, results.values()))} segments for {len(results)} videos")
