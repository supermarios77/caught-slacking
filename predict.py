import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np

from context import add_context
from features import FPS, download, frame_features, read_frames
from segments import to_segments

MODELS = Path(__file__).resolve().parent / "models"
WORKERS = 6


def video_features(video):
    """Features for one video, or None if it can't be read."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "video"
            download(video["video_url"], path)
            frames = read_frames(path)
        return frame_features(frames) if len(frames) else None
    except Exception as error:
        print(f"failed {video['id']}: {error}")
        return None


def predict(videos):
    """Return {video id: [[start, end], ...]}."""
    models = [lgb.Booster(model_file=str(p)) for p in sorted(MODELS.glob("fold*.txt"))]
    settings = json.loads((MODELS / "settings.json").read_text())

    results = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for video, features in zip(videos, pool.map(video_features, videos)):
            segments = []
            if features is not None:
                table = add_context(features)
                prob = np.mean([m.predict(table) for m in models], axis=0)
                duration = video.get("duration", len(table) / FPS)
                segments = to_segments(prob, duration, **settings)
            results[video["id"]] = segments
    return results


if __name__ == "__main__":
    source = Path(sys.argv[1])
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("predictions.json")

    results = predict(json.loads(source.read_text()))
    target.write_text(json.dumps(results, indent=1))
    print(f"wrote {len(results)} predictions to {target}")
