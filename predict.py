import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from motion import video_changes
from rules import predict_marks

HERE = Path(__file__).parent
TEST = HERE / "test"


def load_frame(path):
    return np.asarray(Image.open(path).convert("L"), np.int16)


def predict_video(row):
    video_id = row["id"]
    try:
        files = sorted((TEST / "frames" / video_id).glob("*.jpg"))
        frames = [load_frame(path) for path in files]
        marks = predict_marks(video_changes(frames), float(row["duration"]))
    except Exception as error:
        print(f"Skipped {video_id}: {error!r}")
        marks = []
    return video_id, marks

if __name__ == "__main__":
    with open(TEST / "videos.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(predict_video, rows))

    with open(HERE / "predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "start", "end"])
        for video_id, marks in results:
            for start, end in marks:
                writer.writerow([video_id, start, end])

    print(f"Wrote {sum(len(marks) for _, marks in results)} marks for {len(rows)} vidros")