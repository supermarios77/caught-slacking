"""Where on the screen things change: a 4x4 grid. Run: python -m experiments.grid"""

import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from slacking.context import rolling_mean
from tools.extract import CACHE, WORKERS
from slacking.features import FPS, download
from slacking.metric import DATA

WIDTH, HEIGHT = 320, 180
GRID = 4
COLUMNS = 6
OUT = CACHE / "grid"


def read_gray(path):
    """Decode a video into grey frames of shape (frames, HEIGHT, WIDTH)."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", f"fps={FPS}, scale={WIDTH}:{HEIGHT}",
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH)


def grid_features(frames):
    """One row per frame describing where the screen changed."""
    if len(frames) == 0:
        return np.empty((0, COLUMNS), np.float32)

    previous = np.concatenate([frames[:1], frames[:-1]])
    changed = (np.maximum(frames, previous) - np.minimum(frames, previous)) > 25
    cells = changed.reshape(len(frames), GRID, HEIGHT // GRID, GRID, WIDTH // GRID)
    cells = cells.mean(axis=(2, 4)).reshape(len(frames), GRID * GRID)

    active = cells > 0.002
    ordered = np.sort(cells, axis=1)
    # how often each cell was active in the surrounding 30 seconds
    busy = rolling_mean(active.astype(np.float32), 15 * FPS)

    columns = [
        active.mean(axis=1),  # how much of the screen is moving
        ordered[:, -1],  # busiest cell
        ordered[:, -4:].mean(axis=1),  # busiest four cells
        ordered[:, -1] / (cells.sum(axis=1) + 1e-6),  # is change in one place?
        busy.max(axis=1),  # most persistent cell
        (busy > 0.7).mean(axis=1),  # share of cells that keep moving
    ]
    return np.stack(columns, axis=1).astype(np.float32)


def extract_grid(video):
    """Save one video's grid features to cache/grid/<id>.npy"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "video"
        download(video["video_url"], path)
        features = grid_features(read_gray(path))

    partial = OUT / f"{video['id']}.part.npy"
    np.save(partial, features)
    partial.rename(OUT / f"{video['id']}.npy")


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    videos = json.loads(DATA.read_text())[:count]

    OUT.mkdir(parents=True, exist_ok=True)
    todo = [v for v in videos if not (OUT / f"{v['id']}.npy").exists()]
    print(f"{len(videos) - len(todo)} already done, {len(todo)} to do", flush=True)

    failed = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(extract_grid, v): v["id"] for v in todo}
        for done, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                failed += 1
                print(f"failed {jobs[job]}: {job.exception()}")
            if done % 20 == 0 or done == len(todo):
                print(f"{done}/{len(todo)} done, {failed} failed", flush=True)