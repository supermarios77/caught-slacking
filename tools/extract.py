import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from slacking.features import NAMES, download, frame_features, read_frames
from slacking.metric import DATA

CACHE = Path("../cache_2fps")
WORKERS = 6


def extract(video):
    """Save one video's features to cache/<id>.npy"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "video"
        download(video["video_url"], path)
        frames = read_frames(path)

    if len(frames):
        features = frame_features(frames)
    else:
        features = np.empty((0, len(NAMES)), np.float32)

    partial = CACHE / f"{video['id']}.part.npy"
    np.save(partial, features)
    partial.rename(CACHE / f"{video['id']}.npy")


if __name__ == "__main__":
    videos = json.loads(DATA.read_text())
    if len(sys.argv) > 1:
        videos = videos[: int(sys.argv[1])]

    CACHE.mkdir(exist_ok=True)
    todo = [v for v in videos if not (CACHE / f"{v['id']}.npy").exists()]
    print(f"{len(videos) - len(todo)} already cached, {len(todo)} to do")

    failed = []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(extract, v): v["id"] for v in todo}
        for done, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                failed.append(jobs[job])
                print(f"failed {jobs[job]}: {job.exception()}")
            if done % 20 == 0 or done == len(todo):
                print(f"{done}/{len(todo)} done, {len(failed)} failed")
