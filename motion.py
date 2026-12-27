import io
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ZIPS = sorted(Path("data").glob("frames448_*.zip"))

def change_amount(before, after):
    return (np.abs(after - before) > 12).mean()

def video_changes(frames):
    changes = [1.0]
    for before, after in zip(frames, frames[1:]):
        changes.append(change_amount(before, after))
    return np.array(changes)

def process_zip(path):
    results = {}
    with zipfile.ZipFile(path) as z:
        names = defaultdict(list)
        for name in sorted(z.namelist()):
            if name.endswith(".jpg"):
             names[name.split("/")[-2]].append(name)
        for video_id, files in names.items():
            frames = [
                np.asarray(Image.open(io.BytesIO(z.read(f))).convert("L"), np.int16)
                for f in files
            ]
            results[video_id] = video_changes(frames)
    return results

if __name__ == "__main__":
    assert ZIPS, "No frame zips found in /data"
    changes = {}
    with ProcessPoolExecutor(6) as pool:
        for results in pool.map(process_zip, ZIPS):
            changes.update(results)
            print(len(changes), "videos done")
    np.savez("data/changes.npz", **changes)