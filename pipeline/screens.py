import io
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

def describe_video(images):
    numbers = []
    thumbs = []
    before = None
    for image in images:
        grey = image.convert("L")
        now = np.asarray(grey, np.int16)
        edge = now.shape[0] // 9
        if before is None:
            whole = middle = 1.0
        else:
            moved = np.abs(now - before) > 12
            whole = moved.mean()
            middle = moved[edge:-edge].mean()
        numbers.append([whole, middle, now.mean(), now.std()])
        thumbs.append(np.asarray(grey.resize((32, 18), Image.BOX)))
        before = now
    return np.array(numbers, np.float32), np.array(thumbs)


def process_zip(path):
    results = {}
    with zipfile.ZipFile(path) as z:
        names = defaultdict(list)
        for name in sorted(z.namelist()):
            if name.endswith(".jpg"):
                names[name.split("/")[-2]].append(name)
        for video_id, files in names.items():
            images = (Image.open(io.BytesIO(z.read(f))) for f in files)
            numbers, thumbs = describe_video(images)
            results[f"{video_id}_numbers"] = numbers
            results[f"{video_id}_thumbs"] = thumbs
        return results

if __name__ == "__main__":
    zips = sorted(Path("data").glob("frames448_*.zip"))
    assert zips, "No frame zips found in data/"
    screens = {}

    with ProcessPoolExecutor(8) as pool:
        for results in pool.map(process_zip, zips):
            screens.update(results)
            print(len(screens) // 2, "videos done")

    np.savez("data/screens.npz", **screens)