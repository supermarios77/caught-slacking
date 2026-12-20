import json
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image

import numpy as np

from metric import DATA

FPS = 1
WIDTH, HEIGHT = 160, 90
BIG_WIDTH, BIG_HEIGHT = 448, 552  # the size the box gives us
NAMES = ["diff_prev", "changed", "diff_med", "color", "bright", "satur", "edges", "pos"]


def download(url, path):
    cmd = [
        "curl",
        "-sSL",
        "--fail",
        "--retry",
        "3",
        "--max-time",
        "600",
        "-o",
        str(path),
        url,
    ]
    subprocess.run(cmd, check=True)


def read_frames(path):
    """Decode a video into an array of shape (frames, BIG_HEIGHT, BIG_WIDTH, 3)."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"fps={FPS}, scale={BIG_WIDTH}:{BIG_HEIGHT}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, BIG_HEIGHT, BIG_WIDTH, 3)


def shrink(frames):
    """Big frames down to the small size the features are measured on."""
    if len(frames) == 0:
        return np.empty((0, HEIGHT, WIDTH, 3), np.uint8)
    return np.stack(
        [
            np.asarray(Image.fromarray(f).resize((WIDTH, HEIGHT), Image.BOX))
            for f in frames
        ]
    )


def color_histogram(frame):
    """Share of pixels in each of 64 coarse colors."""
    levels = frame // 64
    index = levels[..., 0] * 16 + levels[..., 1] * 4 + levels[..., 2]
    return np.bincount(index.ravel(), minlength=64) / index.size


def frame_features(frames):
    """One row of numbers per frame."""
    rgb = frames.astype(np.float32) / 255
    gray = rgb.mean(axis=3)
    change = np.abs(np.diff(gray, axis=0, prepend=gray[:1]))
    usual_screen = np.median(gray, axis=0)
    hists = np.array([color_histogram(f) for f in frames])
    usual_colors = hists.mean(axis=0)

    columns = [
        change.mean(axis=(1, 2)),
        (change > 0.1).mean(axis=(1, 2)),
        np.abs(gray - usual_screen).mean(axis=(1, 2)),
        np.abs(hists - usual_colors).sum(axis=1) / 2,
        gray.mean(axis=(1, 2)),
        (rgb.max(axis=3) - rgb.min(axis=3)).mean(axis=(1, 2)),
        np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2)),
        np.linspace(0, 1, len(frames)),
    ]
    return np.stack(columns, axis=1).astype(np.float32)


if __name__ == "__main__":
    wanted = sys.argv[1] if len(sys.argv) > 1 else "ecce31b4"
    videos = json.loads(DATA.read_text())
    video = next(v for v in videos if v["id"] == wanted)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "video"
        download(video["video_url"], path)
        features = frame_features(shrink(read_frames(path)))

    print("true segments:", video["segments"])
    print("shape:", features.shape)
    print("time  " + " ".join(f"{n:>9}" for n in NAMES))
    for i, row in enumerate(features):
        t = i / FPS
        slack = any(start <= t < end for start, end in video["segments"])
        values = " ".join(f"{x:9.3f}" for x in row)
        print(f"{t:5.1f} {values} {'<- slack' if slack else ''}")
