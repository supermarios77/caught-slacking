import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image
import numpy as np

from slacking.metric import DATA

FPS = 2
WIDTH, HEIGHT = 160, 90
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
    """Decode a video into an array of shape (frames, HEIGHT, WIDTH, 3)."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"fps={FPS}, scale={WIDTH}:{HEIGHT}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)

def make_box_frames(path, frame_dir):
    """Write a video as the box's test frames: 1 a second, 448 px wide."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        "fps=1,scale=448:-2",
        "-start_number",
        "0",
        "-q:v",
        "3",
        str(Path(frame_dir) / "%06d.jpg"),
    ]
    subprocess.run(cmd, check=True)

def box_features(frame_dir):
    """One row of features per box-style JPEG, the same for training and predicting."""
    files = sorted(Path(frame_dir).glob("*.jpg"))
    if not files:
        return np.empty((0, len(NAMES)), np.float32)
    frames = np.stack(
        [
            np.asarray(Image.open(f).convert("RGB").resize((WIDTH, HEIGHT), Image.BOX))
            for f in files
        ]
    )
    return frame_features(frames)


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
        features = frame_features(read_frames(path))

    print("true segments:", video["segments"])
    print("shape:", features.shape)
    print("time  " + " ".join(f"{n:>9}" for n in NAMES))
    for i, row in enumerate(features):
        t = i / FPS
        slack = any(start <= t < end for start, end in video["segments"])
        values = " ".join(f"{x:9.3f}" for x in row)
        print(f"{t:5.1f} {values} {'<- slack' if slack else ''}")
