import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import open_clip
import torch

from slacking.features import FPS, download
from slacking.metric import DATA

SIZE = 224
BATCH = 256
SHARD = 50
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    model = open_clip.create_model("ViT-B-32-quickgelu", pretrained="openai")
    return model.eval().to(DEVICE)


def read_frames(path):
    """Decode at FPS, fitting the whole screen into a square with black bars."""
    filters = (
        f"fps={FPS},"
        f"scale={SIZE}:{SIZE}:force_original_aspect_ratio=decrease,"
        f"pad={SIZE}:{SIZE}:(ow-iw)/2:(oh-ih)/2"
    )
    hardware = ["-hwaccel", "cuda"] if DEVICE == "cuda" else []
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        *hardware,
        "-i",
        str(path),
        "-vf",
        filters,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, SIZE, SIZE, 3)


def fetch(video):
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "video"
            download(video["video_url"], path)
            return video["id"], read_frames(path)
    except Exception as error:
        print(f"failed {video['id']}: {error}")
        return video["id"], None


@torch.inference_mode()
def embed(model, frames):
    """One 512-number vector per frame."""
    mean = torch.tensor(MEAN, device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=DEVICE).view(1, 3, 1, 1)
    vectors = [np.empty((0, 512), np.float16)]
    for i in range(0, len(frames), BATCH):
        batch = torch.from_numpy(frames[i : i + BATCH].copy()).to(DEVICE)
        batch = batch.permute(0, 3, 1, 2).float() / 255
        output = model.encode_image((batch - mean) / std)
        vectors.append(output.cpu().numpy().astype(np.float16))
    return np.concatenate(vectors)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    videos = json.loads(DATA.read_text())
    if len(sys.argv) > 2:
        videos = videos[: int(sys.argv[2])]

    shards = list(out.glob("shard*.npz"))
    done = {name for shard in shards for name in np.load(shard).files}
    todo = [v for v in videos if v["id"] not in done]
    print(f"{len(done)} already done, {len(todo)} to do, on {DEVICE}")

    model = load_model()
    began = time.time()
    count = 0
    for start in range(0, len(todo), SHARD):
        results = {}
        with ThreadPoolExecutor(4) as pool:
            for video_id, frames in pool.map(fetch, todo[start : start + SHARD]):
                count += 1
                if frames is not None:
                    results[video_id] = embed(model, frames)
                size = 0 if frames is None else len(frames)
                minutes = (time.time() - began) / 60
                left = minutes / count * (len(todo) - count)
                print(
                    f"{count}/{len(todo)} {video_id}: {size} frames, "
                    f"{minutes:.1f} min so far, about {left:.0f} min left",
                    flush=True,
                )
        partial = out / "partial.npz"
        np.savez(partial, **results)
        partial.rename(out / f"shard{len(shards) + start // SHARD:03d}.npz")
        print(f"saved {len(results)} videos", flush=True)
