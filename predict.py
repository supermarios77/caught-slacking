import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pipeline.clip_features import PCA_FILE, compress
from pipeline.features import find_freezes, movement_features
from pipeline.network import SlackNet, predict_network
from pipeline.old_model import load_old_model, old_guess
from pipeline.screens import describe_video

HERE = Path(__file__).parent
TEST = HERE / "test"
OLD_SHARE = 0.5
CUTOFF = 0.30
tools = {}


def load_tools():
    torch.set_num_threads(1)
    saved = torch.load(HERE / "model/networks.pt", map_location="cpu")
    mean, std = saved["mean"].numpy(), saved["std"].numpy()
    trained = []
    for weights in saved["networks"]:
        net = SlackNet(len(mean))
        net.load_state_dict(weights)
        net.eval()
        trained.append((net, mean, std))

    tools["trained"] = trained
    tools["old"] = load_old_model(HERE / "slacking/models")
    tools["pca"] = dict(np.load(HERE / PCA_FILE))
    tools["embeddings"] = np.load(TEST / "embeddings.npz")


def predict_video(row):
    video_id, duration = row["id"], float(row["duration"])
    try:
        folder = TEST / "frames" / video_id
        files = sorted(folder.glob("*.jpg"))
        vectors = tools["embeddings"][video_id]
        numbers, thumbs = describe_video(Image.open(path) for path in files)
        movement = movement_features(numbers, thumbs)
        clip = compress(vectors, tools["pca"], len(movement))
        table = np.concatenate([movement, clip], axis=1)

        new = np.mean([predict_network(t, table) for t in tools["trained"]], axis=0)
        old = old_guess(tools["old"], folder, vectors)
        guess = OLD_SHARE * old + (1 - OLD_SHARE) * new
        runs = find_freezes(guess > CUTOFF)
        marks = [[s, min(e, duration)] for s, e in runs if s < duration]
    except Exception as error:
        print(f"Skipped {video_id}: {error!r}")
        marks = []
    return video_id, marks


if __name__ == "__main__":
    with open(TEST / "videos.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    load_tools()  # stop here with an error if the model or embeddings are missing
    # LightGBM can hang in forked processes, so start fresh ones
    with ProcessPoolExecutor(8, get_context("spawn"), load_tools) as pool:
        results = list(pool.map(predict_video, rows))

    with open(HERE / "predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "start", "end"])
        for video_id, marks in results:
            for start, end in marks:
                writer.writerow([video_id, start, end])

    print(f"Wrote {sum(len(marks) for _, marks in results)} marks for {len(rows)} videos")