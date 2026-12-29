import numpy as np
import torch

from pipeline.network import train_network
from pipeline.score import f1_score
from pipeline.validate import CUTOFFS, SEEDS, load_tables, load_videos, marked_part, to_marks

if __name__ == "__main__":
    videos = load_videos()
    marks = {video["id"]: video["segments"] for video in videos}
    durations = {video["id"]: video["duration"] for video in videos}

    guesses = np.load("data/oof.npz")
    guesses = {i: guesses[i] for i in guesses}

    def score(cutoff):
        pred = {i: to_marks(g, cutoff, durations[i]) for i, g in guesses.items()}
        return f1_score(marks, pred)

    cutoff = float(max(CUTOFFS, key=score))
    print(f"Cutoff {cutoff:.2f}")

    tables = load_tables()
    marked = {i: marked_part(marks[i], len(t)) for i, t in tables.items()}
    networks = []
    for seed in SEEDS:
        net, mean, std = train_network(tables, marked, seed)
        networks.append(net.state_dict())
        print(f"Network {seed + 1} trained on {len(tables)} videos", flush=True)

    torch.save(
        {
            "networks": networks,
            "mean": torch.tensor(mean),
            "std": torch.tensor(std),
            "cutoff": cutoff,
        },
        "model/networks.pt",
    )
    print("Saved model/networks.pt")