"""One-off: build the small files the CLIP features need, into models/.

text.npy      26 prompt vectors from the same CLIP the box uses (laion2b_s34b_b79k)
pca_mu.npy    mean of the official train embeddings
pca_w.npy     their top 32 directions (512 x 32)

Needs open_clip_torch, which predict.py does not: it only loads these files.
"""

import json
from pathlib import Path

import numpy as np

from slacking.metric import DATA

MODELS = Path("models")
EMBEDDINGS = Path("train/embeddings.npz")
PROMPTS = [
    "a YouTube video", "a video streaming website", "a social media feed",
    "an Instagram page", "a Twitter feed", "a Reddit page", "a video game",
    "a chat app", "a Discord server", "a music player", "a news website",
    "an online shop", "a movie", "an anime episode", "a code editor",
    "a terminal", "a spreadsheet", "a text document", "a presentation slide",
    "a web search page", "an email inbox", "a design tool", "a PDF document",
    "a desktop with no windows", "a lock screen", "a browser with many tabs",
]


def text_matrix():
    import open_clip
    import torch

    model = open_clip.create_model("ViT-B-32", pretrained="laion2b_s34b_b79k").eval()
    tokens = open_clip.get_tokenizer("ViT-B-32")([f"a screenshot of {p}" for p in PROMPTS])
    with torch.no_grad():
        text = model.encode_text(tokens)
        text = text / text.norm(dim=-1, keepdim=True)
    return text.numpy().astype(np.float32)


def pca_basis(k=32, sample=200_000):
    emb = np.load(EMBEDDINGS)
    ids = [v["id"] for v in json.loads(DATA.read_text())]
    seconds = np.vstack([emb[i].astype(np.float32) for i in ids if len(emb[i])])
    pick = np.random.default_rng(0).choice(len(seconds), sample, replace=False)
    seconds = seconds[pick]
    mean = seconds.mean(axis=0)
    _, _, directions = np.linalg.svd(seconds - mean, full_matrices=False)
    return mean, directions[:k].T.astype(np.float32)


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    np.save(MODELS / "text.npy", text_matrix())
    mean, basis = pca_basis()
    np.save(MODELS / "pca_mu.npy", mean)
    np.save(MODELS / "pca_w.npy", basis)
    print("saved text.npy", (len(PROMPTS), 512), "pca", basis.shape)