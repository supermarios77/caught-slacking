"""Columns built from the competition's CLIP embeddings (one row per second)."""

from pathlib import Path

import numpy as np

from slacking.context import rolling_mean
from slacking.features import FPS

PROMPT_SCALE = 10  # CLIP's own logit scale
LAGS = (1, 2, 3, 5, 10, 30, 60)  # seconds
CHANGE_PCA = 16
CHANGE_WEIGHT = 0.25  # share of the final probability from the change models


def load_assets(models):
    models = Path(models)
    return (
        np.load(models / "text.npy"),
        np.load(models / "pca_mu.npy"),
        np.load(models / "pca_w.npy"),
    )


def clip_table(emb, n_rows, assets):
    """142 columns per row: 32 PCA + 5 s mean, then 26 prompt scores + 5 s mean + video mean."""
    text, mean, basis = assets
    if len(emb) == 0:
        return np.full((n_rows, 2 * len(basis.T) + 3 * len(text)), np.nan, np.float32)

    emb = emb.astype(np.float32)
    # the row's middle second, clipped in case the counts differ by one
    second = np.minimum(((np.arange(n_rows) + 0.5) / FPS).astype(int), len(emb) - 1)

    pca = ((emb - mean) @ basis)[second]
    scores = emb @ text.T * PROMPT_SCALE
    scores = (scores - scores.mean(axis=1, keepdims=True))[second]
    return np.hstack(
        [
            pca,
            rolling_mean(pca, 5),
            scores,
            rolling_mean(scores, 5),
            np.tile(scores.mean(axis=0), (n_rows, 1)),
        ]
    ).astype(np.float32)

def change_table(emb, n_rows, assets):
    """30 columns per row: similarity to seconds before and after, then 16 PCA."""
    _, mean, basis = assets
    if len(emb) == 0:
        return np.full((n_rows, 2 * len(LAGS) + CHANGE_PCA), np.nan, np.float32)

    emb = emb.astype(np.float32)
    columns = []
    for lag in LAGS:
        # column 0 looks back, column 1 looks ahead, 1 where there is nothing
        similar = np.ones((len(emb), 2), np.float32)
        if lag < len(emb):
            cosine = (emb[:-lag] * emb[lag:]).sum(axis=1)
            similar[lag:, 0] = cosine
            similar[:-lag, 1] = cosine
        columns.append(similar)

    second = np.minimum(((np.arange(n_rows) + 0.5) / FPS).astype(int), len(emb) - 1)
    pca = (emb - mean) @ basis[:, :CHANGE_PCA]
    return np.hstack([*columns, pca])[second].astype(np.float32)