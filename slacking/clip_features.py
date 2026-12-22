"""Columns built from the competition's CLIP embeddings (one row per second)."""

from pathlib import Path

import numpy as np

from slacking.context import rolling_mean
from slacking.features import FPS

PROMPT_SCALE = 10  # CLIP's own logit scale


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