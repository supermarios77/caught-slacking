import numpy as np

PCA_FILE = "model/clip_pca.npz"

def compress(vectors, pca, seconds):
    if len(vectors) == 0:
        return np.zeros((seconds, 80), dtype=np.float32)

    vectors = vectors.astype(np.float32)
    unusual = vectors - vectors.mean(axis=0)
    screen_40 = (vectors - pca["screen_mean"]) @ pca["screen_directions"].T
    unusual_40 = (unusual - pca["unusual_mean"]) @ pca["unusual_directions"].T
    table = np.concatenate([screen_40, unusual_40], axis=1)

    rows = np.minimum(np.arange(seconds), len(table) - 1)
    return table[rows].astype(np.float32)


if __name__ == "__main__":
    from pathlib import Path

    from sklearn.decomposition import PCA

    movement = np.load("data/movement.npz")
    embeddings = np.load("data/embeddings.npz")
    vectors = {i: embeddings[i].astype(np.float32) for i in movement}

    rng = np.random.default_rng(0)
    screens, unusual = [], []
    for v in vectors.values():
        if len(v) > 0:
            screens.append(v[rng.random(len(v)) < 0.15])
            unusual.append((v - v.mean(axis=0))[::7])
    screen_pca = PCA(40, random_state=0).fit(np.concatenate(screens))
    unusual_pca = PCA(40, random_state=0).fit(np.concatenate(unusual))

    pca = {
        "screen_mean": screen_pca.mean_,
        "screen_directions": screen_pca.components_,
        "unusual_mean": unusual_pca.mean_,
        "unusual_directions": unusual_pca.components_,
    }
    Path("model").mkdir(exist_ok=True)
    np.savez(PCA_FILE, **pca)

    clip = {i: compress(v, pca, len(movement[i])) for i, v in vectors.items()}
    for video_id, table in clip.items():
        assert table.shape == (len(movement[video_id]), 80), video_id
        assert np.isfinite(table).all(), video_id
    np.savez("data/clip.npz", **clip)
    print(f"Saved 80 CLIP numbers for {len(clip)} videos")