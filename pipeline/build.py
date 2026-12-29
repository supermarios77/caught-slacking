from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pipeline.features import movement_features

def build(job):
    video_id, numbers, thumbs = job
    return video_id, movement_features(numbers, thumbs)

if __name__ == "__main__":
    screens = np.load("data/screens.npz")
    ids = [key.removesuffix("_numbers") for key in screens if key.endswith("_numbers")]
    jobs = ((i, screens[f"{i}_numbers"], screens[f"{i}_thumbs"]) for i in ids)

    with ProcessPoolExecutor(8) as pool:
        movement = dict(pool.map(build, jobs, chunksize=50))

    for video_id, table in movement.items():
        assert table.shape[1] == 32, video_id
        assert np.isfinite(table).all(), video_id

    np.savez("data/movement.npz", **movement)
    print(f"Saved 32 features for {len(movement)} videos")