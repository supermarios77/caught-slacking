import lightgbm as lgb
import numpy as np

from slacking.clip_features import CHANGE_WEIGHT, change_table, clip_table, load_assets
from slacking.context import STILL_COL, add_context
from slacking.features import FPS, box_features
from slacking.network import WEIGHT, load_network, network_prob


def load_old_model(folder):
    def trees(name):
        return [lgb.Booster(model_file=str(p)) for p in sorted(folder.glob(f"{name}*.txt"))]

    return {
        "all": trees("fold"),
        "moving": trees("moving"),
        "change": trees("change"),
        "network": load_network(folder / "net.pt"),
        "assets": load_assets(folder),
    }


def average(models, table):
    return np.mean([m.predict(table, num_threads=1) for m in models], axis=0)


def old_guess(old, frame_dir, vectors):
    # the old model reads two rows per second
    table = add_context(np.repeat(box_features(frame_dir), FPS, axis=0))
    guess = average(old["all"], table)

    moving = table[:, STILL_COL] == 0
    if moving.any():
        clip = clip_table(vectors, len(table), old["assets"])
        guess[moving] = average(old["moving"], np.hstack([table[moving], clip[moving]]))

    change = average(old["change"], change_table(vectors, len(table), old["assets"]))
    guess = (1 - CHANGE_WEIGHT) * guess + CHANGE_WEIGHT * change
    network = network_prob(old["network"], table, vectors)
    guess = (1 - WEIGHT) * guess + WEIGHT * network
    return guess.reshape(-1, FPS).mean(axis=1)
