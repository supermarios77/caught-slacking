# Caught Slacking

Finds the seconds in a coding timelapse where the person isn't working. Two small BiGRU networks read
movement and CLIP features for every second, and their guesses are averaged.

Score on people the model hasn't seen: **F1 0.625** (5 folds split by person).

## Predict

`python predict.py` reads `test/` and writes `predictions.csv`.

## Train again

Put `train.json`, `embeddings.npz` and the `frames448_*.zip` files in `data/`, then run these in order:

| Command | What it does |
|---|---|
| `python -m pipeline.screens` | Measures movement in every frame |
| `python -m pipeline.build` | Turns that into 32 movement features |
| `python -m pipeline.clip_features` | Compresses CLIP to 80 numbers |
| `python -m pipeline.validate` | Scores the model on unseen people |
| `python -m pipeline.train_final` | Trains on everyone and saves `model/networks.pt` |

`baseline/` holds the first version, a rule that marks long freezes.
