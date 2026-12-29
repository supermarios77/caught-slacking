# caught slacking

average of 2 small BiGRU networks that finds the slacking seconds in a coding timelapse, using screen movement and CLIP embeddings from 1 fps frames. every second gets a slacking chance from 0 to 1, and anything above the cutoff becomes a `start,end` mark.

## results

* 5-fold out-of-fold F1, split by person: `0.625`
* fold scores: `0.576`, `0.801`, `0.467`, `0.594`, `0.596`
* one network on its own: `0.622`
* baseline freeze rule: `0.609`
* cutoff: `0.35`, picked on out-of-fold predictions

## repo files

```text
.
├── predict.py              # reads test/ next to it and writes predictions.csv
├── pipeline/
│   ├── screens.py          # measures movement in every frame
│   ├── features.py         # the 32 movement features
│   ├── build.py            # builds those features for every training video
│   ├── clip_features.py    # squeezes CLIP down to 80 numbers
│   ├── network.py          # the BiGRU, training and prediction
│   ├── score.py            # F1 over seconds
│   ├── validate.py         # 5-fold CV and cutoffs
│   └── train_final.py      # trains on everyone, saves the model
├── baseline/               # first version, a rule that marks long freezes
├── model/                  # networks.pt + clip_pca.npz
└── journal.md              # what i tried and what didn't work

```

## how it works

* `screens.py` compares each frame with the one before it and keeps a tiny 32x18 thumbnail
* `features.py` turns that into 32 features per second, like how long the screen has been frozen, how long until it moves again, and how often the same screen comes back
* `clip_features.py` uses PCA to keep 40 numbers for what's on screen and 40 for how it differs from the rest of the video
* `network.py` reads all 112 numbers per second forwards and backwards through the video, trained on how much of each second is marked as slacking
* `validate.py` keeps each person in a single fold, so the model is never scored on someone it trained on
* `predict.py` loads `model/`, averages both networks, and outputs `predictions.csv` (`id,start,end`)

## running it

```bash
python3 predict.py

```

training (needs `train.json`, `embeddings.npz` and the `frames448_*.zip` files in `data/`):

```bash
python3 -m pipeline.screens
python3 -m pipeline.build
python3 -m pipeline.clip_features
python3 -m pipeline.validate
python3 -m pipeline.train_final

```

## runtime stuff

* runs offline on CPU with the trained model in `model/`, about 21 seconds for 370 videos (21,600 frames) on a 12-thread Mac
* a video with no frames or a broken image gets no marks instead of crashing the run
* trained on Python 3.11 with `numpy`, `pillow`, `torch`, and `scikit-learn`. `predict.py` doesn't need `scikit-learn`
