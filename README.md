# caught slacking

5-fold LightGBM ensemble that finds the unfocused seconds in coding timelapses. each video is sampled at 2 fps, every frame becomes a few numbers about movement and colour, and the model flags the stretches that look like slacking.

## results

* 5-fold cross-validation F1: `0.6260` (split by person)
* fold scores: `0.740`, `0.727`, `0.458`, `0.593`, `0.558`
* flagging every second scores `0.0825`
* settings are picked on the same predictions they're scored on, so the F1 is a little optimistic
* CLIP helped a little when used only on moving-screen rows with text-prompt scores; a 1D CNN didn't help (see `journal.md`)

## repo files

```text
.
├── predict.py        # video list in, predicted segments out (must stay at the top)
├── train.py          # 5-fold training and settings search, saves models
├── tests.py          # quick checks for metric, segments, folds, features and CLIP columns
├── slacking/         # the library
│   ├── features.py       # decodes and measures frames
│   ├── context.py        # neighbouring and whole-video information
│   ├── clip_features.py  # CLIP PCA and text-prompt columns
│   ├── segments.py       # probabilities to [start, end] segments
│   ├── folds.py          # person-grouped folds
│   └── metric.py         # competition F1
├── tools/            # one-off scripts
│   ├── extract.py        # caches features for every training video
│   ├── clip_assets.py    # builds the small CLIP files in models/
│   └── errors.py         # lists the worst false alarms and misses
├── experiments/      # archive of ideas that didn't make it
└── models/           # fold*.txt, moving*.txt, settings.json, CLIP files
```

## how it works

* `features.py` uses `ffmpeg` to read frames at 2 fps and computes 8 numbers per frame, such as how much the screen changed
* `context.py` adds short and long window averages, frozen-screen length, whole-video averages and the difference from them
* `train.py` trains 5 models, each predicting people it never saw, then picks the smoothing, threshold and minimum length with the best F1
* `predict.py` averages the 5 models, resources moving-screen rows with the CLIP models and writes `predictions.csv`

## running it

```bash
pip install -r requirements.txt
python3 predict.py
```

`predict.py` reads `test/videos.csv`, `test/embeddings.npz` and `test/frames`, and writes `predictions.csv`.

training (needs `data/train.json` and `data/embeddings.npz`):

```bash
python3 -m tools.extract
python3 train.py
python3 -m tools.errors
```

The CLIP files in `models/` are already built. `python3 -m tools.clip_assets` rebuilds them and also needs `open_clip`.

## runtime stuff

* runs on CPU, made for Python 3.12
* prediction needs no internet
* `tools.extract` needs `ffmpeg` and `curl` installed, and internet access to download the videos
* on macOS, LightGBM also needs `libomp` (`brew install libomp`)