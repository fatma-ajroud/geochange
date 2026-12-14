# GeoChange

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Detecting newly built areas in monthly satellite images (SpaceNet 7) with a Siamese CNN-Transformer.
CS495 Deep Learning final project, Fall 2026.

The task: given two images of the same place a few months apart, mark every pixel where a new
building appeared. The data are the 60 labelled areas of SpaceNet 7, about 4 km × 4 km each, with
one image per month and a pixel of about 4 m.

## Status

- [x] Data check on all 60 SpaceNet 7 training areas: 54 are usable
- [x] Valid months per area (label-dropout rule) and a train / validation / test split of the areas
- [x] Unpacking of images and cloud masks
- [x] Change masks, patches and data loader
- [x] Baselines: image difference (B1) and Siamese U-Net (B3)
- [x] Hybrid CNN-Transformer (one Transformer layer on the deepest features) and ablations
- [x] Evaluation on the test areas, scored once
- [x] Prediction of a pair of images and the tables behind the demo (`geochange.demo`)
- [x] Web portal for the demo (`portal/`)
- [ ] Automatic report
- [ ] Building-level score (the scores below are per pixel)

## Setup

```
conda env create -f environment.yml
conda activate geochange
```

After the dependency list changes: `conda env update -f environment.yml --prune`.

## Data

The SpaceNet 7 (MUDS) training archive `SN7_buildings_train.tar.gz` goes into `data/raw/` and is
never modified. Data licence: CC BY-SA 4.0. The `data/` folder is not tracked by Git, except the
small result tables in `data/processed/`.

Reference: Van Etten et al., *The Multi-Temporal Urban Development SpaceNet Dataset*, CVPR 2021.

54 areas are usable. Whole areas, not image patches, go to one set: 38 areas for training, 8 for
validation and 8 for testing (random seed 495). The choices behind these numbers, and how well
each is supported, are listed in [`docs/docs/methodology.md`](docs/docs/methodology.md).

## Run the data pipeline

Run from the project root with the environment active, in this order:

| Command | What it does | Output |
|---|---|---|
| `python -m geochange.dataset summary` | One row per area: dropout months, usable pairs, usable yes/no | `data/processed/sn7_summary.csv` |
| `python -m geochange.dataset months` | Valid (1) or invalid (0) for every month of the usable areas | `data/processed/sn7_valid_months.csv` |
| `python -m geochange.dataset split` | Train / validation / test split, neighbouring tiles kept together, seed 495 | `data/processed/sn7_split.csv` |
| `python -m geochange.dataset unpack` | Images of valid months and all cloud masks, from the archive | `data/interim/images/` |
| `python -m geochange.dataset changes` | The change mask of every pair of months | `data/processed/changes/` |

The `summary` command reads the unpacked labels in `data/interim/labels/`. Use `--help` on any
command to see its options.

## Training and scoring

Training was done on a GPU (Kaggle); the weights are not tracked by Git. Each run keeps its weights
in `models/<name>/` and its tables and figures in `reports/<name>/`.

| Command | What it does |
|---|---|
| `python -m geochange.baselines` | B1, image difference, scored on the validation areas; freezes its cut-offs |
| `python -m geochange.modeling.train --epochs 60 --out-dir models/b3_e60` | Trains the Siamese U-Net and keeps the best epoch (the hybrid adds `--transformer-layers 1`) |
| `python -m geochange.modeling.report --name b3_e60` | Validation tables and curves of a run, and its cut-off frozen on the validation areas |
| `python -m geochange.final_test network --name b3_e60` | Scores the test areas once, at the frozen cut-off; refuses a second scoring |

The two runs reported below are `b3_e60` and `h1_e60`.

## Results

F1 is the balance of precision and recall over all pixels, in %. A pixel counts as new building
when its score reaches a cut-off that was fixed on the validation areas.

**Validation areas** (the cut-off and the epoch were chosen here, so these scores are slightly
optimistic):

| Model | Epochs | F1 (%) |
|---|---|---|
| B1, image difference | none | 5.5 |
| B1, with brightness correction | none | 7.3 |
| B3, Siamese U-Net | 20 | 30.5 |
| Hybrid | 20 | 31.4 |
| B3, Siamese U-Net | 60 | 33.4 |
| Hybrid | 60 | 33.5 |

**Test areas** (8 areas, scored once):

| Model | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| B1, image difference | 3.4 | 9.0 | 4.9 | 2.5 |
| B1, with brightness correction | 4.5 | 10.2 | 6.2 | 3.2 |
| B3, Siamese U-Net (60 epochs) | 34.6 | 20.2 | 25.5 | 14.6 |
| Hybrid (60 epochs) | 32.6 | 27.2 | 29.6 | 17.4 |

Both networks score far above image differencing. The hybrid is 4.1 points above B3 on the test
areas, but the difference comes from one area, which holds 36 % of the new-building pixels of the
test set. Without it the F1 is 31.1 % for B3 and 30.2 % for the hybrid. With 8 test areas and one
run per network, the results do not show that one network is better. Scores per area are in
`reports/<name>/<name>_areas.csv` (validation) and `reports/<name>/<name>_test_areas.csv` (test).
These are pixel scores: they are not comparable with the official SpaceNet 7 score.

## Demo data

The demo shows, for each of the 16 areas not used in training, the new buildings found by each
network between months, and the new area added over time. One command makes all the tables and
masks it needs. It needs the weights in `models/b3_e60/` and `models/h1_e60/`, the frozen
cut-offs in `reports/`, and the unpacked images and change masks:

```
python -m geochange.demo
```

It takes about half an hour without a GPU. It can be stopped and started again: pairs that are
already saved are not computed again. It writes the folder `demo/`:

| File | Content |
|---|---|
| `demo/<model>/<area>/<month>_to_<month>.npz` | The predicted mask, the true mask and the ignored pixels of one pair of months |
| `demo/pairs.csv` | One row per pair and network: predicted and true area in pixels and in m², and the counts behind the scores |
| `demo/timeline.csv` | New area added step by step along one chain of 3-month pairs per area |
| `demo/areas.csv` | One row per area: set, area of one pixel in m², number of pairs |
| `demo/manifest.json` | The cut-offs and epochs the files were made with |

The area of one pixel is taken from the position of the area on Earth: the images use a map
projection that stretches distances away from the equator, so a pixel covers about 4 m on the
ground, not 4.777 m. The files only show what the frozen networks found; nothing in them is
chosen on the test areas.

## Web portal

The folder `portal/` holds a static website for the demo. The landing page presents the task with a
before and after photo of one area. Below it are a map of the 16 areas, an explorer (area, network,
period and layers) and the test scores with their limits. The page reads the files in `portal/data`,
which `python -m geochange.portal` makes from `demo/` and checks against `demo/pairs.csv`.

```
python -m geochange.portal
python -m http.server 8000 --directory portal
```

Open http://localhost:8000 in a browser. `portal/README.md` describes the folders and how to rebuild
the page.

![Landing page of the portal](reports/figures/portal_landing.jpg)

![Explorer of the portal, hybrid network on one area](reports/figures/portal_explorer.jpg)

In the explorer, orange marks real new buildings that the network missed, white those it found, and
teal the flags that are not real buildings.
The photos in the screenshots are from Planet Labs via SpaceNet 7 (CC BY-SA 4.0).

## Tests and code quality

```
python -m pytest tests
ruff check
ruff format
```

## Project organization

```
├── LICENSE
├── Makefile           <- Convenience commands (`make test`, `make lint`)
├── README.md
├── data
│   ├── external       <- Data from third party sources
│   ├── interim        <- Unpacked labels and images
│   ├── processed      <- Small result tables used for modelling (tracked by Git)
│   └── raw            <- The original, immutable SpaceNet 7 archive
├── demo               <- Predictions and tables for the demo (made by `geochange.demo`)
├── docs               <- mkdocs project; `docs/docs/methodology.md` lists every choice
├── models             <- Trained weights (not tracked by Git)
├── notebooks          <- Named like `1.0-fa-initial-data-exploration`
├── portal             <- Static web portal for the demo (see Web portal)
├── pyproject.toml     <- Package metadata and ruff settings
├── references         <- Data dictionaries, manuals, papers
├── reports            <- Tables of every run; `figures/` holds report graphics
├── tests
└── geochange          <- Source code
    ├── config.py      <- Paths and settings
    ├── dataset.py     <- Commands that build the tables and unpack the images
    ├── labels.py      <- Reading labels, the label-dropout rule, per-area summary
    ├── splits.py      <- Train / validation / test split without spatial leakage
    ├── pairs.py       <- Which pairs of months become examples
    ├── masks.py       <- Change masks and ignore masks
    ├── images.py      <- Reading and scaling images
    ├── patches.py     <- Padding tiles and cutting patches
    ├── sampling.py    <- Drawing training patches
    ├── enlarge.py     <- Optional enlargement of patches
    ├── loader.py      <- Serving examples to the networks
    ├── baselines.py   <- B1, image difference, and the pixel scores shared by all models
    ├── final_test.py  <- One-time scoring of the test areas
    ├── demo.py        <- Predictions, counts and timelines for the demo
    ├── survey.py      <- How rare new buildings are
    ├── figures.py     <- Report figures
    ├── plots.py       <- Contact sheets of images with building outlines
    └── modeling
        ├── siamese_unet.py  <- B3 and the hybrid
        ├── losses.py        <- Focal plus Dice loss
        ├── augment.py       <- Flips and rotations (switched off in the final runs)
        ├── train.py         <- Training and checkpoints
        ├── report.py        <- Tables, frozen cut-off and figures of a run
        └── predict.py       <- Prediction of one pair of images
```

--------
