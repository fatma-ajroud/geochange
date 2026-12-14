<div align="center">

# GeoChange

**Finding new buildings in satellite photos**

<sub>CS495 Deep Learning final project, Fall 2026</sub>

<br>

![Python 3.10](https://img.shields.io/badge/python-3.10-2f7f93?style=flat-square)
![Data: SpaceNet 7](https://img.shields.io/badge/data-SpaceNet%207-e8803a?style=flat-square)
![Licence: MIT](https://img.shields.io/badge/licence-MIT-555b66?style=flat-square)

<br>

<img src="reports/figures/portal_hero.gif" alt="A satellite photo of a desert town in the United Arab Emirates, swiped from January 2018 to January 2020: many new buildings appear" width="760">

</div>

<br>

Building maps help estimate where people live, and satellite photos can keep those maps up to date.
GeoChange takes two photos of the same place, a few months apart, and marks every pixel where a new
building appeared. It trains two networks on SpaceNet 7, a Siamese U-Net and a version with one
Transformer layer, scores them once on eight areas they never saw, and shows the results in a web
portal.

<div align="center">
<table>
<tr>
<td align="center"><b>54</b><br><sub>usable areas<br>38 train, 8 validation, 8 test</sub></td>
<td align="center"><b>4.9 %</b><br><sub>test F1<br>image difference</sub></td>
<td align="center"><b>25.5 %</b><br><sub>test F1<br>Siamese U-Net</sub></td>
<td align="center"><b>29.6 %</b><br><sub>test F1<br>hybrid</sub></td>
</tr>
</table>
</div>

F1 is counted on pixels. The hybrid's lead over the Siamese U-Net comes from a single area (see
[Results](#results)).

## The task

Given two photos of one place, flag every pixel that holds a new building. The data are the 60
labelled areas of SpaceNet 7, about 4 km × 4 km each, with one image per month and a pixel of about
4 m. New buildings are a very small share of the pixels, so the scores use F1 on those pixels and
not accuracy.

<p align="center">
  <img src="reports/figures/portal_task.png" alt="The earlier photo, the later photo, and the later photo with the real new buildings and the flags of the hybrid network painted on it" width="860">
</p>

Left to right: the earlier photo, the later photo, and the later photo with the labels and the
hybrid network's flags painted on it. Orange marks real new buildings that the network missed, white
those it found, and teal flags where there is no new building.

## How it works

| Model | Idea |
|---|---|
| **B1**, image difference | The baseline. It measures how much each pixel changed between the two photos and flags the pixels above a cut-off, with or without a brightness correction. |
| **B3**, Siamese U-&#8288;Net | One encoder with shared weights reads both photos. A U-Net decoder turns what differs between them into a score for each pixel. |
| **Hybrid** | B3 plus one Transformer layer on the deepest features, so that every position can be compared with the same place at the other date and with the rest of the patch. |

Both networks are trained from scratch with a focal plus Dice loss, and keep the epoch that scores
best on the validation areas. Every choice, and how well it is supported, is listed in
[`docs/docs/methodology.md`](docs/docs/methodology.md).

## Results

A pixel counts as new building when its score reaches a cut-off that was fixed on the validation
areas. F1 is the balance of precision and recall over all pixels, in %.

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
run per network, the results do not show that one network is better.

These are pixel scores: they are not comparable with the official SpaceNet 7 score. Scores per area
are in `reports/<name>/<name>_areas.csv` (validation) and `reports/<name>/<name>_test_areas.csv`
(test).

<details>
<summary><b>Validation areas</b></summary>

<br>

The cut-off and the epoch were chosen on these areas, so the scores are slightly optimistic.

| Model | Epochs | F1 (%) |
|---|---|---|
| B1, image difference | none | 5.5 |
| B1, with brightness correction | none | 7.3 |
| B3, Siamese U-Net | 20 | 30.5 |
| Hybrid | 20 | 31.4 |
| B3, Siamese U-Net | 60 | 33.4 |
| Hybrid | 60 | 33.5 |

</details>

## Web portal

The folder `portal/` holds a static website for the demo. The landing page presents the task with a
before and after photo of one area. Below it are a map of the 16 areas, an explorer where you choose
the area, the network, the period and the layers, and the test scores with their limits.

<p align="center">
  <img src="reports/figures/portal_map.png" alt="A dotted world map with a pin on each of the 16 areas" width="860">
</p>

<p align="center">
  <img src="reports/figures/portal_explorer.png" alt="The explorer: the area of a town with real new buildings and the flags of the hybrid network painted on it, four counts and a chart of the new area over time" width="860">
</p>

The page reads the files in `portal/data`, which `python -m geochange.portal` makes from `demo/` and
checks against `demo/pairs.csv`. To open it:

```
python -m geochange.portal
python -m http.server 8000 --directory portal
```

Then open http://localhost:8000 in a browser. `portal/README.md` describes the folders and how to
rebuild the page. The photos are from Planet Labs via SpaceNet 7 (CC BY-SA 4.0).

## Getting started

```
conda env create -f environment.yml
conda activate geochange
```

After the dependency list changes: `conda env update -f environment.yml --prune`. The steps below
run from the project root with the environment active.

<details>
<summary><b>Data</b></summary>

<br>

The SpaceNet 7 (MUDS) training archive `SN7_buildings_train.tar.gz` goes into `data/raw/` and is
never modified. Data licence: CC BY-SA 4.0. The `data/` folder is not tracked by Git, except the
small result tables in `data/processed/`.

Reference: Van Etten et al., *The Multi-Temporal Urban Development SpaceNet Dataset*, CVPR 2021.

54 areas are usable. Whole areas, not image patches, go to one set: 38 areas for training, 8 for
validation and 8 for testing (random seed 495).

</details>

<details>
<summary><b>Run the data pipeline</b></summary>

<br>

Run in this order:

| Command | What it does | Output |
|---|---|---|
| `python -m geochange.dataset summary` | One row per area: dropout months, usable pairs, usable yes/no | `data/processed/sn7_summary.csv` |
| `python -m geochange.dataset months` | Valid (1) or invalid (0) for every month of the usable areas | `data/processed/sn7_valid_months.csv` |
| `python -m geochange.dataset split` | Train / validation / test split, neighbouring tiles kept together, seed 495 | `data/processed/sn7_split.csv` |
| `python -m geochange.dataset unpack` | Images of valid months and all cloud masks, from the archive | `data/interim/images/` |
| `python -m geochange.dataset changes` | The change mask of every pair of months | `data/processed/changes/` |

The `summary` command reads the unpacked labels in `data/interim/labels/`. Use `--help` on any
command to see its options.

</details>

<details>
<summary><b>Training and scoring</b></summary>

<br>

Training was done on a GPU (Kaggle); the weights are not tracked by Git. Each run keeps its weights
in `models/<name>/` and its tables and figures in `reports/<name>/`. The two runs reported above are
`b3_e60` and `h1_e60`.

| Command | What it does |
|---|---|
| `python -m geochange.baselines` | B1, image difference, scored on the validation areas; freezes its cut-offs |
| `python -m geochange.modeling.train --epochs 60 --out-dir models/b3_e60` | Trains the Siamese U-Net and keeps the best epoch (the hybrid adds `--transformer-layers 1`) |
| `python -m geochange.modeling.report --name b3_e60` | Validation tables and curves of a run, and its cut-off frozen on the validation areas |
| `python -m geochange.final_test network --name b3_e60` | Scores the test areas once, at the frozen cut-off; refuses a second scoring |

</details>

<details>
<summary><b>Demo data</b></summary>

<br>

The demo shows, for each of the 16 areas not used in training, the new buildings found by each
network between months, and the new area added over time. One command makes all the tables and
masks it needs. It needs the weights in `models/b3_e60/` and `models/h1_e60/`, the frozen cut-offs
in `reports/`, and the unpacked images and change masks:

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
ground, not 4.777 m. The files only show what the frozen networks found; nothing in them is chosen
on the test areas.

</details>

<details>
<summary><b>Tests and code quality</b></summary>

<br>

```
python -m pytest tests
ruff check
ruff format
```

</details>

<details>
<summary><b>Project organization</b></summary>

<br>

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
├── portal             <- Static web portal for the demo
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
    ├── portal.py      <- The files that the web portal reads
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

</details>

---

<div align="center">
<sub>Imagery: Planet Labs via SpaceNet 7 (CC BY-SA 4.0). Project structure from the
<a href="https://cookiecutter-data-science.drivendata.org/">Cookiecutter Data Science</a> template.</sub>
</div>
