# GeoChange

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Detecting newly built areas in monthly satellite images (SpaceNet 7) with a Siamese CNN-Transformer.
CS495 Deep Learning final project, Fall 2026.

## Status

- [x] Data check on all 60 SpaceNet 7 training areas: 55 are usable
- [x] Valid months per area (label-dropout rule) and a train / validation / test split of the areas
- [x] Unpacking of images and cloud masks (code and tests written)
- [ ] Change masks, patches and data loader
- [ ] Baselines, hybrid CNN-Transformer model, ablations
- [ ] Evaluation on the test areas, demo, report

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

## Run the data pipeline

Run from the project root with the environment active, in this order:

| Command | What it does | Output |
|---|---|---|
| `python -m geochange.dataset summary` | One row per area: dropout months, usable pairs, usable yes/no | `data/processed/sn7_summary.csv` |
| `python -m geochange.dataset months` | Valid (1) or invalid (0) for every month of the usable areas | `data/processed/sn7_valid_months.csv` |
| `python -m geochange.dataset split` | Train / validation / test split, neighbouring tiles kept together, seed 495 | `data/processed/sn7_split.csv` |
| `python -m geochange.dataset unpack` | Images of valid months and all cloud masks, from the archive | `data/interim/images/` |

The `summary` command reads the unpacked labels in `data/interim/labels/`. Use `--help` on any
command to see its options.

## Tests and code quality

```
python -m pytest tests
ruff check
ruff format
```

## Results

To be filled in as experiments finish: the table of baselines and ablations, with the command that
reproduces each row.

## Project organization

```
├── LICENSE
├── Makefile           <- Convenience commands (`make data`, `make test`, `make lint`)
├── README.md
├── data
│   ├── external       <- Data from third party sources
│   ├── interim        <- Unpacked labels and images
│   ├── processed      <- Small result tables used for modelling (tracked by Git)
│   └── raw            <- The original, immutable SpaceNet 7 archive
├── docs               <- mkdocs project
├── models             <- Trained models (not tracked by Git)
├── notebooks          <- Named like `1.0-fa-initial-data-exploration`
├── pyproject.toml     <- Package metadata and ruff settings
├── references         <- Data dictionaries, manuals, papers
├── reports            <- Generated analysis; `figures/` holds report graphics
├── tests
└── geochange          <- Source code
    ├── config.py      <- Paths and settings
    ├── dataset.py     <- Commands that build the tables and unpack the images
    ├── labels.py      <- Reading labels, the label-dropout rule, per-area summary
    ├── splits.py      <- Train / validation / test split without spatial leakage
    ├── features.py    <- Change masks and patches (to do)
    ├── modeling       <- Training and prediction (to do)
    └── plots.py       <- Contact sheets of images with building outlines
```

--------
