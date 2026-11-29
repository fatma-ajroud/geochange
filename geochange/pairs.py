"""Choose which pairs of months become training examples.

A pair is (earlier, later): two valid months of the same area that are exactly one of `gaps`
calendar months apart. The model reads the images of both months and learns to draw the
buildings that are new between them (see `masks.change_mask`).

Pairs are chosen from the saved tables in data/processed, so no image or label file is read.
"""

import csv
import re

from geochange.labels import month_index

# Calendar-month gaps between the two dates of a pair. Our choice, not taken from a paper.
# A 1-month gap holds few new buildings (first 10-area sample: median about 190 new-building
# pixels per tile, against about 630 at 3 months and about 1,400 at 6). Over the 54 usable
# areas the medians are about 760 at 3 months and 1,610 at 6. Gaps of 9 and 12 months were
# not measured, so they stay out until they are tested as an ablation.
GAPS = (3, 6)

SPLITS = ("train", "val", "test")
MONTH_TEXT = re.compile(r"(\d{4})_(\d{2})")


def parse_month(text):
    """Turn a month written as in the tables ("2018_06") into a (year, month) pair."""
    match = MONTH_TEXT.fullmatch(text)
    if not match or not 1 <= int(match.group(2)) <= 12:
        raise ValueError(f"A month must look like 2018_06, got {text!r}.")
    return int(match.group(1)), int(match.group(2))


def select_pairs(valid_months, gaps=GAPS):
    """Return the (earlier, later) pairs of valid months that are one of `gaps` months apart.

    `valid_months` are the (year, month) pairs of the valid months of ONE area, in any order.
    The gap is counted in calendar months, not in places in the list, so a missing month does
    not shift it. The result is sorted by the later month, then by the earlier month.
    Raises ValueError unless every gap is a whole number of months, at least 1.
    """
    gaps = tuple(gaps)
    if not gaps or any(not isinstance(gap, int) or gap < 1 for gap in gaps):
        raise ValueError(f"Gaps must be whole numbers of months, at least 1, got {gaps}.")
    by_index = {month_index(month): month for month in valid_months}
    pairs = {
        (by_index[index - gap], later)
        for index, later in by_index.items()
        for gap in gaps
        if index - gap in by_index
    }
    return sorted(pairs, key=lambda pair: (pair[1], pair[0]))


def read_valid_months(path):
    """Read sn7_valid_months.csv into {area: [(year, month), ...]}, valid months only."""
    months = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["valid"] not in ("0", "1"):
                raise ValueError(f"Column `valid` must be 0 or 1, got {row['valid']!r}.")
            if row["valid"] == "1":
                months.setdefault(row["area"], []).append(parse_month(row["month"]))
    return months


def read_split(path):
    """Read sn7_split.csv into {area: "train" | "val" | "test"}."""
    with open(path, newline="", encoding="utf-8") as fh:
        split = {row["area"]: row["split"] for row in csv.DictReader(fh)}
    unknown = sorted(set(split.values()) - set(SPLITS))
    if unknown:
        raise ValueError(f"Unknown split names {unknown}; use {SPLITS}.")
    return split


def pairs_for_split(split, valid_months_path, split_path, gaps=GAPS):
    """Return (area, earlier, later) for every pair of every area in `split`, sorted by area.

    A pair never mixes areas, so a pair belongs to the split of its area and nothing leaks
    between train, val and test. Raises ValueError for an unknown split name, or for an area
    that has valid months but no split (it would silently vanish from every split).
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; use one of {SPLITS}.")
    months = read_valid_months(valid_months_path)
    areas = read_split(split_path)
    lost = sorted(set(months) - set(areas))
    if lost:
        raise ValueError(
            f"{len(lost)} areas have valid months but no split, for example {lost[:3]}."
        )
    return [
        (area, earlier, later)
        for area in sorted(months)
        if areas[area] == split
        for earlier, later in select_pairs(months[area], gaps)
    ]
