"""Split SpaceNet 7 areas into train / validation / test without spatial leakage.

Areas whose tile numbers are close together are neighbours (often the same city). They are
kept in the SAME split, so the model is never trained on a place and then tested on the
next street over. The shuffle uses a fixed seed, so the split is identical on every run.
"""

import random
import re

AREA_RE = re.compile(r"L15-(\d+)E-(\d+)N_(\d+)_(\d+)_13")
DEFAULT_SEED = 495


def tile_xy(area):
    """The two tile numbers near the end of an area name, e.g. ...2027_3374_13 -> (2027, 3374)."""
    match = AREA_RE.match(area)
    if not match:
        raise ValueError(f"Cannot read tile numbers from the area name: {area}")
    return int(match.group(3)), int(match.group(4))


def connect(xy, near):
    """Group areas whose tile numbers differ by at most `near` in both directions.

    `xy` maps area name -> (tile_x, tile_y). Returns a list of groups (lists of names),
    in a stable order.
    """
    names = sorted(xy)
    parent = {n: n for n in names}

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for i, p in enumerate(names):
        for q in names[i + 1 :]:
            if max(abs(xy[p][0] - xy[q][0]), abs(xy[p][1] - xy[q][1])) <= near:
                parent[find(p)] = find(q)
    groups = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    return [groups[k] for k in sorted(groups)]


def assign_splits(xy, seed=DEFAULT_SEED, near=2, val_frac=0.15, test_frac=0.15):
    """Deal the neighbour groups into train / val / test.

    Returns (split_of, group_of, groups): the split name and the group number of every area,
    and the groups in the order they were dealt. Biggest groups are dealt first, each to the
    split that is furthest below its target size.
    """
    groups = connect(xy, near)
    rng = random.Random(seed)
    rng.shuffle(groups)  # random order, but the same every time (fixed seed)
    groups.sort(key=len, reverse=True)  # stable: biggest groups first, ties keep shuffled order

    n = len(xy)
    n_val, n_test = round(val_frac * n), round(test_frac * n)
    target = {"train": n - n_val - n_test, "val": n_val, "test": n_test}
    have = {k: 0 for k in target}
    split_of, group_of = {}, {}
    for gid, group in enumerate(groups, 1):
        split = max(target, key=lambda k: target[k] - have[k])
        for area in group:
            split_of[area], group_of[area] = split, gid
        have[split] += len(group)
    return split_of, group_of, groups
