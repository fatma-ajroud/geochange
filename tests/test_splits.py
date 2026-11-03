import pytest

from geochange.splits import assign_splits, connect, tile_xy


def area(x, y):
    return f"L15-0000E-0000N_{x}_{y}_13"


def make_areas(n_single=49, pairs=((100, 100), (500, 500), (900, 900))):
    """n_single far-apart areas plus a few touching pairs (neighbours)."""
    xy = {area(1000 + 50 * i, 2000): (1000 + 50 * i, 2000) for i in range(n_single)}
    for x, y in pairs:
        xy[area(x, y)] = (x, y)
        xy[area(x + 1, y + 1)] = (x + 1, y + 1)
    return xy


def test_tile_xy_reads_the_two_tile_numbers():
    assert tile_xy("L15-0506E-1204N_2027_3374_13") == (2027, 3374)


def test_tile_xy_rejects_other_names():
    with pytest.raises(ValueError):
        tile_xy("not_an_area")


def test_connect_groups_close_tiles_and_leaves_far_ones_alone():
    xy = {"a": (10, 10), "b": (11, 11), "c": (12, 12), "d": (50, 50)}
    groups = connect(xy, near=1)
    assert sorted(map(sorted, groups)) == [["a", "b", "c"], ["d"]]  # c joins through b
    assert sorted(map(sorted, connect(xy, near=0))) == [["a"], ["b"], ["c"], ["d"]]


def test_split_sizes_follow_the_targets():
    xy = make_areas()  # 55 areas
    split_of, _, _ = assign_splits(xy, seed=495)
    counts = {s: sum(1 for v in split_of.values() if v == s) for s in ("train", "val", "test")}
    assert sum(counts.values()) == 55
    assert counts == {"train": 39, "val": 8, "test": 8}


def test_neighbours_always_share_a_split():
    xy = make_areas()
    for seed in (1, 2, 3, 495):
        split_of, group_of, groups = assign_splits(xy, seed=seed)
        for group in groups:
            assert len({split_of[a] for a in group}) == 1
            assert len({group_of[a] for a in group}) == 1


def test_split_is_the_same_every_time_for_one_seed_and_changes_with_the_seed():
    xy = make_areas()
    first = assign_splits(xy, seed=495)[0]
    assert assign_splits(xy, seed=495)[0] == first
    assert any(assign_splits(xy, seed=s)[0] != first for s in (1, 2, 3))
