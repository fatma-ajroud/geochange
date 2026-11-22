import json

import numpy as np
import pytest

from geochange.masks import change_mask, first_seen, load_polygons

M1, M2, M3 = (2018, 1), (2018, 2), (2018, 3)
SHAPE = (6, 6)


def square(x, y, size=2.0):
    """A GeoJSON polygon: a closed square whose top-left corner is column x, row y."""
    ring = [[x, y], [x + size, y], [x + size, y + size], [x, y + size], [x, y]]
    return {"type": "Polygon", "coordinates": [ring]}


# A toy tile of 6 x 6 pixels with three months and three buildings of 2 x 2 pixels:
#   building 1 (top-left)      present in M1, M2 and M3
#   building 2 (middle)        first appears in M2
#   building 3 (bottom-right)  present in M1, missing in M2 (a label dropout), back in M3
FRAMES = [
    (M1, {1: [square(0, 0)], 3: [square(4, 4)]}),
    (M2, {1: [square(0, 0)], 2: [square(2, 2)]}),
    (M3, {1: [square(0, 0)], 2: [square(2, 2)], 3: [square(4, 4)]}),
]


def write_area(root, name, months):
    """Write a fake area folder. months = {(year, month): {building id: [polygon, ...]}}."""
    folder = root / name / "labels_match_pix"
    folder.mkdir(parents=True)
    for (year, month), buildings in months.items():
        features = [
            {"type": "Feature", "properties": {"Id": bid}, "geometry": polygon}
            for bid, polygons in buildings.items()
            for polygon in polygons
        ]
        path = folder / f"global_monthly_{year}_{month:02d}_mosaic_{name}_Buildings.geojson"
        path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return root / name


def test_first_seen_is_the_earliest_month_of_each_building():
    assert first_seen(FRAMES) == {1: M1, 3: M1, 2: M2}


def test_change_mask_marks_only_the_building_that_appeared_in_between():
    expected = np.zeros(SHAPE, dtype=np.uint8)
    expected[2:4, 2:4] = 1
    mask = change_mask(FRAMES, M1, M3, SHAPE)
    assert mask.dtype == np.uint8
    assert np.array_equal(mask, expected)


def test_a_building_is_new_in_the_month_it_first_appears():
    mask = change_mask(FRAMES, M1, M2, SHAPE)
    assert mask.sum() == 4
    assert mask[2:4, 2:4].all()


def test_a_building_that_vanishes_and_returns_is_not_new_when_it_returns():
    # Building 3 is back in M3, but it was first seen in M1. Building 2 was first seen in M2,
    # which is not after M2. So nothing is new between M2 and M3.
    assert change_mask(FRAMES, M2, M3, SHAPE).sum() == 0


def test_a_new_building_missing_in_the_later_month_is_not_drawn():
    frames = [
        (M1, {1: [square(0, 0)]}),
        (M2, {1: [square(0, 0)], 2: [square(2, 2)]}),
        (M3, {1: [square(0, 0)]}),
    ]
    assert change_mask(frames, M1, M3, SHAPE).sum() == 0


def test_every_polygon_of_one_building_is_drawn():
    frames = [
        (M1, {1: [square(0, 0)]}),
        (M2, {1: [square(0, 0)], 2: [square(2, 2), square(4, 4)]}),
    ]
    assert change_mask(frames, M1, M2, SHAPE).sum() == 8


def test_change_mask_needs_ordered_months_and_labels_for_the_later_month():
    with pytest.raises(ValueError):
        change_mask(FRAMES, M3, M1, SHAPE)
    with pytest.raises(ValueError):
        change_mask(FRAMES, M1, (2018, 9), SHAPE)


def test_load_polygons_reads_months_in_order_and_groups_polygons_by_id(tmp_path):
    area = write_area(tmp_path, "toy", dict(FRAMES))
    assert load_polygons(area) == FRAMES
    area_b = write_area(
        tmp_path, "toy_b", {M2: {2: [square(2, 2), square(4, 4)]}, M1: {1: [square(0, 0)]}}
    )
    frames = load_polygons(area_b)
    assert [month for month, _ in frames] == [M1, M2]
    assert frames[1][1] == {2: [square(2, 2), square(4, 4)]}


def test_load_polygons_refuses_a_feature_without_an_id(tmp_path):
    folder = tmp_path / "toy" / "labels_match_pix"
    folder.mkdir(parents=True)
    feature = {"type": "Feature", "properties": {}, "geometry": square(0, 0)}
    path = folder / "global_monthly_2018_01_mosaic_toy_Buildings.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
    with pytest.raises(ValueError, match="Id"):
        load_polygons(tmp_path / "toy")
