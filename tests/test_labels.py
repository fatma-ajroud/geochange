import json

from geochange.labels import (
    analyse,
    describe_area,
    find_areas,
    frame_validity,
    geometry_area,
    load_frames,
    month_index,
    month_key,
    pairs_at_gap,
    ring_area,
)


def square(x, y, size=2.0):
    """A closed square ring with its lower-left corner at (x, y)."""
    return [[x, y], [x + size, y], [x + size, y + size], [x, y + size], [x, y]]


def write_area(root, name, months):
    """Write a fake area: months = {(year, month): [building ids]}. Returns the area folder."""
    folder = root / name / "labels_match_pix"
    folder.mkdir(parents=True)
    for (year, month), ids in months.items():
        features = [
            {
                "type": "Feature",
                "properties": {"Id": bid},
                "geometry": {"type": "Polygon", "coordinates": [square(3 * i, 0)]},
            }
            for i, bid in enumerate(ids)
        ]
        path = folder / f"global_monthly_{year}_{month:02d}_mosaic_{name}_Buildings.geojson"
        path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return root / name


def test_ring_area_of_unit_square_and_triangle():
    assert ring_area([(0, 0), (1, 0), (1, 1), (0, 1)]) == 1.0
    assert ring_area([(0, 0), (4, 0), (0, 3)]) == 6.0


def test_geometry_area_subtracts_holes_and_ignores_other_types():
    donut = {"type": "Polygon", "coordinates": [square(0, 0, 10), square(4, 4, 2)]}
    assert geometry_area(donut) == 100 - 4
    assert geometry_area({"type": "Point", "coordinates": [0, 0]}) == 0.0
    assert (
        geometry_area({"type": "MultiPolygon", "coordinates": [[square(0, 0)], [square(5, 5)]]})
        == 8.0
    )


def test_month_key_pads_with_zeros():
    assert month_key(2018, 6) == "2018_06"


def test_load_frames_sorts_months_and_counts_buildings(tmp_path):
    area = write_area(tmp_path, "A", {(2018, 3): [1, 2], (2018, 1): [1], (2018, 2): [1, 2, 3]})
    frames, missing = load_frames(str(area))
    assert [month for month, _ in frames] == [(2018, 1), (2018, 2), (2018, 3)]
    assert [len(b) for _, b in frames] == [1, 3, 2]
    assert missing == 0
    assert frames[0][1][1] == 4.0  # a 2 x 2 square


def test_find_areas_finds_folders_with_labels(tmp_path):
    write_area(tmp_path / "train", "A", {(2018, 1): [1]})
    write_area(tmp_path / "train", "B", {(2018, 1): [1]})
    (tmp_path / "train" / "empty").mkdir()
    found = [p.split("/")[-1].split("\\")[-1] for p in find_areas(str(tmp_path))]
    assert found == ["A", "B"]


def make_frames(per_month_ids):
    return [((2018, i + 1), {bid: 4.0 for bid in ids}) for i, ids in enumerate(per_month_ids)]


def test_frame_validity_flags_a_dropout_and_keeps_edges_valid():
    everyone = list(range(20))
    frames = make_frames([everyone, everyone, everyone[:10], everyone, everyone])
    assert frame_validity(frames) == [True, True, False, True, True]


def test_frame_validity_does_not_flag_fast_growth():
    # buildings only ever appear and stay: nothing vanishes, so every frame is valid
    frames = make_frames([range(5), range(10), range(15), range(20), range(25)])
    assert frame_validity(frames) == [True] * 5


def test_frame_validity_tolerates_a_few_missing_buildings():
    everyone = list(range(100))
    frames = make_frames([everyone, everyone, everyone[:97], everyone, everyone])  # 3% missing
    assert all(frame_validity(frames))


def test_analyse_counts_new_buildings_by_first_appearance(tmp_path):
    months = {(2018, m): list(range(m * 2)) for m in range(1, 9)}  # 2, 4, 6 ... buildings
    area = write_area(tmp_path, "A", months)
    row = analyse(str(area), gaps=[3])
    assert row["frames"] == 8
    assert row["valid_frames"] == 8
    assert row["pairs_g3"] == 5  # months 4..8 each pair with the month three earlier
    assert row["new_g3"] == 6  # 6 buildings are new in every 3-month pair
    assert row["px_g3"] == 24  # 6 buildings x 4 pixels


def test_analyse_skips_areas_with_too_few_frames(tmp_path):
    area = write_area(tmp_path, "A", {(2018, 1): [1], (2018, 2): [1]})
    assert analyse(str(area), gaps=[3]) is None


def test_load_frames_with_no_files_returns_empty(tmp_path):
    (tmp_path / "A").mkdir()
    frames, missing = load_frames(str(tmp_path / "A"))
    assert frames == [] and missing == 0


def test_month_index_counts_across_year_boundaries():
    assert month_index((2019, 1)) - month_index((2018, 12)) == 1


def test_pairs_at_gap_uses_calendar_months_not_positions():
    # March 2018 is missing, so the positions 0..3 are Jan, Feb, Apr, May
    frames = [(m, {}) for m in [(2018, 1), (2018, 2), (2018, 4), (2018, 5)]]
    assert pairs_at_gap(frames, [True] * 4, 3) == [(0, 2), (1, 3)]


def test_pairs_at_gap_skips_invalid_frames():
    frames = [((2018, m), {}) for m in range(1, 5)]  # Jan..Apr
    assert pairs_at_gap(frames, [True] * 4, 3) == [(0, 3)]
    assert pairs_at_gap(frames, [True, True, True, False], 3) == []


def test_describe_area_reports_the_same_pairs_as_analyse(tmp_path):
    # April and May 2018 are missing: by positions there are 3 pairs 3 frames apart,
    # by the calendar only 1 (June and March)
    months = {(2018, m): list(range(5 * k)) for k, m in enumerate([1, 2, 3, 6, 7, 8], start=1)}
    area = write_area(tmp_path, "A", months)
    pairs = analyse(str(area), gaps=[3])["pairs_g3"]
    lines = []
    describe_area(str(area), gaps=[3], echo=lines.append)
    assert pairs == 1
    assert any(f"{pairs} image pairs" in line for line in lines)


def test_describe_area_handles_a_gap_with_no_pairs(tmp_path):
    # no two frames are exactly 3 months apart here
    months = {(2018, m): list(range(5 * k)) for k, m in enumerate([1, 2, 3, 10, 11, 12], start=1)}
    area = write_area(tmp_path, "A", months)
    lines = []
    describe_area(str(area), gaps=[3], echo=lines.append)
    assert any("no valid image pairs" in line for line in lines)
