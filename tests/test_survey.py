import csv

import numpy as np
import pytest
from toy import PER_TILE, build_data, open_dataset, write_tif

from geochange.survey import pair_statistics, read_rows, summarise, write_rows


@pytest.fixture
def paths(tmp_path):
    return build_data(tmp_path)


# The toy area (see toy.py): pair 0 has one new building of 4 pixels and 2 ignored pixels,
# pair 1 has two new buildings of 4 pixels each and nothing ignored. A tile has 64 pixels.


def test_a_row_counts_the_new_building_and_ignored_pixels_of_a_pair(paths):
    first, second = pair_statistics(open_dataset(paths), thresholds=(1,))
    assert (first["split"], first["area"], first["earlier"], first["later"]) == (
        "train",
        "A",
        "2018_01",
        "2018_04",
    )
    assert (first["change_px"], first["positive_px"]) == (4, 4)
    assert (first["ignored_px"], first["valid_px"]) == (2, 62)
    assert (second["change_px"], second["positive_px"]) == (8, 8)
    assert (second["ignored_px"], second["valid_px"]) == (0, 64)


def test_patches_are_counted_by_how_many_new_building_pixels_they_hold(paths):
    first, second = pair_statistics(open_dataset(paths), thresholds=(1, 4, 5))
    assert first["patches"] == second["patches"] == PER_TILE
    assert [first[f"patches_ge_{k}"] for k in (1, 4, 5)] == [1, 1, 0]
    assert [second[f"patches_ge_{k}"] for k in (1, 4, 5)] == [2, 2, 0]


def test_new_building_pixels_under_a_cloud_are_not_positive(paths):
    udm = np.zeros((8, 8), dtype=np.uint8)
    udm[4:6, 4:6] = 255  # a cloud over the whole of building 2 on month 4
    name = "global_monthly_2018_04_mosaic_A_UDM.tif"
    write_tif(paths["images_dir"] / "A" / "UDM_masks" / name, [udm])
    first, _ = pair_statistics(open_dataset(paths), thresholds=(1,))
    assert (first["change_px"], first["positive_px"]) == (4, 0)
    assert first["ignored_px"] == 5  # the cloud of month 4 plus the pixel flagged on month 1
    assert first["patches_ge_1"] == 0


@pytest.mark.parametrize("k", [1, 4, 5])
def test_patch_counts_agree_with_the_flags_of_the_dataset(paths, k):
    dataset = open_dataset(paths)
    rows = pair_statistics(dataset, thresholds=(k,))
    assert sum(row[f"patches_ge_{k}"] for row in rows) == sum(dataset.flags(min_pixels=k))


def test_summarise_adds_up_the_rows_of_each_split(paths):
    rows = pair_statistics(open_dataset(paths), thresholds=(1, 5))
    summary = summarise(rows + [dict(row, split="val") for row in rows], thresholds=(1, 5))
    assert list(summary) == ["train", "val"]
    train = summary["train"]
    assert (train["pairs"], train["patches"], train["positive_px"]) == (2, 8, 12)
    assert train["positive_share"] == pytest.approx(12 / 126)  # of the pixels that count
    assert train["ignored_share"] == pytest.approx(2 / 128)
    assert train["median_positive_px"] == 6
    assert train["share_ge_1"] == pytest.approx(3 / 8)
    assert train["share_ge_5"] == 0
    assert summary["val"] == train  # the copied rows give identical numbers


def test_rows_are_written_to_a_csv_that_reads_back_the_same(paths, tmp_path):
    rows = pair_statistics(open_dataset(paths), thresholds=(1, 4))
    path = tmp_path / "out" / "stats.csv"
    write_rows(rows, path)
    with open(path, newline="", encoding="utf-8") as fh:
        back = list(csv.DictReader(fh))
    assert len(back) == len(rows)
    assert back[1]["positive_px"] == "8" and back[1]["patches_ge_4"] == "2"
    assert list(back[0]) == list(rows[0])


def test_the_median_ignores_one_very_large_pair():
    def row(positive_px):
        return {
            "split": "train",
            "positive_px": positive_px,
            "valid_px": 100,
            "ignored_px": 0,
            "patches": 16,
            "patches_ge_1": 1,
        }

    summary = summarise([row(1), row(2), row(9)], thresholds=(1,))
    assert summary["train"]["median_positive_px"] == 2  # the mean would be 4


def test_rows_read_back_from_a_csv_equal_the_rows_that_were_written(paths, tmp_path):
    rows = pair_statistics(open_dataset(paths), thresholds=(1, 4))
    write_rows(rows, tmp_path / "stats.csv")
    assert read_rows(tmp_path / "stats.csv") == rows
