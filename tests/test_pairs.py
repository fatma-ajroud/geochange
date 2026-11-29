import csv

import pytest

from geochange import config
from geochange.pairs import (
    pairs_for_split,
    parse_month,
    read_split,
    read_valid_months,
    select_pairs,
)

JAN, FEB, MAR, APR, MAY, JUN, JUL = [(2018, month) for month in range(1, 8)]


def test_a_pair_is_two_valid_months_exactly_one_gap_apart():
    months = [JAN, FEB, MAR, APR, MAY, JUN]
    assert select_pairs(months, gaps=(3,)) == [(JAN, APR), (FEB, MAY), (MAR, JUN)]


def test_the_gap_is_counted_in_calendar_months_across_a_year_change():
    assert select_pairs([(2018, 11), (2019, 2)], gaps=(3,)) == [((2018, 11), (2019, 2))]


def test_a_missing_month_does_not_shift_the_gap():
    # March is not valid. January and April are still 3 calendar months apart, although they
    # are only 2 places apart in the list of valid months.
    assert select_pairs([JAN, FEB, APR], gaps=(3,)) == [(JAN, APR)]


def test_several_gaps_give_all_their_pairs_sorted_by_later_month_then_earlier_month():
    months = [JAN, FEB, MAR, APR, MAY, JUN, JUL]
    expected = [(JAN, APR), (FEB, MAY), (MAR, JUN), (JAN, JUL), (APR, JUL)]
    assert select_pairs(months, gaps=(3, 6)) == expected


def test_the_same_gap_given_twice_does_not_repeat_pairs():
    assert select_pairs([JAN, APR], gaps=(3, 3)) == [(JAN, APR)]


def test_the_order_of_the_months_and_repeated_months_do_not_matter():
    assert select_pairs([APR, JAN, JAN], gaps=(3,)) == [(JAN, APR)]


def test_no_pairs_when_no_two_months_are_a_gap_apart():
    assert select_pairs([JAN, FEB], gaps=(3,)) == []


@pytest.mark.parametrize("gaps", [(), (0,), (-3,), (2.5,), (3, 0)])
def test_gaps_must_be_whole_numbers_of_months_of_at_least_one(gaps):
    with pytest.raises(ValueError):
        select_pairs([JAN, APR], gaps=gaps)


def test_parse_month_reads_the_table_format():
    assert parse_month("2018_06") == (2018, 6)


@pytest.mark.parametrize("text", ["2018-06", "201806", "2018_13", "2018_00", "june"])
def test_parse_month_refuses_anything_else(text):
    with pytest.raises(ValueError):
        parse_month(text)


def write_tables(tmp_path):
    """Two fake areas: A (train) has valid January and April, February is invalid."""
    valid = tmp_path / "valid.csv"
    valid.write_text(
        "area,month,valid,labelled_buildings\n"
        "A,2018_01,1,10\nA,2018_02,0,9\nA,2018_04,1,11\n"
        "B,2018_01,1,5\nB,2018_04,1,6\n"
    )
    split = tmp_path / "split.csv"
    split.write_text("area,tile_x,split\nA,1,train\nB,2,test\n")
    return valid, split


def test_read_valid_months_keeps_only_the_valid_months_of_each_area(tmp_path):
    valid, _ = write_tables(tmp_path)
    assert read_valid_months(valid) == {"A": [JAN, APR], "B": [JAN, APR]}


def test_read_valid_months_refuses_a_valid_flag_that_is_not_0_or_1(tmp_path):
    path = tmp_path / "valid.csv"
    path.write_text("area,month,valid,labelled_buildings\nA,2018_01,yes,10\n")
    with pytest.raises(ValueError):
        read_valid_months(path)


def test_read_split_maps_each_area_to_its_split(tmp_path):
    _, split = write_tables(tmp_path)
    assert read_split(split) == {"A": "train", "B": "test"}


def test_read_split_refuses_an_unknown_split_name(tmp_path):
    path = tmp_path / "split.csv"
    path.write_text("area,split\nA,training\n")
    with pytest.raises(ValueError):
        read_split(path)


def test_pairs_for_split_lists_the_area_and_both_months_for_that_split_only(tmp_path):
    valid, split = write_tables(tmp_path)
    assert pairs_for_split("train", valid, split, gaps=(3,)) == [("A", JAN, APR)]
    assert pairs_for_split("test", valid, split, gaps=(3,)) == [("B", JAN, APR)]
    assert pairs_for_split("val", valid, split, gaps=(3,)) == []


def test_pairs_for_split_refuses_an_unknown_split_name(tmp_path):
    valid, split = write_tables(tmp_path)
    with pytest.raises(ValueError, match="Unknown split"):
        pairs_for_split("training", valid, split)


def test_pairs_for_split_refuses_an_area_that_has_no_split(tmp_path):
    valid, split = write_tables(tmp_path)
    split.write_text("area,split\nA,train\n")  # B is missing, so B would vanish from every split
    with pytest.raises(ValueError, match="no split"):
        pairs_for_split("train", valid, split)


# The tests below read the frozen tables in data/processed.
VALID_MONTHS = config.PROCESSED_DATA_DIR / "sn7_valid_months.csv"
SPLIT = config.PROCESSED_DATA_DIR / "sn7_split.csv"
SUMMARY = config.PROCESSED_DATA_DIR / "sn7_summary.csv"


def pairs_of_all_splits(gap):
    return [
        pair
        for split in ("train", "val", "test")
        for pair in pairs_for_split(split, VALID_MONTHS, SPLIT, gaps=(gap,))
    ]


@pytest.mark.parametrize("gap", [3, 6])
def test_every_area_has_the_pair_count_that_the_months_command_saved(gap):
    # A consistency test. select_pairs works from the saved table of valid months, while the
    # summary table was counted by pairs_at_gap on the label files. They must agree per area.
    with open(SUMMARY, newline="", encoding="utf-8") as fh:
        saved = {row["area"]: int(row[f"pairs_g{gap}"]) for row in csv.DictReader(fh)}
    counted = {}
    for area, _, _ in pairs_of_all_splits(gap):
        counted[area] = counted.get(area, 0) + 1
    for area in read_split(SPLIT):
        assert counted.get(area, 0) == saved[area], area


def test_the_frozen_tables_give_960_pairs_at_gap_3_and_828_at_gap_6():
    assert len(pairs_of_all_splits(3)) == 960
    assert len(pairs_of_all_splits(6)) == 828
