"""Tests of demo.py: the saved predictions and the tables that the demo viewer reads."""

import csv
import json
import math

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from toy import build_data, open_dataset
from toy_run import Spread, save_run
import typer
from typer.testing import CliRunner

from geochange import demo
from geochange.demo import (
    build_demo,
    chain_pairs,
    count_pair,
    pair_file,
    pixel_area_m2,
    timeline_rows,
)
from geochange.modeling.predict import load_predictor

TILE = 32
PATCH = 16
EARTH = 6378137.0  # radius of the sphere of Web Mercator, in metres


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --- pixel_area_m2: the ground area of one pixel ---------------------------------------------


def write_geotiff(path, *, crs, a, e=None, top=0.0, rows=4, columns=4):
    transform = Affine(a, 0, 0, 0, -(a if e is None else e), top)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=rows,
        width=columns,
        count=3,
        dtype="uint8",
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(np.zeros((3, rows, columns), dtype=np.uint8))
    return path


def top_for_latitude(latitude, a, rows=4):
    """The y of the top edge that puts the middle of a tile of `rows` pixels at `latitude`."""
    middle = EARTH * math.log(math.tan(math.pi / 4 + math.radians(latitude) / 2))
    return middle + rows * a / 2


@pytest.mark.parametrize("latitude", [0, 24.4, 33.2, -13.4, 60])
def test_a_web_mercator_pixel_shrinks_with_the_cosine_of_the_latitude_squared(tmp_path, latitude):
    a = 4.77731426716  # SpaceNet 7: the size of a pixel on the map, which is not on the ground
    path = write_geotiff(
        tmp_path / "t.tif", crs="EPSG:3857", a=a, top=top_for_latitude(latitude, a)
    )
    want = a * a * math.cos(math.radians(latitude)) ** 2
    assert pixel_area_m2(path) == pytest.approx(want, rel=1e-9)


def test_a_pixel_at_the_equator_has_the_area_it_has_on_the_map(tmp_path):
    path = write_geotiff(tmp_path / "t.tif", crs="EPSG:3857", a=5.0, top=top_for_latitude(0, 5.0))
    assert pixel_area_m2(path) == pytest.approx(25.0)


def test_a_pixel_of_a_map_in_metres_has_the_area_it_has_on_the_map(tmp_path):
    path = write_geotiff(tmp_path / "t.tif", crs="EPSG:32633", a=4.0, e=3.0, top=5.0e6)
    assert pixel_area_m2(path) == pytest.approx(12.0)  # no correction for a UTM zone


def test_an_image_without_a_coordinate_system_is_refused(tmp_path):
    path = write_geotiff(tmp_path / "t.tif", crs=None, a=4.0)
    with pytest.raises(ValueError, match="coordinate system"):
        pixel_area_m2(path)


def test_an_image_in_degrees_is_refused(tmp_path):
    path = write_geotiff(tmp_path / "t.tif", crs="EPSG:4326", a=0.00004, top=10.0)
    with pytest.raises(ValueError, match="metres"):
        pixel_area_m2(path)


# --- count_pair: pixels, never counting what is ignored --------------------------------------


def test_counts_leave_out_the_ignored_pixels():
    predicted = np.array([[1, 1, 0, 0], [1, 0, 0, 1]], dtype=bool)
    truth = np.array([[1, 0, 1, 0], [0, 0, 0, 1]], dtype=np.uint8)
    ignore = np.array([[0, 0, 0, 0], [1, 0, 0, 0]], dtype=bool)  # a flagged pixel under cloud
    assert count_pair(predicted, truth, ignore) == {
        "predicted_px": 3,
        "true_px": 3,
        "tp": 2,
        "fp": 1,
        "fn": 1,
        "ignored_px": 1,
    }


def test_a_pair_with_nothing_new_and_nothing_flagged_counts_zero():
    zeros = np.zeros((4, 4))
    counts = count_pair(zeros.astype(bool), zeros.astype(np.uint8), zeros.astype(bool))
    assert counts == dict.fromkeys(("predicted_px", "true_px", "tp", "fp", "fn", "ignored_px"), 0)


def test_masks_of_different_sizes_are_refused():
    with pytest.raises(ValueError, match="same size"):
        count_pair(np.zeros((4, 4), bool), np.zeros((4, 5), np.uint8), np.zeros((4, 4), bool))


# --- chain_pairs: a run of 3-month steps with no gap and no overlap --------------------------


def pair(year, month, later_year, later_month):
    return (year, month), (later_year, later_month)


def test_the_longest_run_of_consecutive_pairs_is_the_chain():
    pairs = [
        pair(2018, 1, 2018, 4),
        pair(2018, 4, 2018, 7),
        pair(2018, 2, 2018, 5),  # another run, one pair long
        pair(2018, 10, 2019, 1),  # a run after a missing month, one pair long
    ]
    assert chain_pairs(pairs) == [pair(2018, 1, 2018, 4), pair(2018, 4, 2018, 7)]


def test_a_chain_runs_over_the_new_year_and_ignores_the_order_of_the_input():
    pairs = [pair(2019, 1, 2019, 4), pair(2018, 10, 2019, 1), pair(2018, 7, 2018, 10)]
    assert chain_pairs(pairs) == [
        pair(2018, 7, 2018, 10),
        pair(2018, 10, 2019, 1),
        pair(2019, 1, 2019, 4),
    ]


def test_of_two_runs_as_long_the_earlier_one_is_the_chain():
    pairs = [pair(2018, 5, 2018, 8), pair(2018, 1, 2018, 4)]
    assert chain_pairs(pairs) == [pair(2018, 1, 2018, 4)]


def test_an_area_without_pairs_has_an_empty_chain():
    assert chain_pairs([]) == []


def test_a_month_that_starts_two_pairs_is_refused_because_the_chain_would_fork():
    with pytest.raises(ValueError, match="one gap"):
        chain_pairs([pair(2018, 1, 2018, 4), pair(2018, 1, 2018, 7)])


# --- timeline_rows: the running total of new area along the chain ----------------------------


def row(model, earlier, later, true_px, predicted_px, in_timeline=1, area="A", scale=16.0):
    return {
        "model": model,
        "area": area,
        "split": "val",
        "earlier": earlier,
        "later": later,
        "in_timeline": in_timeline,
        "true_px": true_px,
        "predicted_px": predicted_px,
        "true_m2": true_px * scale,
        "predicted_m2": predicted_px * scale,
    }


def test_the_timeline_starts_at_zero_and_adds_up_the_steps_in_order():
    rows = [
        row("m", "2018_04", "2018_07", 30, 10),
        row("m", "2018_01", "2018_04", 20, 5),
        row("m", "2018_02", "2018_05", 99, 99, in_timeline=0),  # not in the chain
    ]
    got = timeline_rows(rows)
    assert [r["month"] for r in got] == ["2018_01", "2018_04", "2018_07"]
    assert [r["cum_true_px"] for r in got] == [0, 20, 50]
    assert [r["cum_predicted_px"] for r in got] == [0, 5, 15]
    assert [r["step_true_px"] for r in got] == [0, 20, 30]
    assert [r["cum_true_m2"] for r in got] == [0, 320, 800]
    assert [r["cum_predicted_m2"] for r in got] == [0, 80, 240]
    assert {r["model"] for r in got} == {"m"} and {r["area"] for r in got} == {"A"}


def test_every_model_and_area_gets_a_timeline_of_its_own():
    rows = [
        row("m1", "2018_01", "2018_04", 1, 2),
        row("m2", "2018_01", "2018_04", 1, 3),
        row("m1", "2018_03", "2018_06", 7, 8, area="B"),
    ]
    got = timeline_rows(rows)
    keys = [(r["model"], r["area"]) for r in got]
    assert keys == [("m1", "A")] * 2 + [("m1", "B")] * 2 + [("m2", "A")] * 2
    last = {(r["model"], r["area"]): r["cum_predicted_px"] for r in got}
    assert last == {("m1", "A"): 2, ("m1", "B"): 8, ("m2", "A"): 3}


def test_an_area_with_no_pair_in_its_chain_has_no_timeline():
    assert timeline_rows([row("m", "2018_01", "2018_04", 1, 1, in_timeline=0)]) == []


# --- build_demo: the saved files and tables --------------------------------------------------


def make_predictors(tmp_path, names=("m1", "m2")):
    models, reports = save_run(tmp_path / "runs", names[0], seed=1, threshold=0.5)
    predictors = {}
    for seed, name in enumerate(names, start=1):
        save_run(tmp_path / "runs", name, seed=seed, threshold=0.5)
        predictors[name] = load_predictor(name, models_dir=models, reports_dir=reports)
        predictors[name].model = Spread(predictors[name].model)  # scores spread over many bins
    return predictors


def count_calls(predictor):
    calls = []
    original = predictor.predict

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    predictor.predict = counted
    return calls


def settings(paths, **more):
    return {
        "splits": ("train",),
        "gaps": (3,),
        "images_dir": paths["images_dir"],
        "changes_dir": paths["changes_dir"],
        "valid_months_path": paths["valid_months_path"],
        "split_path": paths["split_path"],
        "tile": TILE,
        "patch": PATCH,
        "expected_masks": 2,
        "pixel_area": lambda path: 16.0,
        "batch_size": 4,
        **more,
    }


@pytest.fixture
def built(tmp_path):
    """The toy area A (a 32 x 31 image, two pairs) predicted by two models."""
    paths = build_data(tmp_path / "data", shape=(TILE, TILE - 1))
    predictors = make_predictors(tmp_path)
    out = tmp_path / "demo"
    rows = build_demo(predictors, out, **settings(paths))
    return {"paths": paths, "predictors": predictors, "out": out, "rows": rows, "tmp": tmp_path}


def test_every_pair_is_saved_with_the_prediction_the_truth_and_the_ignored_pixels(built):
    dataset = open_dataset(built["paths"], tile=TILE, patch=PATCH)
    for name, predictor in built["predictors"].items():
        for number, (area, earlier, later) in enumerate(dataset.pairs):
            with np.load(pair_file(built["out"], name, area, earlier, later)) as stored:
                predicted, truth, ignore = stored["predicted"], stored["truth"], stored["ignore"]
            change, want_ignore = (mask[:, : TILE - 1] for mask in dataset.masks(number))
            want, _ = predictor.predict_pair(
                built["paths"]["images_dir"], area, earlier, later, tile=TILE, patch=PATCH
            )
            assert predicted.dtype == bool and predicted.shape == (TILE, TILE - 1)
            np.testing.assert_array_equal(predicted, want)
            np.testing.assert_array_equal(truth, change)
            np.testing.assert_array_equal(ignore, want_ignore)
            assert 0 < predicted.sum() < predicted.size  # the toy scores are not all one side


def test_the_table_holds_one_row_per_model_and_pair_with_counts_from_the_saved_masks(built):
    table = read_csv(built["out"] / "pairs.csv")
    assert len(table) == 4  # 2 models x 2 pairs
    assert {r["model"] for r in table} == {"m1", "m2"}
    for r in table:
        month_a, month_b = r["earlier"], r["later"]
        path = built["out"] / r["model"] / r["area"] / f"{month_a}_to_{month_b}.npz"
        with np.load(path) as stored:
            predicted, truth, ignore = stored["predicted"], stored["truth"], stored["ignore"]
        valid = ~ignore
        tp = int((predicted & (truth == 1) & valid).sum())
        fp = int((predicted & (truth == 0) & valid).sum())
        fn = int((~predicted & (truth == 1) & valid).sum())
        assert (int(r["tp"]), int(r["fp"]), int(r["fn"])) == (tp, fp, fn)
        assert int(r["predicted_px"]) == tp + fp and int(r["true_px"]) == tp + fn
        assert int(r["ignored_px"]) == int(ignore.sum())
        assert float(r["predicted_m2"]) == pytest.approx(16.0 * (tp + fp))
        assert float(r["true_m2"]) == pytest.approx(16.0 * (tp + fn))
        assert float(r["ignored_share"]) == pytest.approx(ignore.sum() / ignore.size, abs=1e-6)
        assert r["split"] == "train"


def test_the_returned_rows_are_the_rows_of_the_table(built):
    table = read_csv(built["out"] / "pairs.csv")
    assert [(r["model"], r["earlier"], r["later"]) for r in built["rows"]] == [
        (r["model"], r["earlier"], r["later"]) for r in table
    ]


def test_only_the_pairs_of_one_chain_are_marked_for_the_timeline(built):
    table = read_csv(built["out"] / "pairs.csv")
    marked = {(r["earlier"], r["later"]) for r in table if r["in_timeline"] == "1"}
    assert marked == {("2018_01", "2018_04")}  # the two toy pairs do not follow each other
    timeline = read_csv(built["out"] / "timeline.csv")
    assert [r["month"] for r in timeline if r["model"] == "m1"] == ["2018_01", "2018_04"]
    assert len(timeline) == 4


def test_the_area_table_holds_the_pixel_area_and_the_chain(built):
    (area,) = read_csv(built["out"] / "areas.csv")
    assert area["area"] == "A" and area["split"] == "train"
    assert float(area["pixel_m2"]) == 16.0
    assert (area["pairs"], area["timeline_pairs"]) == ("2", "1")
    assert (area["timeline_start"], area["timeline_end"]) == ("2018_01", "2018_04")


def test_the_pixel_area_comes_from_an_image_of_the_area(tmp_path):
    paths = build_data(tmp_path / "data", shape=(TILE, TILE))
    seen = []

    def spy(path):
        seen.append(path)
        return 16.0

    build_demo(make_predictors(tmp_path), tmp_path / "demo", **settings(paths, pixel_area=spy))
    assert len(seen) == 1 and seen[0].exists() and seen[0].suffix == ".tif"
    assert "mosaic_A.tif" in seen[0].name


def test_the_manifest_names_the_models_and_their_frozen_cut_offs(built):
    manifest = json.loads((built["out"] / "manifest.json").read_text())
    assert manifest["gaps"] == [3] and manifest["splits"] == ["train"]
    for name, predictor in built["predictors"].items():
        assert manifest["models"][name] == {
            "epoch": predictor.epoch,
            "threshold": predictor.threshold,
            "k": predictor.k,
            "bins": predictor.bins,
        }


def test_a_second_run_predicts_nothing_and_changes_nothing(built):
    calls = {name: count_calls(p) for name, p in built["predictors"].items()}
    before = {p.name: p.read_bytes() for p in built["out"].glob("*.csv")}
    build_demo(built["predictors"], built["out"], **settings(built["paths"]))
    assert all(not c for c in calls.values())
    assert {p.name: p.read_bytes() for p in built["out"].glob("*.csv")} == before


def test_a_write_that_dies_halfway_leaves_no_file_that_looks_finished(tmp_path, monkeypatch):
    path = tmp_path / "m1" / "A" / "2018_01_to_2018_04.npz"

    def dies(file, **arrays):
        file.write_bytes(b"half a file")
        raise OSError("the battery died")

    monkeypatch.setattr(demo.np, "savez_compressed", dies)
    maps = np.zeros((4, 4), dtype=bool)
    with pytest.raises(OSError):
        demo.save_pair(path, maps, maps.astype(np.uint8), maps)
    assert not path.exists()  # a file that exists is a complete file


def test_a_pair_that_is_missing_is_predicted_again_and_nothing_else(built):
    calls = {name: count_calls(p) for name, p in built["predictors"].items()}
    gone = pair_file(built["out"], "m2", "A", (2018, 2), (2018, 5))
    saved = gone.read_bytes()
    gone.unlink()
    build_demo(built["predictors"], built["out"], **settings(built["paths"]))
    assert len(calls["m1"]) == 0 and len(calls["m2"]) == 1
    assert gone.exists()
    with np.load(gone) as again, np.load(built["out"] / "m2" / "A" / gone.name) as same:
        np.testing.assert_array_equal(again["predicted"], same["predicted"])
    assert len(saved) > 0


def test_every_pair_is_read_from_disk_once_however_many_models_there_are(tmp_path, monkeypatch):
    paths = build_data(tmp_path / "data", shape=(TILE, TILE))
    reads = []
    real = demo.read_pair

    def counted(*args):
        reads.append(args)
        return real(*args)

    monkeypatch.setattr(demo, "read_pair", counted)
    out = tmp_path / "demo"
    build_demo(make_predictors(tmp_path), out, **settings(paths))
    assert len(reads) == 2  # two pairs, two models
    build_demo(make_predictors(tmp_path), out, **settings(paths))
    assert len(reads) == 2  # nothing left to predict, so no image is read


def test_a_folder_made_with_other_weights_or_another_cut_off_is_refused(built):
    stale = built["predictors"]["m1"]
    stale.k += 1  # as if the cut-off had been frozen again
    with pytest.raises(ValueError, match=r"demo.*m1"):
        build_demo(built["predictors"], built["out"], **settings(built["paths"]))


def test_a_wrong_number_of_cloud_mask_files_is_refused_before_anything_is_predicted(tmp_path):
    paths = build_data(tmp_path / "data", shape=(TILE, TILE))
    predictors = make_predictors(tmp_path)
    calls = count_calls(predictors["m1"])
    with pytest.raises(ValueError, match="cloud-mask"):
        build_demo(predictors, tmp_path / "demo", **settings(paths, expected_masks=3))
    assert not calls and not (tmp_path / "demo").exists()


def test_a_missing_change_mask_is_found_before_anything_is_predicted(tmp_path):
    paths = build_data(tmp_path / "data", shape=(TILE, TILE))
    next(paths["changes_dir"].rglob("*.npz")).unlink()
    predictors = make_predictors(tmp_path)
    calls = count_calls(predictors["m1"])
    with pytest.raises(FileNotFoundError, match="change mask"):
        build_demo(predictors, tmp_path / "demo", **settings(paths))
    assert not calls


def test_asking_for_pairs_that_do_not_exist_is_an_error_not_an_empty_table(tmp_path):
    paths = build_data(tmp_path / "data", shape=(TILE, TILE))
    with pytest.raises(ValueError, match="no pairs"):
        build_demo(make_predictors(tmp_path), tmp_path / "demo", **settings(paths, gaps=(30,)))


def test_an_unknown_split_is_refused(tmp_path):
    paths = build_data(tmp_path / "data", shape=(TILE, TILE))
    with pytest.raises(ValueError, match="split"):
        build_demo(
            make_predictors(tmp_path), tmp_path / "demo", **settings(paths, splits=("dev",))
        )


# --- the command ------------------------------------------------------------------------------


def test_the_command_loads_each_named_run_and_hands_them_to_the_build(tmp_path, monkeypatch):
    models, reports = save_run(tmp_path, "m1", seed=1)
    save_run(tmp_path, "m2", seed=2)
    got = {}

    def fake_build(predictors, out_dir, **options):
        got.update(predictors=predictors, out_dir=out_dir, options=options)
        return [{}]

    monkeypatch.setattr(demo, "build_demo", fake_build)
    app = typer.Typer()
    app.command()(demo.main)
    result = CliRunner().invoke(
        app,
        [
            "--models", "m1", "--models", "m2",
            "--out-dir", str(tmp_path / "out"),
            "--models-dir", str(models),
            "--reports-dir", str(reports),
            "--splits", "val",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert list(got["predictors"]) == ["m1", "m2"]
    assert got["out_dir"] == tmp_path / "out"
    assert got["options"]["splits"] == ("val",)


def test_the_command_says_what_is_missing_instead_of_a_traceback(tmp_path):
    app = typer.Typer()
    app.command()(demo.main)
    result = CliRunner().invoke(
        app,
        [
            "--models", "nothing-here",
            "--out-dir", str(tmp_path / "out"),
            "--models-dir", str(tmp_path / "models"),
            "--reports-dir", str(tmp_path / "reports"),
        ],
    )  # fmt: skip
    assert result.exit_code == 1
    assert "nothing-here" in result.output
    assert "Traceback" not in result.output
