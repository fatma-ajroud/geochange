"""Tests of portal.py: the files the web portal reads, made from demo/ and the images."""

import csv
import json
import math

import numpy as np
from PIL import Image
import pytest
import rasterio
from rasterio.transform import Affine

from geochange.demo import count_pair
from geochange.portal import (
    FLAG_IGNORE,
    FLAG_TRUTH,
    MODEL_FLAGS,
    build_portal,
    centre_lonlat,
    count_flags,
    mercator_to_lonlat,
    pack_flags,
    read_table,
    short_name,
    union_flags,
    unpack_flags,
)

EARTH = 6378137.0  # radius of the sphere of Web Mercator, in metres
B3, H1 = "b3_e60", "h1_e60"


# --- short_name ---------------------------------------------------------------------------------


def test_short_name_keeps_the_two_coordinates():
    assert short_name("L15-0357E-1223N_1429_3296_13") == "0357E-1223N"


def test_short_name_refuses_a_name_without_the_tile_suffix():
    with pytest.raises(ValueError, match="not an area name"):
        short_name("L15-0357E-1223N")


def test_short_name_refuses_a_name_that_is_not_an_area():
    with pytest.raises(ValueError, match="not an area name"):
        short_name("train_12")


# --- mercator_to_lonlat and centre_lonlat -----------------------------------------------------------


def test_the_origin_of_web_mercator_is_longitude_0_latitude_0():
    assert mercator_to_lonlat(0.0, 0.0) == pytest.approx((0.0, 0.0))


def test_a_quarter_turn_east_is_longitude_90():
    lon, lat = mercator_to_lonlat(EARTH * math.pi / 2, 0.0)
    assert lon == pytest.approx(90.0)
    assert lat == pytest.approx(0.0)


def test_latitude_is_taken_from_y_not_from_x():
    y = EARTH * math.log(math.tan(math.pi / 4 + math.radians(40.0) / 2))
    lon, lat = mercator_to_lonlat(0.0, y)
    assert lat == pytest.approx(40.0)
    assert lon == pytest.approx(0.0)


def write_geotiff(
    path, *, x_left, y_top, rows=63, columns=64, bands=4, pixel=4.77, crs="EPSG:3857"
):
    """Write a small image whose bands are smooth and different, so a swap of bands shows."""
    across = np.linspace(0, 255, columns)[None, :].repeat(rows, axis=0)
    down = np.linspace(0, 255, rows)[:, None].repeat(columns, axis=1)
    data = np.stack([across, down, 255 - across, np.full((rows, columns), 255.0)])[:bands]
    data = data.round().astype(np.uint8)
    transform = Affine(pixel, 0, x_left, 0, -pixel, y_top)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=rows,
        width=columns,
        count=bands,
        dtype="uint8",
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data)
    return data


def test_centre_lonlat_reads_the_middle_of_the_image(tmp_path):
    x_left, y_top = EARTH * math.radians(10.0) - 50 * 4.77, 50 * 4.77
    write_geotiff(tmp_path / "a.tif", x_left=x_left, y_top=y_top, rows=100, columns=100)
    lon, lat = centre_lonlat(tmp_path / "a.tif")
    assert lon == pytest.approx(10.0, abs=1e-6)
    assert lat == pytest.approx(0.0, abs=1e-5)


def test_centre_lonlat_refuses_an_image_without_a_coordinate_system(tmp_path):
    path = tmp_path / "b.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=4, width=4, count=3, dtype="uint8"
    ) as dst:
        dst.write(np.zeros((3, 4, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="no coordinate system"):
        centre_lonlat(path)


# --- flags: four maps in one byte -------------------------------------------------------------


def maps(seed=0, shape=(20, 30)):
    rng = np.random.default_rng(seed)
    return {
        "truth": rng.integers(0, 2, shape).astype(np.uint8),
        B3: rng.random(shape) < 0.3,
        H1: rng.random(shape) < 0.4,
        "ignore": rng.random(shape) < 0.1,
    }


def test_the_flag_values_are_four_different_bits():
    values = [FLAG_TRUTH, FLAG_IGNORE, *MODEL_FLAGS.values()]
    assert sorted(values) == [1, 2, 4, 8]


def test_pack_then_unpack_gives_the_maps_back():
    m = maps()
    flags = pack_flags(m["truth"], {B3: m[B3], H1: m[H1]}, m["ignore"])
    assert flags.dtype == np.uint8
    for model in (B3, H1):
        truth, predicted, ignore = unpack_flags(flags, model)
        assert np.array_equal(truth, m["truth"] == 1)
        assert np.array_equal(predicted, m[model])
        assert np.array_equal(ignore, m["ignore"])


def test_each_map_sets_its_own_bit_and_no_other():
    z = np.zeros((2, 2), dtype=bool)
    one = np.array([[True, False], [False, False]])
    assert pack_flags(one.astype(np.uint8), {B3: z, H1: z}, z)[0, 0] == FLAG_TRUTH
    assert pack_flags(z.astype(np.uint8), {B3: one, H1: z}, z)[0, 0] == MODEL_FLAGS[B3]
    assert pack_flags(z.astype(np.uint8), {B3: z, H1: one}, z)[0, 0] == MODEL_FLAGS[H1]
    assert pack_flags(z.astype(np.uint8), {B3: z, H1: z}, one)[0, 0] == FLAG_IGNORE


def test_pack_flags_refuses_maps_of_different_sizes():
    z = np.zeros((2, 2), dtype=bool)
    with pytest.raises(ValueError, match="same size"):
        pack_flags(z.astype(np.uint8), {B3: np.zeros((2, 3), dtype=bool)}, z)


def test_pack_flags_refuses_a_model_it_has_no_bit_for():
    z = np.zeros((2, 2), dtype=bool)
    with pytest.raises(ValueError, match="no flag for the model"):
        pack_flags(z.astype(np.uint8), {"other": z}, z)


def test_truth_must_be_a_0_1_map():
    z = np.zeros((2, 2), dtype=bool)
    with pytest.raises(ValueError, match="0 or 1"):
        pack_flags(np.full((2, 2), 2, dtype=np.uint8), {B3: z}, z)


def test_count_flags_gives_the_same_numbers_as_count_pair():
    for seed in range(5):
        m = maps(seed)
        flags = pack_flags(m["truth"], {B3: m[B3], H1: m[H1]}, m["ignore"])
        for model in (B3, H1):
            assert count_flags(flags, model) == count_pair(m[model], m["truth"], m["ignore"])


def test_union_flags_keeps_a_bit_that_any_step_has():
    a = np.array([[FLAG_TRUTH, 0], [0, 0]], dtype=np.uint8)
    b = np.array([[0, MODEL_FLAGS[B3]], [0, 0]], dtype=np.uint8)
    c = np.array([[FLAG_TRUTH, 0], [FLAG_IGNORE, 0]], dtype=np.uint8)
    union = union_flags([a, b, c])
    assert union.tolist() == [[FLAG_TRUTH, MODEL_FLAGS[B3]], [FLAG_IGNORE, 0]]


def test_a_pixel_that_is_new_in_two_steps_counts_once_in_the_union():
    truth = np.zeros((4, 4), dtype=np.uint8)
    truth[1, 1] = 1
    off = np.zeros((4, 4), dtype=bool)
    step = pack_flags(truth, {B3: off, H1: off}, off)
    assert count_flags(union_flags([step, step]), B3)["true_px"] == 1


def test_a_pixel_ignored_in_one_step_is_left_out_of_the_union_counts():
    truth = np.zeros((4, 4), dtype=np.uint8)
    truth[1, 1] = 1
    on = np.zeros((4, 4), dtype=bool)
    on[1, 1] = True
    off = np.zeros((4, 4), dtype=bool)
    first = pack_flags(truth, {B3: on, H1: off}, off)
    second = pack_flags(np.zeros((4, 4), dtype=np.uint8), {B3: off, H1: off}, on)
    counts = count_flags(union_flags([first, second]), B3)
    assert counts["true_px"] == 0
    assert counts["predicted_px"] == 0
    assert counts["ignored_px"] == 1


def test_union_flags_refuses_nothing_and_different_sizes():
    with pytest.raises(ValueError, match="at least one"):
        union_flags([])
    with pytest.raises(ValueError, match="same size"):
        union_flags([np.zeros((2, 2), dtype=np.uint8), np.zeros((2, 3), dtype=np.uint8)])


# --- build_portal: the whole export on a small made-up world ----------------------------------------

ROWS, COLUMNS = 63, 64
AREAS = {
    "L15-0100E-0200N_1_2_13": {"split": "val", "x_left": 1.0e6, "y_top": 2.0e6},
    "L15-0300E-0400N_3_4_13": {"split": "test", "x_left": -2.0e6, "y_top": 5.0e6},
}
MONTHS = ["2018_01", "2018_02", "2018_03", "2018_04", "2018_05", "2018_06", "2018_07"]
CHAIN = [("2018_01", "2018_04"), ("2018_04", "2018_07")]
OTHER = ("2018_02", "2018_05")  # a pair that is not in the chain
LOW = 0.868, 0.265  # cut-offs of the two networks
POSITIVE = [150, 140]  # positive pixels of the two test areas (the same for both networks)
TP = {B3: [30, 40], H1: [40, 55]}
FP = {B3: 60, H1: 70}


def blobs(rows, columns, boxes):
    mask = np.zeros((rows, columns), dtype=bool)
    for r0, r1, c0, c1 in boxes:
        mask[r0:r1, c0:c1] = True
    return mask


def made_up_pair(area_index, step):
    """Truth and the two predictions of one step: three small buildings, partly found.

    Step 0 has A, B and C; step 1 has A again (the pixels do not change, so a union counts them
    once), a new building E, and C again. B3 finds A and flags a sliver (3 pixels) of B or E, which is not
    enough to find it; the hybrid finds A and B (or E) and adds one flag where nothing is.
    """
    a, b, c, e = (10, 15, 10, 15), (18, 23, 17, 22), (40, 45, 44, 49), (30, 35, 17, 22)
    truth_boxes = [a, b, c] if step == 0 else [a, e, c]
    truth = blobs(ROWS, COLUMNS, truth_boxes).astype(np.uint8)
    ignore = blobs(ROWS, COLUMNS, [(60, 63, 0, 10)] if area_index == 1 else [])
    sliver = (18, 19, 17, 20) if step == 0 else (30, 31, 17, 20)  # 3 of the 25 pixels of B or E
    b3 = blobs(ROWS, COLUMNS, [a, sliver])
    h1 = blobs(ROWS, COLUMNS, [a, b, (0, 3, 0, 3)] if step == 0 else [a, e, (0, 3, 0, 3)])
    return truth, {B3: b3, H1: h1}, ignore


def write_world(root):
    images, demo_dir, reports = root / "images", root / "demo", root / "reports"
    pairs_rows, area_rows = [], []
    for index, (area, info) in enumerate(AREAS.items()):
        for month in MONTHS:
            path = images / area / "images" / f"global_monthly_{month}_mosaic_{area}.tif"
            write_geotiff(
                path, x_left=info["x_left"], y_top=info["y_top"], rows=ROWS, columns=COLUMNS
            )
        area_rows.append(
            {
                "area": area,
                "split": info["split"],
                "pixel_m2": 20.0 + index,
                "pairs": 3,
                "timeline_pairs": 2,
                "timeline_start": "2018_01",
                "timeline_end": "2018_07",
            }
        )
        for model in (B3, H1):
            for step, (earlier, later) in enumerate([*CHAIN, OTHER]):
                truth, predicted, ignore = made_up_pair(index, step if step < 2 else 0)
                folder = demo_dir / model / area
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    folder / f"{earlier}_to_{later}.npz",
                    predicted=predicted[model],
                    truth=truth,
                    ignore=ignore,
                )
                counts = count_pair(predicted[model], truth, ignore)
                pixel_m2 = 20.0 + index
                pairs_rows.append(
                    {
                        "model": model,
                        "area": area,
                        "split": info["split"],
                        "earlier": earlier,
                        "later": later,
                        "in_timeline": int((earlier, later) in CHAIN),
                        **counts,
                        "ignored_share": counts["ignored_px"] / (ROWS * COLUMNS),
                        "predicted_m2": counts["predicted_px"] * pixel_m2,
                        "true_m2": counts["true_px"] * pixel_m2,
                    }
                )
    demo_dir.mkdir(exist_ok=True)
    write_csv(demo_dir / "pairs.csv", pairs_rows)
    write_csv(demo_dir / "areas.csv", area_rows)
    (demo_dir / "manifest.json").write_text(
        json.dumps(
            {
                "gaps": [3],
                "splits": ["val", "test"],
                "tile": 64,
                "patch": 16,
                "models": {
                    B3: {"epoch": 42, "threshold": LOW[0], "k": 868, "bins": 1000},
                    H1: {"epoch": 53, "threshold": LOW[1], "k": 265, "bins": 1000},
                },
            }
        )
    )
    write_reports(reports, test_areas=list(AREAS))
    return images, demo_dir, reports


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_reports(reports, *, test_areas):
    for model, cutoff, epoch in ((B3, LOW[0], 42), (H1, LOW[1], 53)):
        folder = reports / model
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, area in enumerate(test_areas):
            positive = POSITIVE[i]
            tp = TP[model][i]
            fp, fn = FP[model], positive - tp
            rows.append(
                {
                    "split": "test",
                    "mode": "model",
                    "area": area,
                    "threshold": cutoff,
                    "positive_px": positive,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": tp / (tp + fp),
                    "recall": tp / (tp + fn),
                    "f1": 2 * tp / (2 * tp + fp + fn),
                    "iou": tp / (tp + fp + fn),
                }
            )
        score = {"precision": 0.3, "recall": 0.2, "f1": 0.24, "iou": 0.14}
        document = {
            "split": "test",
            "name": model,
            "epoch": epoch,
            "threshold": cutoff,
            "val": {**score, "f1": 0.33, "threshold": cutoff, "epoch": epoch},
            **score,
            "tp": sum(r["tp"] for r in rows),
            "fp": sum(r["fp"] for r in rows),
            "fn": sum(r["fn"] for r in rows),
            "patches": 4,
            "areas": len(test_areas),
        }
        (folder / f"{model}_test.json").write_text(json.dumps(document))
        write_csv(folder / f"{model}_test_areas.csv", rows)


@pytest.fixture
def world(tmp_path):
    images, demo_dir, reports = write_world(tmp_path)
    return {
        "images": images,
        "demo": demo_dir,
        "reports": reports,
        "out": tmp_path / "portal" / "data",
        "tmp": tmp_path,
    }


def export(world, **options):
    return build_portal(world["demo"], world["images"], world["reports"], world["out"], **options)


def test_the_export_writes_the_files_the_page_reads(world):
    export(world)
    out = world["out"]
    assert (out / "areas.json").exists()
    assert (out / "scores.json").exists()
    for area in AREAS:
        short = short_name(area)
        for month in ("2018_01", "2018_04", "2018_07"):
            assert (out / "images" / short / f"{month}.jpg").exists()
        assert (out / "flags" / short / "2018_01_2018_04.png").exists()
        assert (out / "flags" / short / "2018_04_2018_07.png").exists()
        assert (out / "flags" / short / "whole.png").exists()
    # images of months that no step of the chain uses are not exported
    assert not (out / "images" / "0100E-0200N" / "2018_02.jpg").exists()


def test_the_export_makes_no_game_files(world):
    export(world)
    assert not (world["out"] / "game.json").exists()
    assert not (world["out"] / "game").exists()


def test_areas_json_describes_each_area_and_its_steps(world):
    export(world)
    data = json.loads((world["out"] / "areas.json").read_text())
    assert [m["id"] for m in data["models"]] == [B3, H1]
    assert data["models"][0]["threshold"] == LOW[0]
    first, second = data["areas"]
    assert first["id"] == "L15-0100E-0200N_1_2_13"
    assert first["short"] == "0100E-0200N"
    assert first["split"] == "val"
    assert first["pixel_m2"] == pytest.approx(20.0)
    assert (first["width"], first["height"]) == (COLUMNS, ROWS)
    assert first["months"] == ["2018_01", "2018_04", "2018_07"]
    assert [(s["earlier"], s["later"]) for s in first["steps"]] == CHAIN
    assert first["lon"] == pytest.approx(math.degrees(1.0e6 / EARTH) + 0.0, abs=0.01)
    assert second["split"] == "test"


def test_the_coordinates_are_the_middle_of_the_image(world):
    export(world)
    first = json.loads((world["out"] / "areas.json").read_text())["areas"][0]
    x = 1.0e6 + COLUMNS * 4.77 / 2
    y = 2.0e6 - ROWS * 4.77 / 2
    lon, lat = mercator_to_lonlat(x, y)
    assert first["lon"] == pytest.approx(lon, abs=1e-4)
    assert first["lat"] == pytest.approx(lat, abs=1e-4)


def test_every_step_repeats_the_counts_of_pairs_csv(world):
    export(world)
    data = json.loads((world["out"] / "areas.json").read_text())
    with open(world["demo"] / "pairs.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    checked = 0
    for area in data["areas"]:
        for step in area["steps"]:
            for model, counts in step["models"].items():
                (row,) = [
                    r
                    for r in rows
                    if (r["model"], r["area"], r["earlier"], r["later"])
                    == (model, area["id"], step["earlier"], step["later"])
                ]
                assert counts["predicted_px"] == int(row["predicted_px"])
                assert counts["tp"] == int(row["tp"])
                assert counts["fp"] == int(row["fp"])
                assert counts["fn"] == int(row["fn"])
                assert step["truth_px"] == int(row["true_px"])
                assert step["ignored_px"] == int(row["ignored_px"])
                checked += 1
    assert checked == 2 * 2 * 2  # areas x steps x models


def test_the_total_so_far_counts_a_pixel_once(world):
    export(world)
    first = json.loads((world["out"] / "areas.json").read_text())["areas"][0]
    union = np.zeros((ROWS, COLUMNS), dtype=bool)
    for step in range(2):
        union |= made_up_pair(0, step)[0] == 1
    # A and C are new in both steps, B only in the first and E only in the second:
    # four buildings of 25 pixels, 100 in all, not the 150 that adding the steps would give
    assert int(union.sum()) == 100
    assert first["steps"][-1]["cum"]["truth_px"] == 100
    assert first["steps"][0]["cum"]["truth_px"] == first["steps"][0]["truth_px"] == 75
    assert first["whole"]["counts"] == first["steps"][-1]["cum"]


def test_the_flags_image_holds_exactly_the_packed_maps(world):
    export(world)
    flags = np.array(Image.open(world["out"] / "flags" / "0100E-0200N" / "2018_01_2018_04.png"))
    truth, predicted, ignore = made_up_pair(0, 0)
    expected = pack_flags(truth, predicted, ignore)
    assert flags.dtype == np.uint8
    assert np.array_equal(flags, expected)


def test_the_whole_flags_image_is_the_union_of_the_steps(world):
    export(world)
    folder = world["out"] / "flags" / "0300E-0400N"
    steps = [np.array(Image.open(folder / f"{e}_{l}.png")) for e, l in CHAIN]
    whole = np.array(Image.open(folder / "whole.png"))
    assert np.array_equal(whole, steps[0] | steps[1])


def test_exported_pictures_keep_the_size_of_the_image(world):
    export(world)
    picture = Image.open(world["out"] / "images" / "0100E-0200N" / "2018_04.jpg")
    assert picture.size == (COLUMNS, ROWS)
    assert picture.mode == "RGB"


def test_the_picture_is_the_three_colour_bands_of_the_image(world):
    export(world, jpeg_quality=95)
    area = "L15-0100E-0200N_1_2_13"
    with rasterio.open(
        world["images"] / area / "images" / f"global_monthly_2018_04_mosaic_{area}.tif"
    ) as src:
        expected = np.moveaxis(src.read([1, 2, 3]), 0, -1).astype(int)
    got = np.array(Image.open(world["out"] / "images" / "0100E-0200N" / "2018_04.jpg")).astype(int)
    assert (
        np.abs(got - expected).mean() < 6
    )  # JPEG changes values a little; a swap of bands would not pass


def test_scores_come_from_the_report_files(world):
    export(world)
    scores = json.loads((world["out"] / "scores.json").read_text())
    b3 = scores["models"][B3]
    assert b3["test"]["f1"] == pytest.approx(0.24)
    assert b3["val"]["f1"] == pytest.approx(0.33)
    assert b3["epoch"] == 42
    assert b3["threshold"] == LOW[0]
    assert b3["test"]["areas"] == 2


def test_the_largest_test_area_is_named_with_and_without_it(world):
    export(world)
    scores = json.loads((world["out"] / "scores.json").read_text())
    big = scores["largest_area"]
    assert big["area"] == "L15-0100E-0200N_1_2_13"
    assert big["short"] == "0100E-0200N"
    assert big["share"] == pytest.approx(150 / 290)
    # without it only the other area is left: tp, fp, fn of that area for each network
    assert big["f1_without"][B3] == pytest.approx(2 * 40 / (2 * 40 + 60 + 100))
    assert big["f1_without"][H1] == pytest.approx(2 * 55 / (2 * 55 + 70 + 85))
    assert big["f1"][B3] == pytest.approx(2 * 30 / (2 * 30 + 60 + 120))
    assert big["f1"][H1] == pytest.approx(2 * 40 / (2 * 40 + 70 + 110))


def test_networks_that_disagree_on_the_positive_pixels_stop_the_export(world):
    path = world["reports"] / H1 / f"{H1}_test_areas.csv"
    rows = read_table(path)
    rows[0]["positive_px"] = "999"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="positive pixels"):
        export(world)
    assert not world["out"].exists()


def test_a_count_that_disagrees_with_pairs_csv_stops_the_export(world):
    rows = read_table(world["demo"] / "pairs.csv")
    rows[0]["tp"] = str(int(rows[0]["tp"]) + 1)
    write_csv(world["demo"] / "pairs.csv", rows)
    with pytest.raises(ValueError, match="disagrees with pairs.csv"):
        export(world)
    assert not world["out"].exists()


def test_per_area_counts_that_do_not_add_up_to_the_report_stop_the_export(world):
    path = world["reports"] / B3 / f"{B3}_test.json"
    document = json.loads(path.read_text())
    document["tp"] += 1
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="do not add up"):
        export(world)
    assert not world["out"].exists()


def test_a_missing_image_stops_the_export_before_anything_is_written(world):
    area = "L15-0300E-0400N_3_4_13"
    (world["images"] / area / "images" / f"global_monthly_2018_07_mosaic_{area}.tif").unlink()
    with pytest.raises(FileNotFoundError, match="2018_07"):
        export(world)
    assert not world["out"].exists()


def test_reports_made_with_another_cutoff_stop_the_export(world):
    path = world["reports"] / B3 / f"{B3}_test.json"
    document = json.loads(path.read_text())
    document["threshold"] = 0.5
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="another cut-off"):
        export(world)
    assert not world["out"].exists()


def test_a_second_run_gives_the_same_files(world):
    export(world)
    first = {
        p.relative_to(world["out"]): p.read_bytes() for p in world["out"].rglob("*") if p.is_file()
    }
    export(world)
    second = {
        p.relative_to(world["out"]): p.read_bytes() for p in world["out"].rglob("*") if p.is_file()
    }
    assert first == second


def test_a_folder_of_an_earlier_export_is_replaced_not_mixed(world):
    export(world)
    stale = world["out"] / "images" / "9999E-9999N" / "old.jpg"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    export(world)
    assert not stale.exists()


def test_two_networks_with_different_answer_keys_stop_the_export(world):
    area = "L15-0100E-0200N_1_2_13"
    path = world["demo"] / H1 / area / "2018_01_to_2018_04.npz"
    with np.load(path) as stored:
        arrays = {key: stored[key] for key in stored.files}
    arrays["truth"] = arrays["truth"].copy()
    arrays["truth"][0, 0] = 1 - arrays["truth"][0, 0]
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="answer key"):
        export(world)
    assert not world["out"].exists()


def test_an_image_of_another_size_than_its_maps_stops_the_export(world):
    area = "L15-0100E-0200N_1_2_13"
    path = world["images"] / area / "images" / f"global_monthly_2018_04_mosaic_{area}.tif"
    write_geotiff(path, x_left=1.0e6, y_top=2.0e6, rows=ROWS + 1, columns=COLUMNS)
    with pytest.raises(ValueError, match="its maps are"):
        export(world)
    assert not world["out"].exists()


def test_a_stopped_export_leaves_no_half_built_folder(world):
    rows = read_table(world["demo"] / "pairs.csv")
    rows[0]["tp"] = str(int(rows[0]["tp"]) + 1)
    write_csv(world["demo"] / "pairs.csv", rows)
    with pytest.raises(ValueError):
        export(world)
    assert not world["out"].with_name("data.part").exists()
