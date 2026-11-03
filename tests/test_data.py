"""Tests for unpacking the big archive (run on a tiny fake archive)."""

import io
import os
import tarfile

from geochange.dataset import load_valid_months, unpack_archive

AREA = "AREA_A"


def build_archive(path, extra_files=()):
    """A small .tar.gz laid out like the real one: train/<area>/<folder>/<file>."""
    files = {
        f"train/{AREA}/images/global_monthly_2018_01_mosaic_{AREA}.tif": b"jan",
        f"train/{AREA}/images/global_monthly_2018_02_mosaic_{AREA}.tif": b"feb (invalid month)",
        f"train/{AREA}/images/global_monthly_2018_03_mosaic_{AREA}.tif": b"mar",
        f"train/{AREA}/images_masked/global_monthly_2018_01_mosaic_{AREA}.tif": b"decoy",
        f"train/{AREA}/UDM_masks/global_monthly_2018_02_mosaic_{AREA}_UDM.tif": b"mask",
        f"train/{AREA}/labels/global_monthly_2018_01_mosaic_{AREA}_Buildings.geojson": b"{}",
        "train/OTHER/images/global_monthly_2018_01_mosaic_OTHER.tif": b"other area",
    }
    for name in extra_files:
        files[name] = b"x"
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def saved(out):
    return sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file())


def test_unpack_keeps_valid_images_and_all_cloud_masks_only(tmp_path):
    archive, out = tmp_path / "a.tar.gz", tmp_path / "out"
    build_archive(archive)
    result = unpack_archive(archive, out, {AREA}, {AREA: {"2018_01", "2018_03"}})
    assert saved(out) == [
        f"{AREA}/UDM_masks/global_monthly_2018_02_mosaic_{AREA}_UDM.tif",
        f"{AREA}/images/global_monthly_2018_01_mosaic_{AREA}.tif",
        f"{AREA}/images/global_monthly_2018_03_mosaic_{AREA}.tif",
    ]
    assert result["wrote"] == 3 and result["skipped"] == 0 and result["damaged"] is None
    assert result["seen"] == {AREA: {"2018_01", "2018_03"}}


def test_unpack_can_be_repeated_without_rewriting_files(tmp_path):
    archive, out = tmp_path / "a.tar.gz", tmp_path / "out"
    build_archive(archive)
    unpack_archive(archive, out, {AREA}, {AREA: {"2018_01"}})
    again = unpack_archive(archive, out, {AREA}, {AREA: {"2018_01"}})
    assert again["wrote"] == 0 and again["skipped"] == 2  # one image and one cloud mask


def test_unpack_all_months_takes_every_image(tmp_path):
    archive, out = tmp_path / "a.tar.gz", tmp_path / "out"
    build_archive(archive)
    result = unpack_archive(archive, out, {AREA}, valid_months=None)
    assert result["seen"][AREA] == {"2018_01", "2018_02", "2018_03"}


def test_unpack_reports_an_archive_cut_off_inside_a_big_file(tmp_path):
    # Real images are big and do not compress, so a cut-off download ends inside an image.
    archive, out = tmp_path / "a.tar.gz", tmp_path / "out"
    with tarfile.open(archive, "w:gz") as tf:
        big = os.urandom(300_000)
        info = tarfile.TarInfo(f"train/{AREA}/images/global_monthly_2018_04_mosaic_{AREA}.tif")
        info.size = len(big)
        tf.addfile(info, io.BytesIO(big))
    data = archive.read_bytes()
    archive.write_bytes(data[: len(data) // 2])
    result = unpack_archive(archive, out, {AREA}, None)
    assert result["damaged"] is not None


def test_load_valid_months_keeps_only_valid_rows(tmp_path):
    table = tmp_path / "months.csv"
    table.write_text(
        "area,month,valid,labelled_buildings\n"
        "A,2018_01,1,10\nA,2018_02,0,3\nA,2018_03,1,11\nB,2018_01,1,5\n"
    )
    assert load_valid_months(table) == {"A": {"2018_01", "2018_03"}, "B": {"2018_01"}}
