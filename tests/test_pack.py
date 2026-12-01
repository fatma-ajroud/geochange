"""Packing the images and change masks of the train and val areas for an upload to Kaggle."""

import zipfile

import numpy as np
import pytest
from toy import build_data, open_dataset

from geochange.pack import count_masks, files_to_pack, write_zip


def make_world(tmp_path):
    """The toy area A (train) plus areas V (val) and T (test) with a few dummy files each."""
    paths = build_data(tmp_path)
    images, changes = paths["images_dir"], paths["changes_dir"]
    for area, month in (("V", "2018_02"), ("T", "2018_03")):
        for folder, name in (
            (images / area / "images", f"global_monthly_{month}_mosaic_{area}.tif"),
            (
                images / area / "UDM_masks",
                f"global_monthly_{month}_mosaic_{area}_UDM.tif",
            ),
            (changes / area, f"{month}_to_2018_06.npz"),
        ):
            folder.mkdir(parents=True)
            (folder / name).write_bytes(area.encode() * 10)
    split = tmp_path / "all_split.csv"
    split.write_text("area,tile_x,split\nA,1,train\nV,2,val\nT,3,test\n")
    paths["split_path"] = split
    return paths


def pack(paths, **options):
    return files_to_pack(
        paths["split_path"], paths["images_dir"], paths["changes_dir"], **options
    )


def names(files):
    return sorted(name for _, name in files)


def test_the_train_area_brings_its_images_cloud_masks_and_change_masks(tmp_path):
    paths = make_world(tmp_path)
    got = names(pack(paths, splits=("train",)))
    images = [
        f"images/A/images/global_monthly_2018_{m:02d}_mosaic_A.tif" for m in range(1, 6)
    ]
    masks = [
        f"images/A/UDM_masks/global_monthly_2018_{m:02d}_mosaic_A_UDM.tif"
        for m in (1, 4)
    ]
    changes = ["changes/A/2018_01_to_2018_04.npz", "changes/A/2018_02_to_2018_05.npz"]
    assert got == sorted(images + masks + changes)


def test_train_and_val_are_packed_by_default_and_the_test_areas_never(tmp_path):
    paths = make_world(tmp_path)
    got = names(pack(paths))
    assert any(name.startswith("images/V/") for name in got)
    assert any(name.startswith("changes/V/") for name in got)
    assert not any("/T/" in name for name in got)


def test_the_test_split_is_refused_even_when_asked_for(tmp_path):
    paths = make_world(tmp_path)
    with pytest.raises(ValueError, match="test"):
        pack(paths, splits=("train", "test"))


def test_every_source_exists_and_every_name_is_unique(tmp_path):
    files = pack(make_world(tmp_path))
    assert all(source.is_file() for source, _ in files)
    assert len({name for _, name in files}) == len(files)


def test_an_area_without_change_masks_is_an_error_that_names_it(tmp_path):
    paths = make_world(tmp_path)
    for file in (paths["changes_dir"] / "V").iterdir():
        file.unlink()
    (paths["changes_dir"] / "V").rmdir()
    with pytest.raises(FileNotFoundError, match="V"):
        pack(paths)


def test_an_area_without_images_is_an_error_that_names_it(tmp_path):
    paths = make_world(tmp_path)
    for file in (paths["images_dir"] / "V" / "images").iterdir():
        file.unlink()
    with pytest.raises(FileNotFoundError, match="V"):
        pack(paths)


def test_cloud_masks_are_counted_for_the_expected_masks_option(tmp_path):
    paths = make_world(tmp_path)
    assert count_masks(pack(paths)) == 3  # two for A, one for V
    assert count_masks(pack(paths, splits=("train",))) == 2


def test_the_zip_holds_every_file_unchanged_under_its_archive_name(tmp_path):
    files = pack(make_world(tmp_path))
    archive = tmp_path / "out" / "data.zip"
    write_zip(files, archive)
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == names(files)
        for source, name in files:
            assert z.read(name) == source.read_bytes()
        assert {info.compress_type for info in z.infolist()} == {zipfile.ZIP_STORED}
    assert not list(archive.parent.glob("*.tmp"))


def test_a_zip_that_dies_half_way_leaves_no_zip_behind(tmp_path, monkeypatch):
    files = pack(make_world(tmp_path))
    archive = tmp_path / "data.zip"
    calls = {"n": 0}
    real = zipfile.ZipFile.write

    def dying(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk full")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "write", dying)
    with pytest.raises(OSError):
        write_zip(files, archive)
    assert not archive.exists()
    assert not list(tmp_path.glob("*.tmp"))  # and no half-written file either


def test_a_dataset_opened_on_the_unpacked_zip_serves_the_same_patches(tmp_path):
    paths = make_world(tmp_path)
    files = pack(paths, splits=("train",))
    archive = tmp_path / "data.zip"
    write_zip(files, archive)
    unpacked = tmp_path / "kaggle" / "input"
    with zipfile.ZipFile(archive) as z:
        z.extractall(unpacked)
    original = open_dataset(paths, expected_masks=4)  # A, V and T all sit on disk
    moved = open_dataset(
        {
            **paths,
            "images_dir": unpacked / "images",
            "changes_dir": unpacked / "changes",
        },
        expected_masks=count_masks(files),
    )
    assert len(moved) == len(original) > 0
    for index in range(len(original)):
        for key in ("image_a", "image_b", "change", "ignore"):
            np.testing.assert_array_equal(moved[index][key], original[index][key])
