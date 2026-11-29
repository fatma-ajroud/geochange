"""A toy area on disk, shared by the tests of the loader and of the survey."""

import json

import numpy as np
import rasterio
from rasterio.transform import from_origin

from geochange.loader import PatchDataset, build_change_masks
from geochange.pairs import pairs_for_split

TILE = 8
PATCH = 4
PER_TILE = (TILE // PATCH) ** 2  # 4 patches per tile


# --- a toy area on disk --------------------------------------------------------------------
#
# Area "A" is in the train split and has valid months 2018_01 to 2018_05, so with a gap of
# 3 months it has two pairs: (01, 04) and (02, 05), listed in that order.
#   building 1 (rows 0-1, cols 0-1)  drawn in every month: never new
#   building 2 (rows 4-5, cols 4-5)  first appears in month 3: new in both pairs
#   building 3 (rows 4-5, cols 0-1)  drawn in month 5 only: new in the second pair only
# Month m has the pixel value 10*m + 3*row + column in colour band 0, and one more per band.
# Two cloud masks exist: month 1 flags pixel (1, 5), month 4 flags pixel (6, 1).


def square(x, y, size=2.0):
    ring = [[x, y], [x + size, y], [x + size, y + size], [x, y + size], [x, y]]
    return {"type": "Polygon", "coordinates": [ring]}


BUILDINGS = {
    1: {month: [square(0, 0)] for month in range(1, 6)},
    2: {month: [square(4, 4)] for month in (3, 4, 5)},
    3: {5: [square(0, 4)]},
}


def write_tif(path, bands):
    bands = np.asarray(bands, dtype=np.uint8)
    count, rows, columns = bands.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=rows,
        width=columns,
        count=count,
        dtype="uint8",
        transform=from_origin(0, rows, 1, 1),
    ) as dst:
        dst.write(bands)


def pixels(month, shape):
    rows, columns = np.indices(shape)
    return 10 * month + 3 * rows + columns


def write_toy_area(root, shape=(TILE, TILE)):
    """Write the toy area under `root` and return its paths."""
    images, labels = root / "images", root / "labels"
    for month in range(1, 6):
        base = pixels(month, shape)
        bands = [base, base + 1, base + 2, np.full(shape, 255)]
        write_tif(images / "A" / "images" / f"global_monthly_2018_{month:02d}_mosaic_A.tif", bands)
        features = [
            {"type": "Feature", "properties": {"Id": bid}, "geometry": polygon}
            for bid, by_month in BUILDINGS.items()
            for polygon in by_month.get(month, [])
        ]
        folder = labels / "A" / "labels_match_pix"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"global_monthly_2018_{month:02d}_mosaic_A_Buildings.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": features})
        )
    for month, (row, column) in {1: (1, 5), 4: (6, 1)}.items():
        udm = np.zeros(shape, dtype=np.uint8)
        udm[row, column] = 255
        name = f"global_monthly_2018_{month:02d}_mosaic_A_UDM.tif"
        write_tif(images / "A" / "UDM_masks" / name, [udm])
    valid = root / "valid.csv"
    valid.write_text(
        "area,month,valid,labelled_buildings\n"
        + "".join(f"A,2018_{month:02d},1,3\n" for month in range(1, 6))
    )
    split = root / "split.csv"
    split.write_text("area,tile_x,split\nA,1,train\n")
    return {
        "images_dir": images,
        "labels_dir": labels,
        "valid_months_path": valid,
        "split_path": split,
    }


def toy_pairs(toy):
    return pairs_for_split("train", toy["valid_months_path"], toy["split_path"], gaps=(3,))


def build_data(root, shape=(TILE, TILE)):
    """Write the toy area, draw its change masks, and return the paths a PatchDataset needs."""
    toy = write_toy_area(root, shape)
    changes = root / "changes"
    build_change_masks(toy_pairs(toy), toy["images_dir"], toy["labels_dir"], changes)
    return {
        "images_dir": toy["images_dir"],
        "changes_dir": changes,
        "valid_months_path": toy["valid_months_path"],
        "split_path": toy["split_path"],
    }


def open_dataset(paths, **options):
    settings = {"gaps": (3,), "tile": TILE, "patch": PATCH, "expected_masks": 2}
    settings.update(options)
    return PatchDataset("train", **paths, **settings)


def expected_image(month, shape):
    image = np.zeros((3, TILE, TILE), dtype=np.float32)
    rows, columns = shape
    for band in range(3):
        image[band, :rows, :columns] = (pixels(month, shape) + band) / 255
    return image


def expected_change(pair):
    change = np.zeros((TILE, TILE), dtype=np.uint8)
    change[4:6, 4:6] = 1
    if pair == 1:
        change[4:6, 0:2] = 1
    return change


def expected_ignore(pair, shape):
    ignore = np.zeros((TILE, TILE), dtype=bool)
    if pair == 0:
        ignore[1, 5] = True
        ignore[6, 1] = True
    ignore[shape[0] :, :] = True
    ignore[:, shape[1] :] = True
    return ignore


def stitch(dataset, pair, key):
    """Put the patches of one pair back together into a whole tile."""
    first = dataset[pair * PER_TILE][key]
    tile = np.zeros(first.shape[:-2] + (TILE, TILE), dtype=first.dtype)
    for index in range(pair * PER_TILE, (pair + 1) * PER_TILE):
        item = dataset[index]
        row, column = item["row"], item["column"]
        tile[..., row : row + PATCH, column : column + PATCH] = item[key]
    return tile
