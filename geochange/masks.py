"""Turn SpaceNet 7 building outlines into change masks.

A change mask is a picture with the size of the image: 1 where a NEW building stands, 0
everywhere else. A building is new between month A and month B when it is present in B and
its ID was first seen after A (the first-appearance rule). A building whose label vanishes for
a month and comes back is therefore not new when it returns.

Outlines come from the `labels_match_pix` folder: their coordinates are image pixels, with x
counting columns to the right and y counting rows downwards, so no map projection is needed.
"""

import json
from pathlib import Path

from rasterio.features import rasterize

from geochange.labels import ID_KEYS, MONTH_RE


def load_polygons(aoi):
    """Read the outlines of one area: [((year, month), {building_id: [geometry, ...]}), ...].

    `aoi` is an area folder that contains labels_match_pix/*.geojson. The list is sorted by
    month. One building can have several polygons, so every ID maps to a list. Features
    without a geometry are skipped. A feature without an ID raises ValueError, because it
    cannot be followed from month to month.
    """
    frames = []
    for path in Path(aoi, "labels_match_pix").glob("*.geojson"):
        match = MONTH_RE.search(path.name)
        if not match:
            continue
        with open(path, encoding="utf-8") as fh:
            collection = json.load(fh)
        buildings = {}
        for feature in collection.get("features", []):
            props = feature.get("properties") or {}
            bid = next((props[k] for k in ID_KEYS if k in props), None)
            if bid is None:
                raise ValueError(f"A feature in {path.name} has no Id, so it cannot be tracked.")
            if feature.get("geometry"):
                buildings.setdefault(bid, []).append(feature["geometry"])
        frames.append(((int(match.group(1)), int(match.group(2))), buildings))
    frames.sort(key=lambda item: item[0])
    return frames


def first_seen(frames):
    """Map each building ID to the first month it appears in, looking at every month of `frames`."""
    first = {}
    for month, buildings in sorted(frames, key=lambda item: item[0]):
        for bid in buildings:
            first.setdefault(bid, month)
    return first


def change_mask(frames, earlier, later, shape):
    """Return a uint8 array of `shape` (rows, columns): 1 on buildings new between two months.

    `frames` is the list from `load_polygons`; `earlier` and `later` are (year, month) pairs.
    A building counts when it is drawn in the `later` month and its first month is after
    `earlier`.
    """
    if not earlier < later:
        raise ValueError(f"`earlier` {earlier} must come before `later` {later}.")
    buildings = dict(frames).get(later)
    if buildings is None:
        raise ValueError(f"No labels for month {later}.")
    first = first_seen(frames)
    shapes = [
        (geometry, 1)
        for bid, geometries in buildings.items()
        if first[bid] > earlier
        for geometry in geometries
    ]
    return rasterize(shapes, out_shape=shape, fill=0, dtype="uint8")
