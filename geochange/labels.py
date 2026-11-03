"""Read SpaceNet 7 building labels and apply the label-dropout rule.

Standard library only, with no side effects on import, so everything here is easy to test.

Key ideas
    * One area (AOI) has about 24 monthly label files (labels_match_pix/*.geojson).
    * Each building has a persistent ID. A building counts as NEW only in the first month
      its ID appears ("first-appearance rule"), because labels sometimes vanish under
      clouds and come back later.
    * A month is INVALID when more than `tol` of the buildings that exist both before and
      after it are missing from its labels (a label dropout, usually clouds).
"""

from collections import defaultdict
import glob
import json
import os
import re
import statistics

TILE_PIXELS = 1024 * 1024
ID_KEYS = ("Id", "id", "ID", "building_id")
VANISH_SHARE = 0.05  # flag a frame when more than 5% of the previous frame's buildings are missing
MONTH_RE = re.compile(r"global_monthly_(\d{4})_(\d{2})")


def month_key(year, month):
    """Format a (year, month) pair the way file names and tables write it: 2018_06."""
    return f"{year:04d}_{month:02d}"


def ring_area(ring):
    """Area of one polygon ring (list of (x, y) points) by the shoelace formula."""
    total = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def geometry_area(geom):
    """Area of a GeoJSON Polygon or MultiPolygon, holes subtracted. Other types give 0."""
    kind = geom.get("type")
    coords = geom.get("coordinates") or []
    if kind == "Polygon":
        polygons = [coords]
    elif kind == "MultiPolygon":
        polygons = coords
    else:
        return 0.0
    area = 0.0
    for rings in polygons:
        if not rings:
            continue
        pts = [[tuple(p[:2]) for p in r] for r in rings]
        area += ring_area(pts[0]) - sum(ring_area(r) for r in pts[1:])
    return area


def load_frames(aoi):
    """Return ([((year, month), {building_id: area_px})], number_of_features_without_id).

    `aoi` is one area folder that contains labels_match_pix/*.geojson. Frames are sorted
    by month.
    """
    files = glob.glob(os.path.join(aoi, "labels_match_pix", "*.geojson"))
    frames, missing_ids = [], 0
    for path in files:
        match = MONTH_RE.search(os.path.basename(path))
        if not match:
            continue
        with open(path) as fh:
            collection = json.load(fh)
        buildings = {}
        for i, feature in enumerate(collection.get("features", [])):
            props = feature.get("properties") or {}
            bid = next((props[k] for k in ID_KEYS if k in props), None)
            if bid is None:
                bid = f"noid_{i}"
                missing_ids += 1
            buildings[bid] = buildings.get(bid, 0.0) + geometry_area(feature.get("geometry") or {})
        frames.append(((int(match.group(1)), int(match.group(2))), buildings))
    frames.sort(key=lambda item: item[0])
    return frames, missing_ids


def frame_validity(frames, tol=VANISH_SHARE):
    """Return one True/False per frame: False marks a label dropout.

    Take the buildings that exist both before AND after a frame (first appearance earlier,
    last appearance later). If more than `tol` of them are missing in the frame, the frame
    is invalid. This catches dropouts without being fooled by fast growth. The first and
    last frames cannot be judged this way and stay valid.
    """
    n = len(frames)
    first, last = {}, {}
    for i, (_, buildings) in enumerate(frames):
        for bid in buildings:
            first.setdefault(bid, i)
            last[bid] = i
    valid = [True] * n
    for i in range(1, n - 1):
        buildings = frames[i][1]
        sandwiched = [k for k in first if first[k] < i < last[k]]
        if sandwiched:
            missing = sum(1 for k in sandwiched if k not in buildings)
            if missing / len(sandwiched) > tol:
                valid[i] = False
    return valid


def month_index(month):
    """Months counted from year 0, so a calendar gap is a simple subtraction.

    `month` is a (year, month) pair. December 2018 gives 24228 and January 2019 gives
    24229, so they differ by 1 even though the year changes.
    """
    year, mon = month
    return year * 12 + mon


def pairs_at_gap(frames, valid, gap):
    """(earlier, later) frame positions exactly `gap` calendar months apart, both valid."""
    position = {month_index(month): i for i, (month, _) in enumerate(frames)}
    pairs = []
    for later, (month, _) in enumerate(frames):
        earlier = position.get(month_index(month) - gap)
        if earlier is not None and valid[earlier] and valid[later]:
            pairs.append((earlier, later))
    return pairs


def find_areas(root):
    """Find every folder under `root` that contains labels_match_pix/, sorted by path."""
    areas = []
    for folder, dirs, _ in os.walk(root):
        if "labels_match_pix" in dirs:
            areas.append(folder)
            dirs[:] = [d for d in dirs if d != "labels_match_pix"]
    return sorted(areas)


def _median(values):
    return statistics.median(values) if values else 0


def analyse(aoi, gaps, tol=VANISH_SHARE):
    """One summary row (a dict) for one area, or None if it has fewer than 6 frames."""
    frames, _ = load_frames(aoi)
    n = len(frames)
    if n < 6:
        return None
    first = {}
    for i, (_, b) in enumerate(frames):
        for bid in b:
            first.setdefault(bid, i)
    valid = frame_validity(frames, tol)

    areas = [v for _, b in frames for v in b.values() if v > 0]
    presence = {}
    for i, (_, b) in enumerate(frames):
        for bid in b:
            presence.setdefault(bid, []).append(i)
    flicker = sum(1 for v in presence.values() if v[-1] - v[0] + 1 != len(v))

    row = {
        "area": os.path.basename(os.path.abspath(aoi)),
        "frames": n,
        "valid_frames": sum(valid),
        "footprint_px": round(_median(areas)),
        "flicker_pct": round(100 * flicker / max(1, len(presence))),
    }
    first_valid = valid.index(True) if any(valid) else 0
    row["distinct_new"] = sum(1 for k in first if first[k] > first_valid and valid[first[k]])
    for g in gaps:
        counts, pixels = [], []
        for j, i in pairs_at_gap(frames, valid, g):
            new = [k for k in frames[i][1] if first[k] > j]
            counts.append(len(new))
            pixels.append(sum(frames[i][1][k] for k in new))
        row[f"pairs_g{g}"] = len(counts)
        row[f"new_g{g}"] = round(_median(counts))
        row[f"px_g{g}"] = round(_median(pixels))
        row[f"with_new_g{g}"] = sum(1 for c in counts if c > 0)
    return row


def describe_area(aoi, gaps=(1, 3, 6), echo=print):
    """Print a plain-text report for ONE area: label flicker, dropout frames, new buildings."""
    frames, missing_ids = load_frames(aoi)
    if not frames:
        raise FileNotFoundError(
            f"No labels_match_pix/*.geojson files found under {aoi}. Check the folder path."
        )
    n = len(frames)
    name = os.path.basename(os.path.abspath(aoi))
    echo(f"AOI {name}: {n} labelled frames, {frames[0][0]} to {frames[-1][0]}")
    if missing_ids:
        echo(
            f"WARNING: {missing_ids} features had no ID property, so tracking labels are unreliable"
        )

    counts = [len(b) for _, b in frames]
    echo(f"buildings per frame: first {counts[0]}, last {counts[-1]}, max {max(counts)}")

    areas = sorted(v for _, b in frames for v in b.values() if v > 0)
    if areas:

        def q(p):
            return areas[int(p * (len(areas) - 1))]

        echo(
            f"footprint size in pixels: median {q(0.5):.0f}, p10 {q(0.1):.0f}, p90 {q(0.9):.0f} "
            f"(one pixel is roughly 4 m on a side, about 16 square metres)"
        )

    first = {}
    presence = defaultdict(list)
    for i, (_, b) in enumerate(frames):
        for bid in b:
            first.setdefault(bid, i)
            presence[bid].append(i)
    flicker = sum(1 for v in presence.values() if v[-1] - v[0] + 1 != len(v))
    echo(
        f"IDs that vanish and later reappear (label flicker): {flicker} of {len(presence)} "
        f"({100 * flicker / len(presence):.0f}%)"
    )

    images = glob.glob(os.path.join(aoi, "images", "*.tif"))
    udm = glob.glob(os.path.join(aoi, "UDM_masks", "*"))
    echo(f"images found: {len(images)}   UDM mask files found: {len(udm)}")

    echo("\nFrames where many labels vanish compared with the previous frame:")
    flagged = 0
    for i in range(1, n):
        prev, cur = frames[i - 1][1], frames[i][1]
        lost = sum(1 for k in prev if k not in cur)
        if prev and lost / len(prev) > VANISH_SHARE:
            flagged += 1
            echo(
                f"  {frames[i][0]}: {lost} of {len(prev)} buildings missing "
                f"({100 * lost / len(prev):.0f}%)"
            )
    if not flagged:
        echo("  none")
    valid = frame_validity(frames)
    for gap in gaps:
        rows = []
        for j, i in pairs_at_gap(frames, valid, gap):
            before, after = frames[j][1], frames[i][1]
            naive = [k for k in after if k not in before]
            real = [k for k in after if first[k] > j]
            gone = [k for k in before if k not in after]
            rows.append((len(naive), len(real), len(gone), sum(after[k] for k in real)))
        if not rows:
            echo(f"\nGap of {gap} month(s): no valid image pairs")
            continue
        with_new = sum(1 for r in rows if r[1] > 0)
        px_med = statistics.median(r[3] for r in rows)
        echo(f"\nGap of {gap} month(s): {len(rows)} image pairs")
        echo(
            f"  pairs with at least one new building (first-appearance rule): "
            f"{with_new} ({100 * with_new / len(rows):.0f}%)"
        )
        echo(
            f"  new buildings per pair, first-appearance rule: median "
            f"{statistics.median(r[1] for r in rows):.0f}, max {max(r[1] for r in rows)}"
        )
        echo(
            f"  new buildings per pair, naive ID difference:   median "
            f"{statistics.median(r[0] for r in rows):.0f}, max {max(r[0] for r in rows)}"
        )
        echo(
            f"  positive pixels per tile (first-appearance): median {px_med:.0f} px "
            f"= {100 * px_med / TILE_PIXELS:.3f}% of the tile, max "
            f"{100 * max(r[3] for r in rows) / TILE_PIXELS:.3f}%"
        )
        echo(
            f"  buildings that disappear per pair: median "
            f"{statistics.median(r[2] for r in rows):.0f}, max {max(r[2] for r in rows)}"
        )
