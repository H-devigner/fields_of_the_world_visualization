from __future__ import annotations

import argparse
import json
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq


@dataclass(frozen=True)
class BBox:
    minx: float
    miny: float
    maxx: float
    maxy: float

    def as_list(self) -> list[float]:
        return [self.minx, self.miny, self.maxx, self.maxy]

    def as_dict(self) -> dict[str, float]:
        return {
            "minx": self.minx,
            "miny": self.miny,
            "maxx": self.maxx,
            "maxy": self.maxy,
        }


def read_geo_metadata(parquet_path: str | Path) -> dict[str, Any]:
    parquet_file = pq.ParquetFile(parquet_path)
    metadata = parquet_file.metadata.metadata or {}
    raw_geo = metadata.get(b"geo")
    if raw_geo is None:
        raise ValueError(f"No GeoParquet metadata found in {parquet_path}")
    return json.loads(raw_geo.decode("utf-8"))


def _iter_positions(coords: Any):
    if isinstance(coords, (list, tuple)):
        if len(coords) >= 2 and isinstance(coords[0], (int, float)) and isinstance(coords[1], (int, float)):
            yield float(coords[0]), float(coords[1])
            return
        for item in coords:
            yield from _iter_positions(item)


def load_bbox_from_geojson(geojson_path: str | Path) -> BBox:
    payload = json.loads(Path(geojson_path).read_text())

    if payload.get("type") == "FeatureCollection":
        if not payload.get("features"):
            raise ValueError(f"No features found in {geojson_path}")
        geometry = payload["features"][0]["geometry"]
    elif payload.get("type") == "Feature":
        geometry = payload["geometry"]
    else:
        geometry = payload

    xs: list[float] = []
    ys: list[float] = []
    for x, y in _iter_positions(geometry["coordinates"]):
        xs.append(x)
        ys.append(y)

    if not xs or not ys:
        raise ValueError(f"Could not derive a bounding box from {geojson_path}")

    return BBox(min(xs), min(ys), max(xs), max(ys))


def decode_wkb_polygon(wkb: bytes) -> list[list[tuple[float, float]]]:
    byte_order = wkb[0]
    endian = "<" if byte_order == 1 else ">"
    geom_type = struct.unpack(endian + "I", wkb[1:5])[0]

    if geom_type != 3:
        raise ValueError(f"Only Polygon WKB is supported, found geometry type {geom_type}")

    offset = 5
    num_rings = struct.unpack(endian + "I", wkb[offset : offset + 4])[0]
    offset += 4

    rings: list[list[tuple[float, float]]] = []
    for _ in range(num_rings):
        num_points = struct.unpack(endian + "I", wkb[offset : offset + 4])[0]
        offset += 4
        ring: list[tuple[float, float]] = []
        for _ in range(num_points):
            x, y = struct.unpack(endian + "dd", wkb[offset : offset + 16])
            offset += 16
            ring.append((x, y))
        rings.append(ring)

    return rings


def _normalize_ring(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ring:
        return []
    if ring[0] == ring[-1]:
        return ring[:-1]
    return ring[:]


def _close_ring(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not points:
        return []
    if points[0] != points[-1]:
        return points + [points[0]]
    return points


def _dedupe_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not points:
        return []

    deduped = [points[0]]
    for point in points[1:]:
        if point != deduped[-1]:
            deduped.append(point)

    if len(deduped) > 1 and deduped[0] == deduped[-1]:
        deduped.pop()

    return deduped


def _clip_with_vertical(
    points: list[tuple[float, float]],
    boundary_x: float,
    keep_greater: bool,
) -> list[tuple[float, float]]:
    if not points:
        return []

    def inside(point: tuple[float, float]) -> bool:
        if keep_greater:
            return point[0] >= boundary_x
        return point[0] <= boundary_x

    def intersect(start: tuple[float, float], end: tuple[float, float]) -> tuple[float, float]:
        x1, y1 = start
        x2, y2 = end
        if x1 == x2:
            return boundary_x, y1
        factor = (boundary_x - x1) / (x2 - x1)
        return boundary_x, y1 + factor * (y2 - y1)

    result: list[tuple[float, float]] = []
    prev = points[-1]
    prev_inside = inside(prev)

    for curr in points:
        curr_inside = inside(curr)
        if curr_inside:
            if not prev_inside:
                result.append(intersect(prev, curr))
            result.append(curr)
        elif prev_inside:
            result.append(intersect(prev, curr))
        prev = curr
        prev_inside = curr_inside

    return _dedupe_points(result)


def _clip_with_horizontal(
    points: list[tuple[float, float]],
    boundary_y: float,
    keep_greater: bool,
) -> list[tuple[float, float]]:
    if not points:
        return []

    def inside(point: tuple[float, float]) -> bool:
        if keep_greater:
            return point[1] >= boundary_y
        return point[1] <= boundary_y

    def intersect(start: tuple[float, float], end: tuple[float, float]) -> tuple[float, float]:
        x1, y1 = start
        x2, y2 = end
        if y1 == y2:
            return x1, boundary_y
        factor = (boundary_y - y1) / (y2 - y1)
        return x1 + factor * (x2 - x1), boundary_y

    result: list[tuple[float, float]] = []
    prev = points[-1]
    prev_inside = inside(prev)

    for curr in points:
        curr_inside = inside(curr)
        if curr_inside:
            if not prev_inside:
                result.append(intersect(prev, curr))
            result.append(curr)
        elif prev_inside:
            result.append(intersect(prev, curr))
        prev = curr
        prev_inside = curr_inside

    return _dedupe_points(result)


def clip_ring_to_bbox(ring: list[tuple[float, float]], bbox: BBox) -> list[tuple[float, float]]:
    points = _normalize_ring(ring)
    points = _clip_with_vertical(points, bbox.minx, keep_greater=True)
    points = _clip_with_vertical(points, bbox.maxx, keep_greater=False)
    points = _clip_with_horizontal(points, bbox.miny, keep_greater=True)
    points = _clip_with_horizontal(points, bbox.maxy, keep_greater=False)
    points = _dedupe_points(points)

    if len(points) < 3:
        return []

    return _close_ring(points)


def clip_polygon_to_bbox(
    rings: list[list[tuple[float, float]]],
    bbox: BBox,
) -> tuple[list[list[tuple[float, float]]], bool]:
    clipped_rings: list[list[tuple[float, float]]] = []
    changed = False

    for ring in rings:
        clipped_ring = clip_ring_to_bbox(ring, bbox)
        original_ring = _close_ring(_normalize_ring(ring))
        if clipped_ring != original_ring:
            changed = True
        if clipped_ring:
            clipped_rings.append(clipped_ring)

    if len(clipped_rings) != len(rings):
        changed = True

    return clipped_rings, changed


def _ring_bbox(ring: list[tuple[float, float]]) -> BBox:
    xs = [point[0] for point in ring]
    ys = [point[1] for point in ring]
    return BBox(min(xs), min(ys), max(xs), max(ys))


def summarize_dataset(df: pd.DataFrame) -> dict[str, Any]:
    geometry_bboxes = [_ring_bbox(_close_ring(_normalize_ring(decode_wkb_polygon(wkb)[0]))) for wkb in df["geometry"]]
    dataset_bbox = BBox(
        min(box.minx for box in geometry_bboxes),
        min(box.miny for box in geometry_bboxes),
        max(box.maxx for box in geometry_bboxes),
        max(box.maxy for box in geometry_bboxes),
    )

    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "split_counts": dict(Counter(str(value) for value in df["split"])),
        "dataset_bbox": dataset_bbox.as_dict(),
    }


def row_to_feature(row: pd.Series, bbox: BBox) -> tuple[dict[str, Any] | None, bool]:
    rings = decode_wkb_polygon(row["geometry"])
    clipped_rings, changed = clip_polygon_to_bbox(rings, bbox)

    if not clipped_rings:
        return None, changed

    coordinates = [
        [[float(x), float(y)] for x, y in ring]
        for ring in clipped_rings
    ]

    feature = {
        "type": "Feature",
        "properties": {
            "aoi_id": int(row["aoi_id"]),
            "split": str(row["split"]),
        },
        "geometry": {
            "type": "Polygon",
            "coordinates": coordinates,
        },
    }

    return feature, changed


def _feature_collection_bbox(features: list[dict[str, Any]]) -> BBox | None:
    xs: list[float] = []
    ys: list[float] = []

    for feature in features:
        for x, y in _iter_positions(feature["geometry"]["coordinates"]):
            xs.append(x)
            ys.append(y)

    if not xs or not ys:
        return None

    return BBox(min(xs), min(ys), max(xs), max(ys))


def export_geojson(
    parquet_path: str | Path,
    bbox_geojson_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    parquet_path = Path(parquet_path)
    bbox_geojson_path = Path(bbox_geojson_path)
    output_path = Path(output_path)

    df = pd.read_parquet(parquet_path)
    clip_bbox = load_bbox_from_geojson(bbox_geojson_path)

    features: list[dict[str, Any]] = []
    clipped_rows = 0
    for _, row in df.iterrows():
        feature, changed = row_to_feature(row, clip_bbox)
        if changed:
            clipped_rows += 1
        if feature is not None:
            features.append(feature)

    feature_bbox = _feature_collection_bbox(features) or clip_bbox
    payload = {
        "type": "FeatureCollection",
        "name": output_path.stem,
        "bbox": feature_bbox.as_list(),
        "features": features,
    }

    output_path.write_text(json.dumps(payload, indent=2))

    return {
        "source_rows": int(len(df)),
        "retained_rows": int(len(features)),
        "rows_clipped": int(clipped_rows),
        "clip_bbox": clip_bbox.as_dict(),
        "output_bbox": feature_bbox.as_dict(),
        "output_path": str(output_path),
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert chips_rwanda GeoParquet into a GeoJSON clipped to the Nyagatare bounding box.",
    )
    parser.add_argument(
        "--parquet",
        default="chips_rwanda.parquet",
        help="Path to the source GeoParquet file.",
    )
    parser.add_argument(
        "--bbox",
        default="bbox/nyagatare.geojson",
        help="Path to the GeoJSON containing the Nyagatare boundary.",
    )
    parser.add_argument(
        "--output",
        default="chips_rwanda_nyagatare_bbox.geojson",
        help="Path where the clipped GeoJSON should be written.",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    summary = export_geojson(args.parquet, args.bbox, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
