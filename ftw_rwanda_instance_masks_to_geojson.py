from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

FILE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = FILE_DIR.parent

WORKSPACE_VENDOR_DIR = WORKSPACE_DIR / ".vendor"
if WORKSPACE_VENDOR_DIR.exists() and str(WORKSPACE_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_VENDOR_DIR))

import numpy as np
import pyarrow.parquet as pq
import rasterio
import shapely
from rasterio.features import shapes
from shapely.geometry import GeometryCollection, box, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


def detect_source_type(source_path: str | Path) -> str:
    path = Path(source_path)
    if path.is_dir():
        if list(path.glob("*.tif")) or list(path.glob("*.tiff")):
            return "instance_masks"
        raise ValueError(f"Could not infer source type from directory {path}")

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            return "geoparquet"
        if suffix in {".tif", ".tiff"}:
            return "instance_masks"

    raise ValueError(f"Unsupported source path: {path}")


def _mask_paths(source_path: str | Path) -> list[Path]:
    path = Path(source_path)
    if path.is_dir():
        return sorted([*path.glob("*.tif"), *path.glob("*.tiff")])
    if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}:
        return [path]
    raise ValueError(f"Expected a TIFF file or directory, found {path}")


def _bounds_dict(bounds: tuple[float, float, float, float] | list[float]) -> dict[str, float]:
    return {
        "minx": float(bounds[0]),
        "miny": float(bounds[1]),
        "maxx": float(bounds[2]),
        "maxy": float(bounds[3]),
    }


def _bounds_list(bounds: dict[str, float] | None) -> list[float] | None:
    if bounds is None:
        return None
    return [bounds["minx"], bounds["miny"], bounds["maxx"], bounds["maxy"]]


def _extend_bounds(
    current_bounds: list[float] | None,
    geometry: BaseGeometry | None,
) -> list[float] | None:
    if geometry is None or geometry.is_empty:
        return current_bounds

    minx, miny, maxx, maxy = geometry.bounds
    if current_bounds is None:
        return [float(minx), float(miny), float(maxx), float(maxy)]

    return [
        min(current_bounds[0], float(minx)),
        min(current_bounds[1], float(miny)),
        max(current_bounds[2], float(maxx)),
        max(current_bounds[3], float(maxy)),
    ]


def _serialize_value(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, bytes):
        return value.hex()

    return value


def load_geojson_geometry(geojson_path: str | Path) -> BaseGeometry:
    payload = json.loads(Path(geojson_path).read_text())

    if payload.get("type") == "FeatureCollection":
        geometries = [shape(feature["geometry"]) for feature in payload.get("features", [])]
        if not geometries:
            raise ValueError(f"No features found in {geojson_path}")
        return unary_union(geometries)

    if payload.get("type") == "Feature":
        return shape(payload["geometry"])

    return shape(payload)


def normalize_polygonal_geometry(geometry: BaseGeometry | None) -> BaseGeometry | None:
    if geometry is None or geometry.is_empty:
        return None

    if not geometry.is_valid:
        geometry = geometry.buffer(0)
        if geometry.is_empty:
            return None

    if geometry.geom_type in {"Polygon", "MultiPolygon"}:
        return geometry

    if isinstance(geometry, GeometryCollection):
        polygon_parts = [
            part
            for part in geometry.geoms
            if part.geom_type in {"Polygon", "MultiPolygon"} and not part.is_empty
        ]
        if not polygon_parts:
            return None
        merged = unary_union(polygon_parts)
        if merged.is_empty:
            return None
        if merged.geom_type not in {"Polygon", "MultiPolygon"}:
            return normalize_polygonal_geometry(merged)
        return merged

    return None


def build_clip_geometry(boundary_geojson_path: str | Path, clip_mode: str) -> BaseGeometry:
    boundary_geometry = load_geojson_geometry(boundary_geojson_path)
    if clip_mode == "bbox":
        return box(*boundary_geometry.bounds)
    if clip_mode == "boundary":
        return boundary_geometry
    raise ValueError(f"Unsupported clip mode: {clip_mode}")


def _crs_label(crs_payload: dict[str, Any] | None) -> str | None:
    if not crs_payload:
        return None
    crs_id = crs_payload.get("id") or {}
    authority = crs_id.get("authority")
    code = crs_id.get("code")
    if authority and code is not None:
        return f"{authority}:{code}"
    return crs_payload.get("name")


def load_parquet_geo_metadata(parquet_path: str | Path) -> dict[str, Any] | None:
    parquet_file = pq.ParquetFile(parquet_path)
    metadata = parquet_file.metadata.metadata or {}
    raw_geo = metadata.get(b"geo")
    if raw_geo is None:
        return None
    return json.loads(raw_geo.decode("utf-8"))


def summarize_instance_masks(
    source_path: str | Path,
    boundary_geojson_path: str | Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    mask_paths = _mask_paths(source_path)
    boundary_geometry = load_geojson_geometry(boundary_geojson_path) if boundary_geojson_path else None

    tile_rows: list[dict[str, Any]] = []
    crs_counts: Counter[str] = Counter()
    dtype_counts: Counter[str] = Counter()
    dataset_bounds: list[float] | None = None
    total_tile_local_instances = 0

    for mask_path in mask_paths:
        with rasterio.open(mask_path) as src:
            array = src.read(1)
            labels = np.unique(array)
            labels = labels[labels != 0]
            bounds = src.bounds
            tile_geometry = box(*bounds)

            dataset_bounds = _extend_bounds(dataset_bounds, tile_geometry)
            crs_counts[str(src.crs)] += 1
            dtype_counts[str(src.dtypes[0])] += 1
            total_tile_local_instances += int(len(labels))

            tile_rows.append(
                {
                    "aoi_id": int(mask_path.stem) if mask_path.stem.isdigit() else mask_path.stem,
                    "mask_path": str(mask_path),
                    "height": int(src.height),
                    "width": int(src.width),
                    "crs": str(src.crs),
                    "dtype": str(src.dtypes[0]),
                    "field_count": int(len(labels)),
                    "max_instance_id": int(labels.max()) if len(labels) else None,
                    "intersects_boundary": bool(tile_geometry.intersects(boundary_geometry))
                    if boundary_geometry is not None
                    else None,
                    "bounds_minx": float(bounds.left),
                    "bounds_miny": float(bounds.bottom),
                    "bounds_maxx": float(bounds.right),
                    "bounds_maxy": float(bounds.top),
                }
            )

    summary = {
        "source_type": "instance_masks",
        "source_path": str(source_path),
        "source_item_type": "mask",
        "source_item_count": len(mask_paths),
        "source_feature_count": total_tile_local_instances,
        "dataset_bounds": _bounds_dict(dataset_bounds) if dataset_bounds is not None else None,
        "crs_counts": dict(crs_counts),
        "dtype_counts": dict(dtype_counts),
        "items_intersecting_boundary": sum(1 for row in tile_rows if row["intersects_boundary"]),
    }

    return summary, tile_rows


def summarize_geoparquet(
    parquet_path: str | Path,
    boundary_geojson_path: str | Path | None = None,
    sample_size: int = 5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    parquet_path = Path(parquet_path)
    parquet_file = pq.ParquetFile(parquet_path)
    schema = pq.read_schema(parquet_path)
    geo_metadata = load_parquet_geo_metadata(parquet_path) or {}
    geometry_column = geo_metadata.get("primary_column", "geometry")
    boundary_geometry = load_geojson_geometry(boundary_geojson_path) if boundary_geojson_path else None

    label_counts: Counter[str] = Counter()
    chunk_id_counts: Counter[str] = Counter()
    count_columns = [name for name in ["label", "chunk_id"] if name in schema.names]
    if count_columns:
        for batch in parquet_file.iter_batches(columns=count_columns, batch_size=100000):
            batch_dict = batch.to_pydict()
            if "label" in batch_dict:
                label_counts.update(value for value in batch_dict["label"] if value is not None)
            if "chunk_id" in batch_dict:
                chunk_id_counts.update(value for value in batch_dict["chunk_id"] if value is not None)

    sample_columns = list(schema.names)
    sample_rows: list[dict[str, Any]] = []
    sample_batch = next(parquet_file.iter_batches(columns=sample_columns, batch_size=sample_size), None)
    if sample_batch is not None:
        sample_dict = sample_batch.to_pydict()
        geometries = shapely.from_wkb(sample_dict[geometry_column], on_invalid="ignore")
        for index, geometry in enumerate(geometries):
            row = {
                column: _serialize_value(sample_dict[column][index])
                for column in sample_columns
                if column != geometry_column
            }
            row["geometry_type"] = None if geometry is None else geometry.geom_type
            row["geometry_bounds"] = None if geometry is None else _bounds_dict(geometry.bounds)
            sample_rows.append(row)

    geometry_metadata = geo_metadata.get("columns", {}).get(geometry_column, {})
    dataset_bounds = geometry_metadata.get("bbox")
    dataset_bbox_intersects_boundary = None
    if boundary_geometry is not None and dataset_bounds is not None:
        dataset_bbox_intersects_boundary = box(*dataset_bounds).intersects(boundary_geometry)

    summary = {
        "source_type": "geoparquet",
        "source_path": str(parquet_path),
        "source_item_type": "row_group",
        "source_item_count": parquet_file.num_row_groups,
        "source_feature_count": int(parquet_file.metadata.num_rows),
        "row_group_count": parquet_file.num_row_groups,
        "columns": list(schema.names),
        "column_types": {field.name: str(field.type) for field in schema},
        "geometry_column": geometry_column,
        "geometry_types": geometry_metadata.get("geometry_types"),
        "dataset_bounds": _bounds_dict(dataset_bounds) if dataset_bounds is not None else None,
        "dataset_bbox_intersects_boundary": dataset_bbox_intersects_boundary,
        "crs": _crs_label(geometry_metadata.get("crs")),
        "label_counts": dict(label_counts),
        "chunk_id_counts": dict(chunk_id_counts),
    }

    return summary, sample_rows


def summarize_source(
    source_path: str | Path,
    boundary_geojson_path: str | Path | None = None,
    source_type: str = "auto",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    detected_type = detect_source_type(source_path) if source_type == "auto" else source_type
    if detected_type == "instance_masks":
        return summarize_instance_masks(source_path, boundary_geojson_path)
    if detected_type == "geoparquet":
        return summarize_geoparquet(source_path, boundary_geojson_path)
    raise ValueError(f"Unsupported source type: {detected_type}")


def _instance_geometries(
    mask_path: Path,
    clip_geometry: BaseGeometry,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with rasterio.open(mask_path) as src:
        tile_bounds_geometry = box(*src.bounds)
        if not tile_bounds_geometry.intersects(clip_geometry):
            return [], {
                "source_feature_count": 0,
                "intersecting_feature_count": 0,
                "exported_feature_count": 0,
                "trimmed_feature_count": 0,
                "output_bounds": None,
            }

        array = src.read(1)
        array_int = array.astype(np.int32)
        labels, counts = np.unique(array_int, return_counts=True)
        pixel_counts = {
            int(label): int(count)
            for label, count in zip(labels.tolist(), counts.tolist())
            if int(label) != 0
        }

        label_geometries: dict[int, list[BaseGeometry]] = defaultdict(list)
        for geometry_mapping, value in shapes(array_int, mask=array_int != 0, transform=src.transform):
            instance_id = int(value)
            if instance_id == 0:
                continue

            geometry = normalize_polygonal_geometry(shape(geometry_mapping))
            if geometry is None:
                continue
            label_geometries[instance_id].append(geometry)

        features: list[dict[str, Any]] = []
        output_bounds: list[float] | None = None
        trimmed_feature_count = 0
        intersecting_feature_count = 0

        for instance_id, geometries in label_geometries.items():
            merged = unary_union(geometries) if len(geometries) > 1 else geometries[0]
            merged = normalize_polygonal_geometry(merged)
            if merged is None or merged.is_empty or not merged.intersects(clip_geometry):
                continue

            intersecting_feature_count += 1
            if not clip_geometry.covers(merged):
                trimmed_feature_count += 1

            clipped = normalize_polygonal_geometry(merged.intersection(clip_geometry))
            if clipped is None or clipped.is_empty:
                continue

            output_bounds = _extend_bounds(output_bounds, clipped)
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "aoi_id": int(mask_path.stem) if mask_path.stem.isdigit() else mask_path.stem,
                        "instance_id": int(instance_id),
                        "pixel_count": pixel_counts.get(instance_id),
                        "source_mask": mask_path.name,
                    },
                    "geometry": mapping(clipped),
                }
            )

    return features, {
        "source_feature_count": len(pixel_counts),
        "intersecting_feature_count": intersecting_feature_count,
        "exported_feature_count": len(features),
        "trimmed_feature_count": trimmed_feature_count,
        "output_bounds": output_bounds,
    }


def _export_from_instance_masks(
    source_path: str | Path,
    clip_geometry: BaseGeometry,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    mask_paths = _mask_paths(source_path)
    features: list[dict[str, Any]] = []
    output_bounds: list[float] | None = None

    source_feature_count = 0
    intersecting_feature_count = 0
    trimmed_feature_count = 0
    intersecting_source_item_count = 0

    for mask_path in mask_paths:
        with rasterio.open(mask_path) as src:
            if not box(*src.bounds).intersects(clip_geometry):
                continue
        intersecting_source_item_count += 1

        tile_features, tile_stats = _instance_geometries(mask_path, clip_geometry)
        features.extend(tile_features)
        source_feature_count += tile_stats["source_feature_count"]
        intersecting_feature_count += tile_stats["intersecting_feature_count"]
        trimmed_feature_count += tile_stats["trimmed_feature_count"]
        if tile_stats["output_bounds"] is not None:
            output_bounds = _extend_bounds(output_bounds, box(*tile_stats["output_bounds"]))

    summary = {
        "source_type": "instance_masks",
        "source_item_type": "mask",
        "source_item_count": len(mask_paths),
        "intersecting_source_item_count": intersecting_source_item_count,
        "source_feature_count": source_feature_count,
        "intersecting_feature_count": intersecting_feature_count,
        "exported_feature_count": len(features),
        "trimmed_feature_count": trimmed_feature_count,
        "output_bounds": _bounds_dict(output_bounds) if output_bounds is not None else None,
    }

    return features, summary


def _parquet_batch_features(
    batch: Any,
    geometry_column: str,
    clip_geometry: BaseGeometry,
    parquet_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    batch_dict = batch.to_pydict()
    geometries = shapely.from_wkb(batch_dict[geometry_column], on_invalid="ignore")
    candidate_mask = np.asarray(shapely.intersects(geometries, clip_geometry), dtype=bool)

    features: list[dict[str, Any]] = []
    output_bounds: list[float] | None = None
    intersecting_feature_count = 0
    trimmed_feature_count = 0

    for index in np.nonzero(candidate_mask)[0]:
        geometry = normalize_polygonal_geometry(geometries[index])
        if geometry is None or geometry.is_empty or not geometry.intersects(clip_geometry):
            continue

        intersecting_feature_count += 1
        if not clip_geometry.covers(geometry):
            trimmed_feature_count += 1

        clipped = normalize_polygonal_geometry(geometry.intersection(clip_geometry))
        if clipped is None or clipped.is_empty:
            continue

        output_bounds = _extend_bounds(output_bounds, clipped)
        properties = {
            column: _serialize_value(values[index])
            for column, values in batch_dict.items()
            if column != geometry_column
        }
        properties["source_parquet"] = parquet_name

        features.append(
            {
                "type": "Feature",
                "properties": properties,
                "geometry": mapping(clipped),
            }
        )

    return features, {
        "source_feature_count": len(geometries),
        "intersecting_feature_count": intersecting_feature_count,
        "exported_feature_count": len(features),
        "trimmed_feature_count": trimmed_feature_count,
        "output_bounds": output_bounds,
    }


def _export_from_geoparquet(
    parquet_path: str | Path,
    clip_geometry: BaseGeometry,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    parquet_path = Path(parquet_path)
    parquet_file = pq.ParquetFile(parquet_path)
    geo_metadata = load_parquet_geo_metadata(parquet_path) or {}
    geometry_column = geo_metadata.get("primary_column", "geometry")
    columns = pq.read_schema(parquet_path).names

    features: list[dict[str, Any]] = []
    output_bounds: list[float] | None = None
    intersecting_row_group_count = 0
    intersecting_feature_count = 0
    trimmed_feature_count = 0

    for row_group_index in range(parquet_file.num_row_groups):
        row_group_has_hits = False
        for batch in parquet_file.iter_batches(
            row_groups=[row_group_index],
            columns=columns,
            batch_size=batch_size,
        ):
            batch_features, batch_stats = _parquet_batch_features(
                batch=batch,
                geometry_column=geometry_column,
                clip_geometry=clip_geometry,
                parquet_name=parquet_path.name,
            )
            features.extend(batch_features)
            intersecting_feature_count += batch_stats["intersecting_feature_count"]
            trimmed_feature_count += batch_stats["trimmed_feature_count"]
            if batch_stats["intersecting_feature_count"] > 0:
                row_group_has_hits = True
            if batch_stats["output_bounds"] is not None:
                output_bounds = _extend_bounds(output_bounds, box(*batch_stats["output_bounds"]))

        if row_group_has_hits:
            intersecting_row_group_count += 1

    summary = {
        "source_type": "geoparquet",
        "source_item_type": "row_group",
        "source_item_count": parquet_file.num_row_groups,
        "intersecting_source_item_count": intersecting_row_group_count,
        "source_feature_count": int(parquet_file.metadata.num_rows),
        "intersecting_feature_count": intersecting_feature_count,
        "exported_feature_count": len(features),
        "trimmed_feature_count": trimmed_feature_count,
        "output_bounds": _bounds_dict(output_bounds) if output_bounds is not None else None,
        "geometry_column": geometry_column,
    }

    return features, summary


def export_fields_to_geojson(
    source_path: str | Path,
    boundary_geojson_path: str | Path,
    output_path: str | Path,
    clip_mode: str = "bbox",
    source_type: str = "auto",
    batch_size: int = 10000,
) -> dict[str, Any]:
    source_path = Path(source_path)
    output_path = Path(output_path)

    detected_type = detect_source_type(source_path) if source_type == "auto" else source_type
    clip_geometry = build_clip_geometry(boundary_geojson_path, clip_mode)

    if detected_type == "instance_masks":
        features, source_summary = _export_from_instance_masks(source_path, clip_geometry)
    elif detected_type == "geoparquet":
        features, source_summary = _export_from_geoparquet(source_path, clip_geometry, batch_size)
    else:
        raise ValueError(f"Unsupported source type: {detected_type}")

    payload = {
        "type": "FeatureCollection",
        "name": output_path.stem,
        "bbox": _bounds_list(source_summary["output_bounds"]) or list(clip_geometry.bounds),
        "metadata": {
            "source_type": detected_type,
            "source_path": str(source_path),
            "clip_mode": clip_mode,
            "clip_bounds": _bounds_dict(clip_geometry.bounds),
            **source_summary,
            "crs": "EPSG:4326",
        },
        "features": features,
    }

    output_path.write_text(json.dumps(payload, indent=2))

    return {
        "source_type": detected_type,
        "source_path": str(source_path),
        "clip_mode": clip_mode,
        "clip_bounds": _bounds_dict(clip_geometry.bounds),
        **source_summary,
        "output_path": str(output_path),
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export FTW Rwanda field polygons from either TIFF instance masks or a GeoParquet file.",
    )
    parser.add_argument(
        "--source",
        default="data/ftw/rwanda/label_masks/instance",
        help="Input source path: a directory/file of TIFF masks or a GeoParquet file.",
    )
    parser.add_argument(
        "--instance-dir",
        dest="source",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--source-type",
        choices=["auto", "instance_masks", "geoparquet"],
        default="auto",
        help="Override auto-detection for the input source type.",
    )
    parser.add_argument(
        "--boundary",
        default="bbox/nyagatare.geojson",
        help="GeoJSON boundary used to build the clip geometry.",
    )
    parser.add_argument(
        "--output",
        default="ftw_rwanda_nyagatare_fields_bbox.geojson",
        help="Path where the exported GeoJSON should be written.",
    )
    parser.add_argument(
        "--clip-mode",
        choices=["bbox", "boundary"],
        default="bbox",
        help="Use the boundary's bounding box or the boundary polygon itself as the clip geometry.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10000,
        help="GeoParquet batch size used while streaming polygon rows.",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    summary = export_fields_to_geojson(
        source_path=args.source,
        boundary_geojson_path=args.boundary,
        output_path=args.output,
        clip_mode=args.clip_mode,
        source_type=args.source_type,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
