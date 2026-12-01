"""Detection record schema and approximate spatial placement around map centre.

All coordinates generated here are APPROXIMATE placements derived from image
bounding-box positions around the user-selected map centre and are explicitly
marked as SIMULATED PLACEMENT. No automatic georeferencing or GNSS parsing
is performed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd

# Approximate half-span in degrees (~1.6 km at Chennai latitude ~13.08 N)
DEFAULT_SPAN_DEG = 0.015
DEFAULT_UNCERTAINTY_M = 350.0

RECORD_COLUMNS: list[str] = [
    "detection_id",
    "session_id",
    "class",
    "confidence",
    "model_id",
    "bbox",
    "frame_id",
    "timestamp",
    "lat",
    "lon",
    "geolocation_method",
    "location_uncertainty_m",
    "gnss_source",
    "data_provenance",
    "zone_id",
]


@dataclass(frozen=True)
class DetectionRecord:
    """Single structured detection record with honest provenance metadata."""

    detection_id: str
    session_id: str
    class_name: str
    confidence: float
    model_id: str
    bbox: tuple[int, int, int, int]  # (xmin, ymin, xmax, ymax)
    frame_id: str
    timestamp: str
    lat: float
    lon: float
    geolocation_method: str  # Always "approximate" or "manual"
    location_uncertainty_m: float
    gnss_source: str  # "unknown" or "simulated"
    data_provenance: str  # "real", "simulated", or "approximate"
    zone_id: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to exportable dictionary using schema field name `class`."""
        raw = asdict(self)
        cls_val = raw.pop("class_name")
        return {
            "detection_id": raw["detection_id"],
            "session_id": raw["session_id"],
            "class": cls_val,
            "confidence": raw["confidence"],
            "model_id": raw["model_id"],
            "bbox": list(raw["bbox"]),
            "frame_id": raw["frame_id"],
            "timestamp": raw["timestamp"],
            "lat": raw["lat"],
            "lon": raw["lon"],
            "geolocation_method": raw["geolocation_method"],
            "location_uncertainty_m": raw["location_uncertainty_m"],
            "gnss_source": raw["gnss_source"],
            "data_provenance": raw["data_provenance"],
            "zone_id": raw["zone_id"],
        }


def assign_simulated_zone(norm_x: float, norm_y: float) -> str:
    """Cluster detections deterministically into 3 clearly labelled SIMULATED zones.

    Rule (documented): partitions the normalised frame into three spatial zones:
    - Upper band (norm_y < 0.38): Zone-A (SIMULATED)
    - Middle-left / central corridor (0.38 <= norm_y < 0.72 or norm_x < 0.45): Zone-B (SIMULATED)
    - Lower-right lowland (remainder): Zone-C (SIMULATED)
    """
    if norm_y < 0.38:
        return "Zone-A (SIMULATED)"
    if norm_y < 0.72 or norm_x < 0.45:
        return "Zone-B (SIMULATED)"
    return "Zone-C (SIMULATED)"


def bbox_to_approximate_latlon(
    bbox: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    centre_lat: float,
    centre_lon: float,
    span_deg: float = DEFAULT_SPAN_DEG,
) -> tuple[float, float, float, float]:
    """Map an image bounding-box centre to approximate coordinates near map centre.

    Documented placement rule (SIMULATED PLACEMENT, NOT georeferenced):
    - Compute normalised centre (nx, ny) in [0, 1].
    - Map nx in [0, 1] linearly to lon offset in [-span_deg, +span_deg].
    - Map ny in [0, 1] linearly (top=north) to lat offset in [+span_deg, -span_deg].
    """
    xmin, ymin, xmax, ymax = bbox
    safe_w = max(1, image_width)
    safe_h = max(1, image_height)
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    nx = min(1.0, max(0.0, cx / safe_w))
    ny = min(1.0, max(0.0, cy / safe_h))

    lat = round(centre_lat + (0.5 - ny) * 2.0 * span_deg, 6)
    lon = round(centre_lon + (nx - 0.5) * 2.0 * span_deg, 6)
    return lat, lon, nx, ny


def build_detection_records(
    raw_detections: list[dict[str, Any]],
    session_id: str,
    frame_id: str,
    model_id: str,
    data_provenance: str,
    image_width: int,
    image_height: int,
    centre_lat: float,
    centre_lon: float,
    gnss_source: str = "simulated",
    geolocation_method: str = "approximate",
    uncertainty_m: float = DEFAULT_UNCERTAINTY_M,
) -> list[DetectionRecord]:
    """Create validated DetectionRecord objects from detector outputs."""
    if geolocation_method not in {"approximate", "manual"}:
        geolocation_method = "approximate"
    if gnss_source not in {"unknown", "simulated"}:
        gnss_source = "simulated"
    if data_provenance not in {"real", "simulated", "approximate"}:
        data_provenance = "approximate"

    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    records: list[DetectionRecord] = []

    for idx, det in enumerate(raw_detections, start=1):
        bbox_raw = det["bbox"]
        bbox = (
            int(bbox_raw[0]),
            int(bbox_raw[1]),
            int(bbox_raw[2]),
            int(bbox_raw[3]),
        )
        lat, lon, nx, ny = bbox_to_approximate_latlon(
            bbox=bbox,
            image_width=image_width,
            image_height=image_height,
            centre_lat=centre_lat,
            centre_lon=centre_lon,
        )
        zone_id = assign_simulated_zone(nx, ny)
        records.append(
            DetectionRecord(
                detection_id=f"{session_id[:6]}-{idx:03d}",
                session_id=session_id,
                class_name=str(det["class"]),
                confidence=round(float(det["confidence"]), 3),
                model_id=model_id,
                bbox=bbox,
                frame_id=frame_id,
                timestamp=now_iso,
                lat=lat,
                lon=lon,
                geolocation_method=geolocation_method,
                location_uncertainty_m=float(uncertainty_m),
                gnss_source=gnss_source,
                data_provenance=data_provenance,
                zone_id=zone_id,
            )
        )
    return records


def records_to_dataframe(records: list[DetectionRecord]) -> pd.DataFrame:
    """Convert DetectionRecord list into a DataFrame matching the required schema."""
    if not records:
        return pd.DataFrame(columns=RECORD_COLUMNS)
    df = pd.DataFrame([r.to_dict() for r in records])
    return df[RECORD_COLUMNS]
