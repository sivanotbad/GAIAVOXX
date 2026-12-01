"""Export helpers for CSV, GeoJSON ([lon, lat] Point features), and incident summary."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from src.priority import ZonePriority
from src.records import DetectionRecord, records_to_dataframe


def records_to_csv_bytes(records: list[DetectionRecord]) -> bytes:
    """Serialize detection records to UTF-8 CSV with provenance fields."""
    df = records_to_dataframe(records)
    return df.to_csv(index=False).encode("utf-8")


def records_to_geojson(
    records: list[DetectionRecord],
    centre_lat: float,
    centre_lon: float,
    region_name: str = "Chennai, Tamil Nadu",
) -> dict[str, Any]:
    """Build a valid RFC 7946 GeoJSON FeatureCollection with [lon, lat] Point order."""
    features: list[dict[str, Any]] = []
    for rec in records:
        props = rec.to_dict()
        props["placement_notice"] = (
            "SIMULATED PLACEMENT: approximate coordinates around map centre, not georeferenced."
        )
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(rec.lon), float(rec.lat)],
                },
                "properties": props,
            }
        )

    return {
        "type": "FeatureCollection",
        "metadata": {
            "system": "GAIAVOX",
            "region": region_name,
            "map_centre_lat_lon": [float(centre_lat), float(centre_lon)],
            "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "disclaimer": (
                "Experimental decision-support tool. Coordinates are SIMULATED PLACEMENT "
                "(approximate) and not verified GNSS/UAV georeferenced positions."
            ),
        },
        "features": features,
    }


def records_to_geojson_bytes(
    records: list[DetectionRecord],
    centre_lat: float,
    centre_lon: float,
    region_name: str = "Chennai, Tamil Nadu",
) -> bytes:
    """Serialize detection records GeoJSON FeatureCollection to indented UTF-8 bytes."""
    payload = records_to_geojson(
        records=records,
        centre_lat=centre_lat,
        centre_lon=centre_lon,
        region_name=region_name,
    )
    return json.dumps(payload, indent=2).encode("utf-8")


def build_incident_summary_text(
    session_id: str,
    region_name: str,
    centre_lat: float,
    centre_lon: float,
    model_status: str,
    flood_coverage_pct: float,
    records: list[DetectionRecord],
    priorities: list[ZonePriority],
    deployments: list[dict[str, Any]],
) -> str:
    """Build a deterministic, plain-language incident summary report for human responders."""
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        "GAIAVOX INCIDENT ASSESSMENT SUMMARY",
        "====================================",
        "NOTICE: Experimental decision-support tool. Simulated data and estimates are labelled.",
        "Human responders retain final authority.",
        "",
        f"Session ID       : {session_id}",
        f"Generated (UTC)  : {now_iso}",
        f"Demo Region      : {region_name}",
        f"Map Centre       : {centre_lat:.4f}, {centre_lon:.4f} (approximate reference)",
        f"Detection Path   : {model_status}",
        f"Total Detections : {len(records)} (Coordinates: SIMULATED PLACEMENT, approximate)",
        (
            f"Flood Estimate   : {flood_coverage_pct:.2f}% water-like area "
            "(Heuristic estimate, not a validated model)"
        ),
        "",
        "ZONE PRIORITY BREAKDOWN (3 SIMULATED ZONES)",
        "-------------------------------------------",
    ]
    for zone in priorities:
        lines.append(
            f"- {zone.display_name}: {zone.tier} ({zone.score:.1f}/100) | "
            f"People={zone.people_count}, Vehicles/Boats={zone.vehicle_boat_count}"
        )
        lines.append(f"  Rationale: {zone.reason}")

    lines.extend(
        [
            "",
            "PROVISIONAL DEPLOYMENT SUGGESTIONS (SIMULATED inventory, human review required)",
            "------------------------------------------------------------------------------",
        ]
    )
    for dep in deployments:
        lines.append(
            f"- {dep['zone_id']} [{dep['tier']}]: {dep['provisional_allocation']} | "
            f"{dep['rationale']} ({dep['status']})"
        )

    lines.append("")
    return "\n".join(lines)
