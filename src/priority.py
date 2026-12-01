"""Deterministic weighted priority scoring and provisional resource allocation.

All zone boundaries, infrastructure proxies (road accessibility, critical-facility
proximity, resource constraints), and inventory items are explicitly labelled as
SIMULATED data for decision-support demonstration only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.records import DetectionRecord

DEFAULT_WEIGHTS: dict[str, float] = {
    "people": 0.30,
    "flood_severity": 0.25,
    "road_accessibility": 0.20,
    "facility_proximity": 0.15,
    "resource_constraints": 0.10,
}

# Colour-blind-safe palette (WCAG AA compliant on white/off-white badges) + non-colour cues
TIER_STYLES: dict[str, dict[str, str]] = {
    "Critical": {
        "color": "#9B2226",
        "folium_color": "darkred",
        "icon": "exclamation-sign",
        "shape": "▲",
    },
    "High": {
        "color": "#B45309",
        "folium_color": "orange",
        "icon": "warning-sign",
        "shape": "◆",
    },
    "Medium": {
        "color": "#0E7490",
        "folium_color": "cadetblue",
        "icon": "info-sign",
        "shape": "●",
    },
    "Low": {
        "color": "#2D6A4F",
        "folium_color": "green",
        "icon": "ok-sign",
        "shape": "■",
    },
}

# Baseline simulated infrastructure characteristics per zone (explicitly SIMULATED)
SIMULATED_ZONE_PROFILES: dict[str, dict[str, Any]] = {
    "Zone-A (SIMULATED)": {
        "display_name": "Zone-A · North Basin (SIMULATED)",
        "road_accessibility_base": 0.72,  # Higher = more blocked/inaccessible
        "facility_proximity_base": 0.80,  # Higher = closer to vulnerable clinic/school
        "resource_constraints_base": 0.65,
        "lat_offset": 0.008,
        "lon_offset": -0.004,
    },
    "Zone-B (SIMULATED)": {
        "display_name": "Zone-B · Central Corridor (SIMULATED)",
        "road_accessibility_base": 0.58,
        "facility_proximity_base": 0.62,
        "resource_constraints_base": 0.50,
        "lat_offset": 0.000,
        "lon_offset": 0.000,
    },
    "Zone-C (SIMULATED)": {
        "display_name": "Zone-C · South Lowland (SIMULATED)",
        "road_accessibility_base": 0.82,
        "facility_proximity_base": 0.50,
        "resource_constraints_base": 0.75,
        "lat_offset": -0.008,
        "lon_offset": 0.006,
    },
}

SIMULATED_RESOURCE_INVENTORY: list[dict[str, Any]] = [
    {
        "resource_id": "RES-TEAM-01",
        "type": "Rescue Team",
        "units_available": 2,
        "capability": "Swift-water evacuation & search",
        "provenance": "SIMULATED inventory",
    },
    {
        "resource_id": "RES-BOAT-01",
        "type": "Inflatable Boat",
        "units_available": 2,
        "capability": "Shallow-draft floodwater access",
        "provenance": "SIMULATED inventory",
    },
    {
        "resource_id": "RES-MED-01",
        "type": "Medical Kit",
        "units_available": 3,
        "capability": "Trauma, triage & waterborne first aid",
        "provenance": "SIMULATED inventory",
    },
]


@dataclass(frozen=True)
class ZonePriority:
    """Computed priority score and deterministic explanation for a simulated zone."""

    zone_id: str
    display_name: str
    score: float  # 0 - 100
    tier: str
    people_count: int
    vehicle_boat_count: int
    factors: dict[str, float]  # Normalised 0 - 1
    weighted_contributions: dict[str, float]  # Points out of 100
    reason: str
    centre_lat: float
    centre_lon: float


def classify_tier(score: float) -> str:
    """Map a 0-100 score to Critical (80-100), High (60-79), Medium (40-59), Low (0-39)."""
    clamped = max(0.0, min(100.0, float(score)))
    if clamped >= 80.0:
        return "Critical"
    if clamped >= 60.0:
        return "High"
    if clamped >= 40.0:
        return "Medium"
    return "Low"


def normalise_weights(weights: dict[str, float] | None = None) -> dict[str, float]:
    """Return weights summing to 1.0, falling back to DEFAULT_WEIGHTS if sum <= 0."""
    raw = dict(DEFAULT_WEIGHTS)
    if weights:
        for key in DEFAULT_WEIGHTS:
            if key in weights:
                raw[key] = max(0.0, float(weights[key]))
    total = sum(raw.values())
    if total <= 0.0:
        return dict(DEFAULT_WEIGHTS)
    return {k: v / total for k, v in raw.items()}


def compute_weighted_score(
    factors: dict[str, float],
    weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute a 0-100 weighted priority score and per-factor point contributions."""
    norm_w = normalise_weights(weights)
    contributions: dict[str, float] = {}
    total = 0.0
    for key, w in norm_w.items():
        val = max(0.0, min(1.0, float(factors.get(key, 0.0))))
        pts = round(val * w * 100.0, 2)
        contributions[key] = pts
        total += val * w * 100.0
    return round(max(0.0, min(100.0, total)), 1), contributions


def _zone_flood_fraction(
    flood_mask: np.ndarray | None,
    zone_id: str,
    fallback_severity: float,
) -> float:
    """Estimate flood severity (0-1) inside a zone's image band from the heuristic mask."""
    if flood_mask is None or flood_mask.size == 0:
        return max(0.0, min(1.0, fallback_severity))

    h, _w = flood_mask.shape[:2]
    if zone_id.startswith("Zone-A"):
        roi = flood_mask[: max(1, int(h * 0.38)), :]
    elif zone_id.startswith("Zone-B"):
        roi = flood_mask[int(h * 0.38) : max(int(h * 0.38) + 1, int(h * 0.72)), :]
    else:
        roi = flood_mask[int(h * 0.72) :, :]

    if roi.size == 0:
        return max(0.0, min(1.0, fallback_severity))
    cov_pct = (float(np.count_nonzero(roi)) / float(roi.size)) * 100.0
    return round(min(1.0, cov_pct / 55.0), 3)


def compute_zone_priorities(
    records: list[DetectionRecord],
    flood_severity_overall: float,
    flood_mask: np.ndarray | None,
    centre_lat: float,
    centre_lon: float,
    weights: dict[str, float] | None = None,
) -> list[ZonePriority]:
    """Compute priority scores for the 3 clearly labelled SIMULATED zones."""
    norm_w = normalise_weights(weights)
    zone_results: list[ZonePriority] = []

    for zone_id, profile in SIMULATED_ZONE_PROFILES.items():
        zone_recs = [r for r in records if r.zone_id == zone_id]
        people_cnt = sum(1 for r in zone_recs if r.class_name == "person")
        other_cnt = len(zone_recs) - people_cnt

        # Normalise people factor (4+ detected persons in zone saturates at 1.0)
        people_factor = round(min(1.0, (people_cnt + 0.25 * other_cnt) / 4.0), 3)
        flood_factor = _zone_flood_fraction(flood_mask, zone_id, flood_severity_overall)
        road_factor = float(profile["road_accessibility_base"])
        facility_factor = float(profile["facility_proximity_base"])
        resource_factor = float(profile["resource_constraints_base"])

        factors = {
            "people": people_factor,
            "flood_severity": flood_factor,
            "road_accessibility": road_factor,
            "facility_proximity": facility_factor,
            "resource_constraints": resource_factor,
        }
        score, contributions = compute_weighted_score(factors, norm_w)
        tier = classify_tier(score)

        # Deterministic plain-language rationale built directly from score breakdown
        top_drivers = sorted(contributions.items(), key=lambda kv: kv[1], reverse=True)
        driver_labels = {
            "people": "detected people/exposure",
            "flood_severity": "heuristic flood extent",
            "road_accessibility": "SIMULATED road blockage",
            "facility_proximity": "SIMULATED critical-facility proximity",
            "resource_constraints": "SIMULATED resource constraints",
        }
        primary = driver_labels.get(top_drivers[0][0], top_drivers[0][0])
        secondary = driver_labels.get(top_drivers[1][0], top_drivers[1][0])
        reason = (
            f"{tier} tier ({score:.1f}/100): {people_cnt} person(s) and "
            f"{other_cnt} vehicle/boat cue(s) detected; heuristic flood index "
            f"{flood_factor:.2f}. Top score drivers: {primary} ({top_drivers[0][1]:.1f} pts) "
            f"and {secondary} ({top_drivers[1][1]:.1f} pts)."
        )

        zone_results.append(
            ZonePriority(
                zone_id=zone_id,
                display_name=str(profile["display_name"]),
                score=score,
                tier=tier,
                people_count=people_cnt,
                vehicle_boat_count=other_cnt,
                factors=factors,
                weighted_contributions=contributions,
                reason=reason,
                centre_lat=round(centre_lat + float(profile["lat_offset"]), 6),
                centre_lon=round(centre_lon + float(profile["lon_offset"]), 6),
            )
        )

    zone_results.sort(key=lambda z: z.score, reverse=True)
    return zone_results


def suggest_provisional_deployments(
    priorities: list[ZonePriority],
) -> list[dict[str, Any]]:
    """Generate deterministic provisional resource suggestions from SIMULATED inventory."""
    suggestions: list[dict[str, Any]] = []
    remaining = {item["type"]: int(item["units_available"]) for item in SIMULATED_RESOURCE_INVENTORY}

    for zone in priorities:
        assigned: list[str] = []
        if zone.tier in {"Critical", "High"}:
            if remaining["Rescue Team"] > 0:
                assigned.append("1x Rescue Team")
                remaining["Rescue Team"] -= 1
            if zone.factors["flood_severity"] >= 0.25 and remaining["Inflatable Boat"] > 0:
                assigned.append("1x Inflatable Boat")
                remaining["Inflatable Boat"] -= 1
            if remaining["Medical Kit"] > 0:
                assigned.append("1x Medical Kit")
                remaining["Medical Kit"] -= 1
        elif zone.tier == "Medium":
            if remaining["Medical Kit"] > 0:
                assigned.append("1x Medical Kit")
                remaining["Medical Kit"] -= 1
            if remaining["Inflatable Boat"] > 0 and zone.factors["flood_severity"] >= 0.35:
                assigned.append("1x Inflatable Boat")
                remaining["Inflatable Boat"] -= 1

        allocation_text = ", ".join(assigned) if assigned else "Hold / remote monitoring"
        suggestions.append(
            {
                "zone_id": zone.display_name,
                "tier": zone.tier,
                "score": zone.score,
                "provisional_allocation": allocation_text,
                "rationale": (
                    f"Prioritised for {zone.tier} score ({zone.score:.1f}) with "
                    f"{zone.people_count} detected person(s) and heuristic flood index "
                    f"{zone.factors['flood_severity']:.2f}."
                ),
                "status": "SIMULATED inventory, provisional, human review required",
            }
        )
    return suggestions
