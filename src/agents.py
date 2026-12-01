"""Deterministic multi-agent assessment orchestrator (no LLM / no external APIs).

Coordinates four specialized, auditable assessment stages—Vision & Flood Triage,
Geospatial Placement, Priority Reasoning, and Dispatch Logistics—and records a
structured handoff trace for human-in-the-loop review.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import onnxruntime as ort

from src.detect import DetectionResult, run_detection_pipeline
from src.flood import FloodEstimate, estimate_flood_region
from src.priority import (
    SIMULATED_RESOURCE_INVENTORY,
    ZonePriority,
    compute_zone_priorities,
    suggest_provisional_deployments,
)
from src.records import DetectionRecord, build_detection_records


@dataclass(frozen=True)
class AgentTraceStep:
    """Single auditable step emitted by a deterministic assessment agent."""

    agent_name: str
    role: str
    status: str
    duration_ms: float
    summary: str
    provenance: str


@dataclass(frozen=True)
class AssessmentBundle:
    """End-to-end output from the multi-agent flood assessment pipeline."""

    detection_result: DetectionResult
    flood_estimate: FloodEstimate
    records: list[DetectionRecord]
    priorities: list[ZonePriority]
    deployments: list[dict[str, Any]]
    resource_gaps: list[str]
    agent_trace: list[AgentTraceStep]


def _compute_resource_gaps(
    priorities: list[ZonePriority],
    deployments: list[dict[str, Any]],
) -> list[str]:
    """Identify if Critical/High zones exceed simulated baseline inventory."""
    high_need_zones = [z for z in priorities if z.tier in {"Critical", "High"}]
    if not high_need_zones:
        return []

    available_teams = next(
        (int(i["units_available"]) for i in SIMULATED_RESOURCE_INVENTORY if i["type"] == "Rescue Team"),
        0,
    )
    available_boats = next(
        (int(i["units_available"]) for i in SIMULATED_RESOURCE_INVENTORY if i["type"] == "Inflatable Boat"),
        0,
    )

    gaps: list[str] = []
    if len(high_need_zones) > available_teams:
        gaps.append(
            f"SIMULATED inventory gap: {len(high_need_zones)} Critical/High zones require rescue "
            f"teams, but only {available_teams} simulated team(s) are available."
        )
    flooded_high = [z for z in high_need_zones if z.factors["flood_severity"] >= 0.25]
    if len(flooded_high) > available_boats:
        gaps.append(
            f"SIMULATED inventory gap: {len(flooded_high)} flooded Critical/High zones need "
            f"boats, but only {available_boats} simulated boat(s) are available."
        )
    held = [d["zone_id"] for d in deployments if "Hold" in str(d["provisional_allocation"])]
    if held and high_need_zones:
        gaps.append(
            "Provisional hold notice: verify mutual-aid availability before final dispatch."
        )
    return gaps


def run_agentic_assessment(
    image_rgb: np.ndarray,
    session_id: str,
    frame_id: str,
    yolo_session: ort.InferenceSession | None,
    yolo_status: str,
    centre_lat: float,
    centre_lon: float,
    conf_threshold: float = 0.28,
    is_sample_image: bool = False,
    force_simulated_fallback: bool = False,
    geolocation_method: str = "approximate",
    weights: dict[str, float] | None = None,
) -> AssessmentBundle:
    """Execute the 4-stage deterministic multi-agent assessment pipeline."""
    trace: list[AgentTraceStep] = []

    # Agent 1: Vision & Flood Triage Agent
    t0 = perf_counter()
    det_result = run_detection_pipeline(
        image_rgb=image_rgb,
        yolo_session=yolo_session,
        yolo_status=yolo_status,
        conf_threshold=conf_threshold,
        is_sample_image=is_sample_image,
        force_simulated_fallback=force_simulated_fallback,
    )
    flood_est = estimate_flood_region(image_rgb)
    t1 = perf_counter()
    trace.append(
        AgentTraceStep(
            agent_name="Vision & Flood Triage Agent",
            role="Object detection fallback + heuristic water segmentation",
            status="completed",
            duration_ms=round((t1 - t0) * 1000.0, 1),
            summary=(
                f"Ran {det_result.model_id} ({len(det_result.detections)} detections) and "
                f"heuristic flood mask ({flood_est.water_coverage_pct:.1f}% water-like area)."
            ),
            provenance=f"{det_result.data_provenance} detection / heuristic flood",
        )
    )

    # Agent 2: Geospatial Placement Agent
    t2 = perf_counter()
    h_frame, w_frame = det_result.annotated_rgb.shape[:2]
    gnss_source = "simulated" if is_sample_image else "unknown"
    records = build_detection_records(
        raw_detections=det_result.detections,
        session_id=session_id,
        frame_id=frame_id,
        model_id=det_result.model_id,
        data_provenance=det_result.data_provenance,
        image_width=w_frame,
        image_height=h_frame,
        centre_lat=centre_lat,
        centre_lon=centre_lon,
        gnss_source=gnss_source,
        geolocation_method=geolocation_method,
    )
    t3 = perf_counter()
    trace.append(
        AgentTraceStep(
            agent_name="Geospatial Placement Agent",
            role="Approximate coordinate mapping & zone clustering",
            status="completed",
            duration_ms=round((t3 - t2) * 1000.0, 1),
            summary=(
                f"Placed {len(records)} record(s) around ({centre_lat:.4f}, {centre_lon:.4f}) "
                f"using method='{geolocation_method}' (SIMULATED PLACEMENT, ±350 m)."
            ),
            provenance=f"{geolocation_method} (SIMULATED PLACEMENT)",
        )
    )

    # Agent 3: Risk & Priority Reasoning Agent
    t4 = perf_counter()
    priorities = compute_zone_priorities(
        records=records,
        flood_severity_overall=flood_est.severity_score,
        flood_mask=flood_est.mask,
        centre_lat=centre_lat,
        centre_lon=centre_lon,
        weights=weights,
    )
    t5 = perf_counter()
    top_z = priorities[0]
    trace.append(
        AgentTraceStep(
            agent_name="Priority Reasoning Agent",
            role="5-factor weighted zone scoring & deterministic rationale",
            status="completed",
            duration_ms=round((t5 - t4) * 1000.0, 1),
            summary=(
                f"Scored {len(priorities)} SIMULATED zones; highest is {top_z.display_name} "
                f"({top_z.tier}, {top_z.score:.1f}/100)."
            ),
            provenance="deterministic score + SIMULATED zone proxies",
        )
    )

    # Agent 4: Dispatch & Logistics Agent
    t6 = perf_counter()
    deployments = suggest_provisional_deployments(priorities)
    gaps = _compute_resource_gaps(priorities, deployments)
    t7 = perf_counter()
    trace.append(
        AgentTraceStep(
            agent_name="Dispatch & Logistics Agent",
            role="Provisional resource matching & gap alerting",
            status="completed",
            duration_ms=round((t7 - t6) * 1000.0, 1),
            summary=(
                f"Generated {len(deployments)} provisional dispatch plan(s); "
                f"flagged {len(gaps)} inventory gap warning(s)."
            ),
            provenance="SIMULATED inventory, provisional, human review required",
        )
    )

    return AssessmentBundle(
        detection_result=det_result,
        flood_estimate=flood_est,
        records=records,
        priorities=priorities,
        deployments=deployments,
        resource_gaps=gaps,
        agent_trace=trace,
    )
