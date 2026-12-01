"""Comprehensive unit and integration tests for GAIAVOX modules."""

from __future__ import annotations

import csv
import io
import json

import numpy as np
import pytest
from PIL import Image

from src.agents import run_agentic_assessment
from src.detect import (
    UploadValidationError,
    resize_for_inference,
    run_detection_pipeline,
    run_hog_person_detector,
    validate_uploaded_image,
)
from src.export import (
    build_incident_summary_text,
    records_to_csv_bytes,
    records_to_geojson,
    records_to_geojson_bytes,
)
from src.flood import FLOOD_DISCLAIMER, estimate_flood_region
from src.map_view import build_disaster_map, generate_simulated_flood_scene
from src.priority import (
    DEFAULT_WEIGHTS,
    classify_tier,
    compute_weighted_score,
    compute_zone_priorities,
    normalise_weights,
    suggest_provisional_deployments,
)
from src.records import RECORD_COLUMNS, build_detection_records, records_to_dataframe


def _make_image_bytes(width: int = 64, height: int = 64, fmt: str = "PNG") -> bytes:
    arr = np.full((height, width, 3), 120, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def _sample_records():
    raw = [
        {"class": "person", "confidence": 0.91, "bbox": [100, 60, 150, 140]},
        {"class": "boat", "confidence": 0.87, "bbox": [400, 220, 520, 290]},
        {"class": "car", "confidence": 0.78, "bbox": [700, 420, 810, 490]},
    ]
    return build_detection_records(
        raw_detections=raw,
        session_id="test123456",
        frame_id="frame_01",
        model_id="simulated-sample-v1",
        data_provenance="simulated",
        image_width=960,
        image_height=540,
        centre_lat=13.0827,
        centre_lon=80.2707,
        gnss_source="simulated",
        geolocation_method="approximate",
    )


def test_priority_score_and_tiers() -> None:
    """Verify weighted score computation, normalisation, and tier thresholds."""
    assert pytest.approx(sum(DEFAULT_WEIGHTS.values()), rel=1e-6) == 1.0

    full_score, _ = compute_weighted_score(
        {k: 1.0 for k in DEFAULT_WEIGHTS},
        DEFAULT_WEIGHTS,
    )
    assert full_score == 100.0
    assert classify_tier(100.0) == "Critical"
    assert classify_tier(80.0) == "Critical"
    assert classify_tier(79.9) == "High"
    assert classify_tier(60.0) == "High"
    assert classify_tier(59.9) == "Medium"
    assert classify_tier(40.0) == "Medium"
    assert classify_tier(39.9) == "Low"
    assert classify_tier(0.0) == "Low"


def test_normalise_weights_handles_zero_sum() -> None:
    """Zero or negative weights must safely fall back to DEFAULT_WEIGHTS."""
    fallback = normalise_weights(dict.fromkeys(DEFAULT_WEIGHTS, 0.0))
    assert pytest.approx(sum(fallback.values()), rel=1e-6) == 1.0
    assert fallback["people"] == pytest.approx(DEFAULT_WEIGHTS["people"], rel=1e-6)


def test_zone_priorities_and_deployments_empty_records() -> None:
    """Priority scoring and provisional dispatch must handle empty detection lists."""
    priorities = compute_zone_priorities(
        records=[],
        flood_severity_overall=0.2,
        flood_mask=None,
        centre_lat=13.0827,
        centre_lon=80.2707,
    )
    assert len(priorities) == 3
    assert all(0.0 <= z.score <= 100.0 for z in priorities)
    deployments = suggest_provisional_deployments(priorities)
    assert len(deployments) == 3
    assert all("SIMULATED inventory" in d["status"] for d in deployments)


def test_geojson_validity_and_lon_lat_order() -> None:
    """Verify exported GeoJSON is RFC 7946 FeatureCollection with [lon, lat] Point coordinates."""
    records = _sample_records()
    geojson_dict = records_to_geojson(records, centre_lat=13.0827, centre_lon=80.2707)
    raw_bytes = records_to_geojson_bytes(records, centre_lat=13.0827, centre_lon=80.2707)
    parsed = json.loads(raw_bytes.decode("utf-8"))

    assert geojson_dict["type"] == "FeatureCollection"
    assert parsed["type"] == "FeatureCollection"
    assert len(parsed["features"]) == len(records)

    for rec, feat in zip(records, parsed["features"], strict=True):
        assert feat["type"] == "Feature"
        assert feat["geometry"]["type"] == "Point"
        coords = feat["geometry"]["coordinates"]
        assert coords == [rec.lon, rec.lat]
        assert coords[0] > coords[1]
        assert feat["properties"]["geolocation_method"] == "approximate"
        assert "SIMULATED PLACEMENT" in feat["properties"]["placement_notice"]


def test_csv_schema_and_empty_dataframe() -> None:
    """Verify CSV export contains every required schema column and handles empty records."""
    empty_df = records_to_dataframe([])
    assert list(empty_df.columns) == RECORD_COLUMNS
    assert empty_df.empty

    records = _sample_records()
    csv_bytes = records_to_csv_bytes(records)
    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8")))

    assert reader.fieldnames == RECORD_COLUMNS
    rows = list(reader)
    assert len(rows) == len(records)
    for row in rows:
        assert row["geolocation_method"] in {"approximate", "manual"}
        assert row["gnss_source"] in {"unknown", "simulated"}
        assert row["data_provenance"] in {"real", "simulated", "approximate"}
        assert float(row["location_uncertainty_m"]) >= 100.0


def test_records_manual_and_invalid_method_sanitisation() -> None:
    """Manual geolocation is preserved; invalid geolocation values default to approximate."""
    raw = [{"class": "person", "confidence": 0.85, "bbox": [10, 10, 50, 50]}]
    manual = build_detection_records(
        raw, "s1", "f1", "m1", "real", 400, 300, 13.0, 80.0, geolocation_method="manual"
    )
    assert manual[0].geolocation_method == "manual"

    sanitised = build_detection_records(
        raw, "s1", "f1", "m1", "real", 400, 300, 13.0, 80.0, geolocation_method="gps_rtk"
    )
    assert sanitised[0].geolocation_method == "approximate"


def test_upload_validation_rules() -> None:
    """Verify upload validation accepts PNG/JPEG and rejects bad extensions, sizes, and payloads."""
    valid_png = _make_image_bytes(64, 48, "PNG")
    arr_png = validate_uploaded_image(valid_png, "drone_frame.png")
    assert arr_png.shape == (48, 64, 3)

    valid_jpg = _make_image_bytes(64, 48, "JPEG")
    arr_jpg = validate_uploaded_image(valid_jpg, "drone_frame.jpg")
    assert arr_jpg.shape == (48, 64, 3)

    with pytest.raises(UploadValidationError):
        validate_uploaded_image(valid_png, "not_an_image.txt")

    with pytest.raises(UploadValidationError):
        validate_uploaded_image(b"", "empty.png")

    with pytest.raises(UploadValidationError):
        validate_uploaded_image(valid_png, "too_big.png", max_bytes=10)

    with pytest.raises(UploadValidationError):
        validate_uploaded_image(b"corrupted-bytes-not-a-jpg", "bad.jpg")


def test_resize_for_inference_caps_large_frames() -> None:
    """Large input frames must downscale while preserving aspect ratio."""
    large = np.zeros((1600, 2400, 3), dtype=np.uint8)
    resized = resize_for_inference(large, max_dim=960)
    assert max(resized.shape[:2]) == 960
    assert resized.shape[1] > resized.shape[0]


def test_flood_heuristic_and_fallback_pipeline() -> None:
    """Verify flood mask returns heuristic disclaimer and detection pipeline falls back cleanly."""
    scene = generate_simulated_flood_scene()
    flood_est = estimate_flood_region(scene)
    assert flood_est.label == FLOOD_DISCLAIMER
    assert 0.0 <= flood_est.water_coverage_pct <= 100.0
    assert 0.0 <= flood_est.severity_score <= 1.0

    result = run_detection_pipeline(
        image_rgb=scene,
        yolo_session=None,
        yolo_status="offline test",
        is_sample_image=True,
        force_simulated_fallback=True,
    )
    assert result.fallback_tier == "simulated_sample"
    assert result.data_provenance == "simulated"
    assert len(result.detections) > 0


def test_hog_detector_small_frame_guard() -> None:
    """HOG detector must return empty list gracefully on undersized frames."""
    tiny = np.zeros((64, 48, 3), dtype=np.uint8)
    assert run_hog_person_detector(tiny) == []


def test_agentic_assessment_trace_and_summary() -> None:
    """Verify 4-agent deterministic orchestrator emits complete trace and incident summary."""
    scene = generate_simulated_flood_scene()
    bundle = run_agentic_assessment(
        image_rgb=scene,
        session_id="sess999",
        frame_id="sample_01",
        yolo_session=None,
        yolo_status="test mode",
        centre_lat=13.0827,
        centre_lon=80.2707,
        is_sample_image=True,
        force_simulated_fallback=True,
    )
    assert len(bundle.agent_trace) == 4
    assert all(step.status == "completed" for step in bundle.agent_trace)
    assert len(bundle.priorities) == 3

    summary = build_incident_summary_text(
        session_id="sess999",
        region_name="Chennai, Tamil Nadu",
        centre_lat=13.0827,
        centre_lon=80.2707,
        model_status=bundle.detection_result.status_note,
        flood_coverage_pct=bundle.flood_estimate.water_coverage_pct,
        records=bundle.records,
        priorities=bundle.priorities,
        deployments=bundle.deployments,
    )
    assert "Human responders retain final authority." in summary
    assert "SIMULATED PLACEMENT" in summary
    assert "Heuristic estimate, not a validated model" in summary


def test_folium_map_layers_and_attribution() -> None:
    """Verify Folium map includes required layers, non-colour legend, and OSM attribution."""
    records = _sample_records()
    priorities = compute_zone_priorities(records, 0.4, None, 13.0827, 80.2707)
    fmap = build_disaster_map(13.0827, 80.2707, records, priorities)
    rendered = fmap.get_root().render()
    assert "OpenStreetMap contributors" in rendered
    assert "GAIAVOX Legend (SIMULATED PLACEMENT)" in rendered
    assert "Flood Zones (SIMULATED)" in rendered
