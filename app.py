"""GAIAVOX — Earth-Observation & Flood Disaster Decision-Support Dashboard.

Experimental decision-support web app for PromptWars x TechSpark.
No API keys or LLMs required; runs CPU-only within Streamlit Cloud limits.
"""

from __future__ import annotations

import html
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import onnxruntime as ort
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.agents import AssessmentBundle, run_agentic_assessment
from src.detect import (
    UploadValidationError,
    get_cached_yolo_session,
    validate_uploaded_image,
)
from src.export import (
    build_incident_summary_text,
    records_to_csv_bytes,
    records_to_geojson,
    records_to_geojson_bytes,
)
from src.flood import FLOOD_DISCLAIMER
from src.map_view import build_disaster_map, generate_simulated_flood_scene
from src.priority import (
    DEFAULT_WEIGHTS,
    SIMULATED_RESOURCE_INVENTORY,
    TIER_STYLES,
    normalise_weights,
)
from src.records import records_to_dataframe

DEMO_REGION = "Chennai, Tamil Nadu"
DEFAULT_LAT = 13.0827
DEFAULT_LON = 80.2707
PERSISTENT_BANNER = (
    "Experimental decision-support tool. Simulated data and estimates are labelled. "
    "Human responders retain final authority."
)

st.set_page_config(
    page_title="GAIAVOX · Flood Disaster Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@dataclass(frozen=True)
class SidebarConfig:
    """User-selected runtime parameters from the sidebar."""

    centre_lat: float
    centre_lon: float
    conf_thresh: float
    force_sim: bool
    geolocation_method: str


def _inject_earthy_theme() -> None:
    """Apply forest-green, dark-olive, slate, and warm off-white styling with WCAG AA contrast."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F7F6F2;
            color: #1B2622;
        }
        [data-testid="stSidebar"] {
            background-color: #EAE7DF;
            border-right: 1px solid #C8C3B4;
        }
        .gaiavox-banner {
            background-color: #1B4332;
            color: #F7F6F2;
            padding: 0.65rem 1rem;
            border-radius: 6px;
            border-left: 5px solid #B45309;
            font-size: 0.92rem;
            font-weight: 600;
            margin-bottom: 0.85rem;
        }
        .gaiavox-hero {
            background: #233D31;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='320' height='120' viewBox='0 0 320 120'%3E%3Cpath d='M-20 80 Q 60 30 150 75 T 340 50' fill='none' stroke='%233A5A4A' stroke-width='1.1'/%3E%3Cpath d='M-20 100 Q 80 50 170 92 T 340 72' fill='none' stroke='%233A5A4A' stroke-width='0.9'/%3E%3Cpath d='M-20 55 Q 70 10 165 48 T 340 28' fill='none' stroke='%233A5A4A' stroke-width='0.8'/%3E%3C/svg%3E");
            color: #F7F6F2;
            padding: 1.05rem 1.25rem;
            border-radius: 8px;
            border: 1px solid #1B4332;
            margin-bottom: 1rem;
        }
        .gaiavox-hero h1 {
            margin: 0;
            font-size: 1.55rem;
            letter-spacing: 0.04em;
            color: #F7F6F2;
        }
        .gaiavox-hero p {
            margin: 0.25rem 0 0 0;
            font-size: 0.92rem;
            color: #E2E8E0;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #D4CFC2;
            border-top: 3px solid #2D6A4F;
            border-radius: 6px;
            padding: 0.75rem 0.9rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #334155;
            font-weight: 600;
        }
        .kpi-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #1B2622;
            margin-top: 0.15rem;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #334155;
            margin-top: 0.1rem;
        }
        .tier-pill {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 4px;
            color: #FFFFFF;
            font-size: 0.80rem;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Checking CPU object detection model...")
def load_yolo_resource() -> tuple[ort.InferenceSession | None, str]:
    """Load and cache the CPU ONNX Runtime session once per Streamlit worker."""
    return get_cached_yolo_session()


def _init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex[:10]
    if "input_rgb" not in st.session_state:
        st.session_state.input_rgb = generate_simulated_flood_scene()
        st.session_state.frame_id = "sample_chennai_flood_01"
        st.session_state.is_sample = True
        st.session_state.input_caption = (
            "Built-in SIMULATED aerial flood demo scene (Chennai, Tamil Nadu)."
        )
    if "weights" not in st.session_state:
        st.session_state.weights = {
            "people": 30,
            "flood_severity": 25,
            "road_accessibility": 20,
            "facility_proximity": 15,
            "resource_constraints": 10,
        }


def _find_local_sample_files() -> list[Path]:
    sample_dir = Path("data/sample")
    if not sample_dir.exists() or not sample_dir.is_dir():
        return []
    return sorted(
        [p for p in sample_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )


def _render_kpi_card(label: str, value: str, subtext: str) -> None:
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtext)
    st.markdown(
        f"""
        <div class="kpi-card" role="region" aria-label="{safe_label}: {safe_value}">
            <div class="kpi-label">{safe_label}</div>
            <div class="kpi-value">{safe_value}</div>
            <div class="kpi-sub">{safe_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> SidebarConfig:
    with st.sidebar:
        logo_path = Path("assets/logo.png")
        if logo_path.exists():
            st.image(
                str(logo_path),
                caption="GAIAVOX",
                alt="GAIAVOX Earth-observation logo",
                width="stretch",
            )

        st.markdown("## Frame Input & Controls")
        uploaded = st.file_uploader(
            "Upload aerial/UAV image (JPG or PNG, max 25 MB)",
            type=["jpg", "jpeg", "png"],
            help="Validated in memory only; images are never written to disk.",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            try:
                img_rgb = validate_uploaded_image(raw_bytes, uploaded.name)
                file_sig = f"upload_{uploaded.name}_{len(raw_bytes)}"
                if st.session_state.get("last_upload_sig") != file_sig:
                    st.session_state.input_rgb = img_rgb
                    st.session_state.frame_id = Path(uploaded.name).stem[:32]
                    st.session_state.is_sample = False
                    st.session_state.last_upload_sig = file_sig
                    st.session_state.input_caption = (
                        f"Uploaded frame '{uploaded.name}' ({img_rgb.shape[1]}x{img_rgb.shape[0]} px)."
                    )
            except UploadValidationError as exc:
                st.error(f"Upload rejected: {exc}")

        local_samples = _find_local_sample_files()
        chosen_sample = (
            st.selectbox(
                "Local sample in data/sample/",
                options=["Built-in simulated scene", *[p.name for p in local_samples]],
            )
            if local_samples
            else "Built-in simulated scene"
        )

        if st.button("Load sample", width="stretch"):
            if chosen_sample != "Built-in simulated scene":
                target = Path("data/sample") / chosen_sample
                try:
                    img_rgb = validate_uploaded_image(target.read_bytes(), target.name)
                    st.session_state.input_rgb = img_rgb
                    st.session_state.frame_id = target.stem
                    st.session_state.is_sample = True
                    st.session_state.input_caption = f"Sample image from data/sample/{target.name}."
                except UploadValidationError as exc:
                    st.error(f"Sample validation failed: {exc}")
            else:
                st.session_state.input_rgb = generate_simulated_flood_scene()
                st.session_state.frame_id = "sample_chennai_flood_01"
                st.session_state.is_sample = True
                st.session_state.input_caption = (
                    "Built-in SIMULATED aerial flood demo scene (Chennai, Tamil Nadu)."
                )
            st.session_state.pop("last_upload_sig", None)

        st.divider()
        st.markdown("## Map Reference Centre")
        st.caption(f"Demo region: {DEMO_REGION}. Coordinates placed around centre are APPROXIMATE.")
        centre_lat = st.number_input(
            "Reference Latitude",
            min_value=-89.9,
            max_value=89.9,
            value=DEFAULT_LAT,
            step=0.005,
            format="%.4f",
        )
        centre_lon = st.number_input(
            "Reference Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=DEFAULT_LON,
            step=0.005,
            format="%.4f",
        )
        geo_mode = st.radio(
            "Geolocation method label",
            options=["approximate", "manual"],
            index=0,
            help=(
                "'approximate' marks linear offsets around map centre; select 'manual' only "
                "when you have manually verified the reference coordinates above."
            ),
        )

        st.divider()
        st.markdown("## Detection Settings")
        conf_thresh = st.slider(
            "Confidence threshold",
            min_value=0.15,
            max_value=0.85,
            value=0.28,
            step=0.05,
        )
        force_sim = st.checkbox(
            "Preview Tier 3 simulated detections",
            value=False,
            help="Demonstrate clearly labelled SIMULATED sample detections regardless of ONNX availability.",
        )

    return SidebarConfig(
        centre_lat=float(centre_lat),
        centre_lon=float(centre_lon),
        conf_thresh=float(conf_thresh),
        force_sim=bool(force_sim),
        geolocation_method=str(geo_mode),
    )


def _render_agent_trace(bundle: AssessmentBundle) -> None:
    with st.expander("Deterministic Multi-Agent Decision Trace (No LLM)", expanded=False):
        st.caption(
            "Auditable 4-agent handoff log executed deterministically on CPU. "
            "Human responders retain final authority."
        )
        trace_rows = [
            {
                "Agent": step.agent_name,
                "Role": step.role,
                "Status": step.status,
                "Duration (ms)": step.duration_ms,
                "Summary": step.summary,
                "Provenance": step.provenance,
            }
            for step in bundle.agent_trace
        ]
        st.dataframe(trace_rows, width="stretch", hide_index=True)


def _render_overview_tab(bundle: AssessmentBundle, cfg: SidebarConfig) -> None:
    st.markdown("### Operational Situation Overview")
    det = bundle.detection_result
    flood = bundle.flood_estimate
    top_zone = bundle.priorities[0] if bundle.priorities else None
    top_style = TIER_STYLES.get(top_zone.tier if top_zone else "Medium", TIER_STYLES["Medium"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_kpi_card("Detection Path", det.model_id, f"Provenance: {det.data_provenance.upper()}")
    with c2:
        _render_kpi_card(
            "Detected Objects",
            str(len(bundle.records)),
            f"Placement: SIMULATED PLACEMENT ({cfg.geolocation_method})",
        )
    with c3:
        _render_kpi_card(
            "Flood Extent Proxy",
            f"{flood.water_coverage_pct:.1f}%",
            FLOOD_DISCLAIMER,
        )
    with c4:
        z_score = f"{top_zone.score:.1f}/100" if top_zone else "N/A"
        z_tier = f"{top_style['shape']} {top_zone.tier}" if top_zone else "N/A"
        _render_kpi_card(
            "Top Zone (SIMULATED)",
            z_tier,
            f"{top_zone.display_name if top_zone else ''} · {z_score}",
        )

    st.info(det.status_note)
    for gap_msg in bundle.resource_gaps:
        st.warning(gap_msg)

    map_col, panel_col = st.columns([1.65, 1.0], gap="medium")
    with map_col:
        st.markdown("#### Interactive Disaster Map (SIMULATED PLACEMENT & Layers)")
        overview_map = build_disaster_map(
            cfg.centre_lat, cfg.centre_lon, bundle.records, bundle.priorities
        )
        st_folium(
            overview_map,
            height=440,
            use_container_width=True,
            returned_objects=[],
            key="overview_folium_map",
        )
        st.caption(
            "Map attribution: © OpenStreetMap contributors / Esri World Imagery. "
            "Markers show approximate SIMULATED PLACEMENT around map centre (±350 m)."
        )
    with panel_col:
        st.markdown("#### Response Priorities (3 SIMULATED Zones)")
        for zp in bundle.priorities:
            st_info = TIER_STYLES[zp.tier]
            st.markdown(
                f'<span class="tier-pill" style="background:{st_info["color"]};">'
                f'{st_info["shape"]} {zp.tier} · {zp.score:.1f}/100</span> '
                f"<strong>{zp.display_name}</strong>",
                unsafe_allow_html=True,
            )
            st.caption(zp.reason)

        st.markdown("#### Annotated Frame Preview")
        st.image(
            det.annotated_rgb,
            caption=f"{st.session_state.input_caption} | Model: {det.model_id}",
            alt=(
                f"Annotated aerial frame showing {len(bundle.records)} detected objects "
                f"using {det.model_id}."
            ),
            width="stretch",
        )

    _render_agent_trace(bundle)


def _render_detection_tab(
    bundle: AssessmentBundle, records_df: pd.DataFrame, cfg: SidebarConfig
) -> None:
    st.markdown("### Object Detection & Heuristic Flood Estimate")
    det = bundle.detection_result
    flood = bundle.flood_estimate
    h_frame, w_frame = det.annotated_rgb.shape[:2]

    st.info(f"**Active Fallback Path:** {det.status_note}")

    col_det, col_flood = st.columns(2, gap="medium")
    with col_det:
        st.markdown("#### Annotated Detections")
        st.image(
            det.annotated_rgb,
            caption=(
                f"Annotated frame ({w_frame}x{h_frame} px) using {det.model_id} "
                f"[{det.data_provenance}]. {len(bundle.records)} detection(s) shown."
            ),
            alt=(
                f"Aerial flood frame with {len(bundle.records)} bounding boxes labelled by class "
                f"and confidence from {det.model_id}."
            ),
            width="stretch",
        )
    with col_flood:
        st.markdown("#### Flood-Region Estimate Overlay")
        st.image(
            flood.overlay_rgb,
            caption=(
                f"Water-like region coverage: {flood.water_coverage_pct:.2f}% "
                f"(severity index {flood.severity_score:.2f}). "
                f"WARNING: {FLOOD_DISCLAIMER}. Never interpret as proof of damage."
            ),
            alt=(
                f"Heuristic floodwater mask overlay highlighting approximately "
                f"{flood.water_coverage_pct:.1f}% water-like pixels; not a validated model."
            ),
            width="stretch",
        )

    st.markdown("#### Detection Records Table (SIMULATED PLACEMENT)")
    st.caption(
        "Documented coordinate rule: bounding-box centres are linearly offset around "
        f"({cfg.centre_lat:.4f}, {cfg.centre_lon:.4f}) within ±0.015°. Tagged "
        f"geolocation_method='{cfg.geolocation_method}' and SIMULATED PLACEMENT — "
        "never verified GPS/UAV coordinates."
    )

    f1, f2, f3 = st.columns(3)
    classes = sorted(records_df["class"].unique().tolist()) if not records_df.empty else []
    zones = sorted(records_df["zone_id"].unique().tolist()) if not records_df.empty else []
    with f1:
        sel_classes = st.multiselect("Filter by class", options=classes, default=classes)
    with f2:
        sel_zones = st.multiselect("Filter by zone", options=zones, default=zones)
    with f3:
        sort_col = st.selectbox(
            "Sort records by",
            options=["confidence", "class", "zone_id", "detection_id"],
            index=0,
        )

    if not records_df.empty:
        filtered_df = records_df[
            records_df["class"].isin(sel_classes) & records_df["zone_id"].isin(sel_zones)
        ].sort_values(by=sort_col, ascending=(sort_col != "confidence"))
        st.dataframe(filtered_df, width="stretch", hide_index=True)
    else:
        st.warning("No detections above current confidence threshold.")


def _render_map_tab(
    bundle: AssessmentBundle, records_df: pd.DataFrame, cfg: SidebarConfig
) -> None:
    st.markdown("### Interactive Earth-Observation & Disaster Map")
    st.caption(
        "Toggle Satellite Imagery, Street Map, Flood Zones (SIMULATED), Blocked Roads (SIMULATED), "
        "Damaged Buildings (SIMULATED), Emergency Facilities (SIMULATED), and Detection markers. "
        "© OpenStreetMap contributors."
    )
    full_map = build_disaster_map(
        cfg.centre_lat, cfg.centre_lon, bundle.records, bundle.priorities
    )
    st_folium(
        full_map,
        height=560,
        use_container_width=True,
        returned_objects=[],
        key="main_folium_map",
    )

    st.markdown("#### Accessible Spatial Summary & Marker Table")
    st.caption(
        "Screen-reader and keyboard-accessible summary of all mapped zones and markers "
        "(coordinates are SIMULATED PLACEMENT, approximate)."
    )
    for zp in bundle.priorities:
        st_info = TIER_STYLES[zp.tier]
        st.markdown(
            f"- **{st_info['shape']} {zp.display_name}** — {zp.tier} ({zp.score:.1f}/100): "
            f"{zp.people_count} person(s), {zp.vehicle_boat_count} vehicle/boat cue(s) near "
            f"({zp.centre_lat:.4f}, {zp.centre_lon:.4f})."
        )

    if not records_df.empty:
        zone_tier_map = {z.zone_id: f"{TIER_STYLES[z.tier]['shape']} {z.tier}" for z in bundle.priorities}
        alt_df = records_df[
            [
                "detection_id",
                "class",
                "confidence",
                "zone_id",
                "lat",
                "lon",
                "geolocation_method",
                "location_uncertainty_m",
                "data_provenance",
            ]
        ].copy()
        alt_df.insert(3, "priority_tier", alt_df["zone_id"].map(zone_tier_map))
        alt_df["placement_label"] = "SIMULATED PLACEMENT"
        st.dataframe(alt_df, width="stretch", hide_index=True)
    else:
        st.info("No detection markers are currently placed on the map.")


def _render_priority_tab(bundle: AssessmentBundle) -> None:
    st.markdown("### Weighted Priority Scoring & Provisional Allocation")
    st.caption(
        "Adjust factor weights below (automatically normalised to 100%). "
        "Tiers: Critical 80-100 · High 60-79 · Medium 40-59 · Low 0-39."
    )

    w_cols = st.columns(5)
    with w_cols[0]:
        w_people = st.slider(
            "People exposure (%)", 0, 100, st.session_state.weights["people"], 5
        )
    with w_cols[1]:
        w_flood = st.slider(
            "Flood severity (%)", 0, 100, st.session_state.weights["flood_severity"], 5
        )
    with w_cols[2]:
        w_road = st.slider(
            "Road accessibility [SIM] (%)",
            0,
            100,
            st.session_state.weights["road_accessibility"],
            5,
        )
    with w_cols[3]:
        w_fac = st.slider(
            "Facility proximity [SIM] (%)",
            0,
            100,
            st.session_state.weights["facility_proximity"],
            5,
        )
    with w_cols[4]:
        w_res = st.slider(
            "Resource constraints [SIM] (%)",
            0,
            100,
            st.session_state.weights["resource_constraints"],
            5,
        )

    new_weights = {
        "people": w_people,
        "flood_severity": w_flood,
        "road_accessibility": w_road,
        "facility_proximity": w_fac,
        "resource_constraints": w_res,
    }
    if new_weights != st.session_state.weights:
        st.session_state.weights = new_weights
        st.rerun()

    norm_w = normalise_weights({k: float(v) for k, v in new_weights.items()})
    st.caption(
        "Effective normalised weights: "
        + ", ".join(f"{k.replace('_', ' ')} {v * 100:.0f}%" for k, v in norm_w.items())
        + f" (default baseline: {int(DEFAULT_WEIGHTS['people']*100)}/"
        f"{int(DEFAULT_WEIGHTS['flood_severity']*100)}/"
        f"{int(DEFAULT_WEIGHTS['road_accessibility']*100)}/"
        f"{int(DEFAULT_WEIGHTS['facility_proximity']*100)}/"
        f"{int(DEFAULT_WEIGHTS['resource_constraints']*100)}%)."
    )

    st.markdown("#### Zone Score Breakdown (3 SIMULATED Zones)")
    for zp in bundle.priorities:
        st_info = TIER_STYLES[zp.tier]
        with st.expander(
            f"{st_info['shape']} {zp.display_name} — {zp.tier} ({zp.score:.1f}/100)",
            expanded=True,
        ):
            st.write(zp.reason)
            bd_rows: list[dict[str, Any]] = [
                {
                    "Factor": "People detected (frame cue)",
                    "Provenance": bundle.detection_result.data_provenance,
                    "Normalised (0-1)": zp.factors["people"],
                    "Weighted Pts": zp.weighted_contributions["people"],
                },
                {
                    "Factor": "Flood severity (heuristic mask)",
                    "Provenance": "heuristic estimate",
                    "Normalised (0-1)": zp.factors["flood_severity"],
                    "Weighted Pts": zp.weighted_contributions["flood_severity"],
                },
                {
                    "Factor": "Road accessibility blockages",
                    "Provenance": "SIMULATED",
                    "Normalised (0-1)": zp.factors["road_accessibility"],
                    "Weighted Pts": zp.weighted_contributions["road_accessibility"],
                },
                {
                    "Factor": "Critical-facility proximity",
                    "Provenance": "SIMULATED",
                    "Normalised (0-1)": zp.factors["facility_proximity"],
                    "Weighted Pts": zp.weighted_contributions["facility_proximity"],
                },
                {
                    "Factor": "Resource constraints",
                    "Provenance": "SIMULATED",
                    "Normalised (0-1)": zp.factors["resource_constraints"],
                    "Weighted Pts": zp.weighted_contributions["resource_constraints"],
                },
            ]
            st.dataframe(bd_rows, width="stretch", hide_index=True)

    st.markdown(
        "#### Provisional Resource Allocation (SIMULATED inventory, provisional, human review required)"
    )
    for gap_msg in bundle.resource_gaps:
        st.warning(gap_msg)

    inv_col, alloc_col = st.columns([1.0, 1.6], gap="medium")
    with inv_col:
        st.markdown("**Simulated Available Inventory**")
        st.dataframe(SIMULATED_RESOURCE_INVENTORY, width="stretch", hide_index=True)
    with alloc_col:
        st.markdown("**Provisional Deployment Suggestions**")
        st.dataframe(bundle.deployments, width="stretch", hide_index=True)

    _render_agent_trace(bundle)


def _render_export_tab(bundle: AssessmentBundle, cfg: SidebarConfig) -> None:
    st.markdown("### Export Field Records, GeoJSON & Incident Summary")
    st.caption(
        f"All exports retain provenance metadata (`data_provenance`, "
        f"`geolocation_method='{cfg.geolocation_method}'`, `location_uncertainty_m`, "
        "and `SIMULATED PLACEMENT` notices)."
    )

    csv_bytes = records_to_csv_bytes(bundle.records)
    geojson_bytes = records_to_geojson_bytes(
        bundle.records, cfg.centre_lat, cfg.centre_lon, DEMO_REGION
    )
    summary_text = build_incident_summary_text(
        session_id=st.session_state.session_id,
        region_name=DEMO_REGION,
        centre_lat=cfg.centre_lat,
        centre_lon=cfg.centre_lon,
        model_status=bundle.detection_result.status_note,
        flood_coverage_pct=bundle.flood_estimate.water_coverage_pct,
        records=bundle.records,
        priorities=bundle.priorities,
        deployments=bundle.deployments,
    )

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "Download CSV Records",
            data=csv_bytes,
            file_name=f"gaiavox_detections_{st.session_state.session_id}.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "Download GeoJSON ([lon, lat])",
            data=geojson_bytes,
            file_name=f"gaiavox_detections_{st.session_state.session_id}.geojson",
            mime="application/geo+json",
            width="stretch",
        )
    with dl3:
        st.download_button(
            "Download Incident Summary (.txt)",
            data=summary_text.encode("utf-8"),
            file_name=f"gaiavox_summary_{st.session_state.session_id}.txt",
            mime="text/plain",
            width="stretch",
        )

    with st.expander("Preview Incident Summary", expanded=True):
        st.code(summary_text, language="text")

    with st.expander("Preview GeoJSON Payload"):
        st.json(records_to_geojson(bundle.records, cfg.centre_lat, cfg.centre_lon, DEMO_REGION))


def _render_about_tab() -> None:
    st.markdown("### About GAIAVOX & Honest System Limitations")
    st.markdown(
        """
        **GAIAVOX** is a prototype flood disaster assessment and response decision-support
        dashboard built for **PromptWars x TechSpark**.

        #### What is Real vs. Simulated / Heuristic
        - **Real:** Upload validation (type, size, EXIF-safe decode), CPU object detection via
          YOLOv8n ONNX (when downloadable) or OpenCV HOG person detection, deterministic 4-agent
          orchestration trace, weighted scoring, RFC 7946 `[lon, lat]` GeoJSON export, CSV export,
          and text summary generation.
        - **Heuristic:** Flood-region water mask uses HSV/LAB colour and Sobel gradient smoothness
          cues (`Heuristic estimate, not a validated model`).
        - **Simulated:** Map coordinates (`SIMULATED PLACEMENT` offset around Chennai centre),
          3 response zones, road blockage / damaged building / facility proxies, resource inventory,
          and Tier 3 demo detections when used.

        #### Explicit Non-Claims
        - Does **not** perform automatic UAV georeferencing from EXIF/telemetry metadata.
        - Does **not** integrate live satellite/SAR feeds, NavIC, or NMEA streams.
        - Does **not** claim edge deployment or the 10 m geolocation accuracy target.
        - Does **not** use an LLM or external paid APIs; explanations are deterministic templates.
        """
    )


def main() -> None:
    """Entrypoint for the GAIAVOX Streamlit decision-support application."""
    _inject_earthy_theme()
    _init_session_state()
    cfg = _render_sidebar()

    st.markdown(
        f'<div class="gaiavox-banner" role="alert">⚠️ {PERSISTENT_BANNER}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="gaiavox-hero" role="banner">
            <h1>GAIAVOX · Earth-Observation &amp; Flood Response Intelligence</h1>
            <p>Demo Region: {DEMO_REGION} ({cfg.centre_lat:.4f}, {cfg.centre_lon:.4f}) ·
            Active Frame: <code>{st.session_state.frame_id}</code> ·
            Session: <code>{st.session_state.session_id}</code></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    yolo_session, yolo_status = load_yolo_resource()
    weights_float = {k: float(v) for k, v in st.session_state.weights.items()}

    bundle = run_agentic_assessment(
        image_rgb=st.session_state.input_rgb,
        session_id=st.session_state.session_id,
        frame_id=st.session_state.frame_id,
        yolo_session=yolo_session,
        yolo_status=yolo_status,
        centre_lat=cfg.centre_lat,
        centre_lon=cfg.centre_lon,
        conf_threshold=cfg.conf_thresh,
        is_sample_image=st.session_state.is_sample,
        force_simulated_fallback=cfg.force_sim,
        geolocation_method=cfg.geolocation_method,
        weights=weights_float,
    )
    records_df = records_to_dataframe(bundle.records)

    tabs = st.tabs(
        ["Overview", "Detection", "Map", "Priority", "Export", "About / Limitations"]
    )
    with tabs[0]:
        _render_overview_tab(bundle, cfg)
    with tabs[1]:
        _render_detection_tab(bundle, records_df, cfg)
    with tabs[2]:
        _render_map_tab(bundle, records_df, cfg)
    with tabs[3]:
        _render_priority_tab(bundle)
    with tabs[4]:
        _render_export_tab(bundle, cfg)
    with tabs[5]:
        _render_about_tab()


if __name__ == "__main__":
    main()
