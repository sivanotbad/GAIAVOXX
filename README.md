<<<<<<< HEAD
# GAIAVOXX
GAIAVOX is an AI-powered disaster assessment and emergency response platform that combines aerial imagery, geospatial intelligence and multi-agent AI to detect damage, assess risk and support faster, smarter emergency response.
=======
# GAIAVOX — Flood Disaster Assessment & Response Decision-Support Dashboard

> **Experimental decision-support tool. Simulated data and estimates are labelled. Human responders retain final authority.**

**GAIAVOX** is an Earth-observation and flood disaster decision-support prototype built for **PromptWars × TechSpark** (*Agentic AI-Powered Disaster Assessment and Emergency Response System*).

**One-line pitch:** *An earthy, map-first flood assessment dashboard that turns aerial/UAV imagery into transparent object detections, heuristic water-extent overlays, weighted zone priorities, and exportable field intelligence—CPU-only and API-key-free.*

- **Demo region:** Chennai, Tamil Nadu (`13.0827, 80.2707`)
- **Repository:** <https://github.com/sivanotbad/GAIAVOX> (`main` branch)
- **Demo media:** Built-in deterministic synthetic aerial flood scene (`generate_simulated_flood_scene`), plus optional user upload (`.jpg`/`.png`, up to 25 MB) or local files placed in `data/sample/`.

---

## Real vs. Simulated & Heuristic Capabilities

| Component | Status | Notes & Honesty Labelling |
|---|---|---|
| Image upload validation | **Real** | Validates extension, size (<= 25 MB), MIME/PIL integrity, EXIF orientation; never persists uploaded images to disk. |
| Object detection fallback chain | **Real (Tier 1 & 2) / Simulated (Tier 3)** | **Tier 1:** YOLOv8n ONNX via `onnxruntime` + OpenCV NMS (`person, car, motorcycle, bus, truck, boat`) cached in OS temp dir from HuggingFace. **Tier 2:** OpenCV built-in HOG person detector. **Tier 3:** Clearly labelled `SIMULATED` sample detections on demo scene. Active path is always reported in the UI. |
| Flood-region water mask | **Heuristic Estimate** | HSV/LAB colour + Sobel low-texture mask. Explicitly labelled *"Heuristic estimate, not a validated model"*. Never treated as proof of damage. |
| Map coordinates & zones | **SIMULATED PLACEMENT** | Bounding-box centres are linearly offset ±0.015° around the user-chosen map centre. Tagged `geolocation_method="approximate"`, `location_uncertainty_m=350`, and `SIMULATED PLACEMENT`. |
| Map infrastructure layers | **SIMULATED** | Flood zones, blocked roads, damaged building proxies, and emergency facilities are simulated layers for UI decision-support context. |
| Priority scoring & explanations | **Real (Deterministic) + Simulated Inputs** | Weighted scoring across 5 normalised factors (default: people 30%, flood 25%, road access 20%, facility proximity 15%, resource constraints 10%). Explanations are deterministic templates—no LLM. |
| Resource inventory & allocation | **SIMULATED** | Rescue team, inflatable boat, and medical kit inventory labelled *"SIMULATED inventory, provisional, human review required"*. |
| CSV, GeoJSON & Summary export | **Real** | Valid RFC 7946 GeoJSON `FeatureCollection` (`[lon, lat]` Point coordinates), 15-column CSV schema, and `.txt` summary with full provenance fields. |

---

## Sensible Defaults Assumed

- **Map centre:** `13.0827, 80.2707` (Chennai, Tamil Nadu) with `±0.015°` approximate placement span and `350 m` declared uncertainty.
- **Demo media:** Built-in synthetic aerial flood scene generated deterministically in memory so no binary dataset or weights are committed.
- **Model caching:** YOLOv8n ONNX (~12.7 MB) is downloaded on demand to the OS temporary directory and cached with `@st.cache_resource`; if unreachable or offline, the app falls back to OpenCV HOG and then simulated sample detections.
- **Upload cap:** `25 MB` configured in `.streamlit/config.toml` and enforced in `src/detect.py`.

---

## Run Locally (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
ruff check .
streamlit run app.py
```

---

## Deploy to Streamlit Community Cloud

1. Push this repository (`main` branch) to `https://github.com/sivanotbad/GAIAVOX`.
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select repository `sivanotbad/GAIAVOX`, branch `main`, and main file path `app.py`.
4. Leave secrets empty (no API keys required) and click **Deploy**.

---

## Problem Statement Alignment

| PromptWars × TechSpark Requirement | GAIAVOX Implementation |
|---|---|
| Rapid aerial/drone imagery intake | Sidebar JPG/PNG upload with validation + one-click `Load sample` (`src/detect.py`) |
| Multi-class victim/vehicle/boat detection | 3-tier fallback: YOLOv8n ONNX (`onnxruntime`) -> OpenCV HOG -> Simulated sample (`src/detect.py`) |
| Flood extent estimation | HSV/LAB + gradient smoothness water mask with disclaimer (`src/flood.py`) |
| Geospatial situational awareness | Interactive Folium map with Satellite/OSM tiles, priority markers, non-colour cues, accessible table (`src/map_view.py`) |
| Prioritised triage & resource allocation | Configurable 5-factor weighted scoring across 3 simulated zones + provisional dispatch (`src/priority.py`) |
| Multi-agent assessment orchestrator | Deterministic 4-agent pipeline (`Vision`, `Geospatial`, `Priority`, `Dispatch`) with auditable trace (`src/agents.py`, no LLM) |
| Interoperable emergency data export | CSV (15-field schema), RFC 7946 GeoJSON `[lon, lat]`, and incident summary `.txt` (`src/export.py`) |
| Automatic UAV georeferencing from EXIF/telemetry | **Future work** (explicitly not claimed; uses documented approximate or manual placement) |
| NavIC / NMEA GNSS stream ingest | **Future work** |
| Satellite / SAR tasking & LLM briefing | **Future work** |
| Edge deployment & <= 10 m geolocation accuracy | **Future work** |

---

## Explicit Limitations & Future Work

**Current Limitations (Do Not Misinterpret):**
- No automatic UAV georeferencing, orthorectification, or NMEA/NavIC GNSS parsing.
- No live satellite/SAR ingestion or verified road-network/facility GIS feeds.
- No 10 m geolocation accuracy claim; all coordinates carry honest approximate uncertainty (`350 m`).
- No edge deployment optimisation or multi-frame video tracking.
- Detections and heuristic water masks are decision-support cues, never proof of structural damage.

**Future Work:**
1. Real UAV georeferencing from camera intrinsics, gimbal pose, and DEM ray-casting.
2. Live NavIC / NMEA GNSS ingest and uncertainty propagation.
3. Multi-agent orchestrator and grounded LLM briefing generator (with deterministic fallback).
4. Video stream pipeline with cross-frame tracking and deduplication.
5. Real OpenStreetMap / government road-network and critical-facility GIS integration.
6. Quantitative georeferencing evaluation against surveyed ground-truth checkpoints.
>>>>>>> f6ce6ff (feat: working slice)
