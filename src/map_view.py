"""Folium map builder and built-in simulated aerial flood scene generator."""

from __future__ import annotations

import html

import cv2
import folium
import numpy as np

from src.priority import TIER_STYLES, ZonePriority
from src.records import DetectionRecord


def generate_simulated_flood_scene(width: int = 960, height: int = 540) -> np.ndarray:
    """Create a deterministic, realistic synthetic aerial flood image (RGB).

    Combines urban roadway corridors, rooftops, vegetation patches, and
    muddy/slate standing floodwater so heuristic flood segmentation and
    simulated detections align cleanly without committing binary media.
    """
    rng = np.random.default_rng(42)
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Base urban ground / asphalt slate
    img[:, :] = (88, 94, 86)

    # Subtle elevation/terrain texture noise
    noise = rng.integers(-8, 9, size=(height, width, 1), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Vegetation / park strips (vivid green so flood heuristic suppresses them)
    cv2.rectangle(img, (20, 20), (190, 240), (52, 118, 56), -1)
    cv2.rectangle(img, (760, 280), (940, 515), (48, 112, 54), -1)

    # Arterial roads (light slate-grey)
    cv2.rectangle(img, (0, 245), (width, 325), (125, 130, 128), -1)
    cv2.rectangle(img, (380, 0), (455, height), (120, 125, 124), -1)
    # Dashed road markings
    for x in range(15, width, 45):
        cv2.rectangle(img, (x, 282), (x + 22, 287), (225, 222, 210), -1)

    # Muddy floodwater basins (ochre/silt brown & murky slate-teal)
    # Zone-A upper flood basin
    cv2.ellipse(img, (480, 125), (300, 92), 4, 0, 360, (118, 96, 68), -1)
    cv2.ellipse(img, (515, 132), (210, 62), -3, 0, 360, (92, 102, 98), -1)
    # Zone-B central inundation over roadway
    cv2.ellipse(img, (240, 295), (155, 68), -6, 0, 360, (112, 92, 66), -1)
    # Zone-C lower-right lowland floodwater
    cv2.ellipse(img, (680, 425), (210, 88), 5, 0, 360, (86, 104, 106), -1)

    # Urban rooftops (terracotta, off-white, dark slate)
    rooftops = [
        ((210, 35), (295, 105), (168, 158, 145)),
        ((690, 35), (810, 115), (156, 98, 78)),
        ((60, 355), (175, 455), (185, 178, 166)),
        ((205, 375), (330, 470), (144, 88, 72)),
        ((485, 345), (585, 420), (172, 168, 158)),
    ]
    for (x1, y1), (x2, y2), col in rooftops:
        cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (62, 64, 60), 2)

    # Subtle silhouettes for boat, cars, truck, and stranded persons
    # Boat in Zone-A floodwater
    cv2.ellipse(img, (525, 150), (48, 16), 0, 0, 360, (205, 120, 42), -1)
    # Vehicles in Zone-B
    cv2.rectangle(img, (185, 272), (275, 315), (185, 72, 58), -1)
    cv2.rectangle(img, (635, 258), (765, 312), (215, 212, 200), -1)
    # Person markers
    for px, py in [(182, 145), (248, 156), (532, 138), (720, 435)]:
        cv2.circle(img, (px, py - 10), 7, (230, 195, 165), -1)
        cv2.rectangle(img, (px - 7, py - 2), (px + 7, py + 22), (180, 45, 42), -1)

    cv2.putText(
        img,
        "SIMULATED AERIAL FLOOD DEMO SCENE (CHENNAI)",
        (20, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (247, 246, 242),
        1,
        cv2.LINE_AA,
    )
    return img


def build_disaster_map(
    centre_lat: float,
    centre_lon: float,
    records: list[DetectionRecord],
    priorities: list[ZonePriority],
) -> folium.Map:
    """Create the interactive Folium map with satellite, flood, infrastructure, and detection layers."""
    fmap = folium.Map(
        location=[centre_lat, centre_lon],
        zoom_start=14,
        tiles=None,
        control_scale=True,
    )

    # Base Layer 1: OpenStreetMap (required attribution)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="Street Map (OpenStreetMap)",
        attr="© OpenStreetMap contributors",
        show=True,
    ).add_to(fmap)

    # Base Layer 2: Satellite Imagery
    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/"
            "MapServer/tile/{z}/{y}/{x}"
        ),
        name="Satellite Imagery (Esri World Imagery)",
        attr="Tiles © Esri — Esri, Maxar, Earthstar Geographics; Map data © OpenStreetMap contributors",
        show=False,
    ).add_to(fmap)

    zone_lookup = {z.zone_id: z for z in priorities}

    # Layer 3: Flood Zones (SIMULATED)
    flood_group = folium.FeatureGroup(name="Flood Zones (SIMULATED)", show=True)
    zone_boxes = {
        "Zone-A (SIMULATED)": [
            [centre_lat + 0.015, centre_lon - 0.015],
            [centre_lat + 0.015, centre_lon + 0.015],
            [centre_lat + 0.0036, centre_lon + 0.015],
            [centre_lat + 0.0036, centre_lon - 0.015],
        ],
        "Zone-B (SIMULATED)": [
            [centre_lat + 0.0036, centre_lon - 0.015],
            [centre_lat + 0.0036, centre_lon + 0.015],
            [centre_lat - 0.0066, centre_lon + 0.015],
            [centre_lat - 0.0066, centre_lon - 0.015],
        ],
        "Zone-C (SIMULATED)": [
            [centre_lat - 0.0066, centre_lon - 0.015],
            [centre_lat - 0.0066, centre_lon + 0.015],
            [centre_lat - 0.015, centre_lon + 0.015],
            [centre_lat - 0.015, centre_lon - 0.015],
        ],
    }
    for zone_id, coords in zone_boxes.items():
        zp = zone_lookup.get(zone_id)
        tier = zp.tier if zp else "Medium"
        style = TIER_STYLES.get(tier, TIER_STYLES["Medium"])
        popup_html = (
            f"<b>{html.escape(zp.display_name if zp else zone_id)}</b><br>"
            f"Tier: {style['shape']} <b>{html.escape(tier)}</b> ({zp.score if zp else 0:.1f}/100)<br>"
            f"Heuristic flood index: {zp.factors['flood_severity'] if zp else 0:.2f}<br>"
            "<i>SIMULATED zone boundary &amp; heuristic flood proxy</i>"
        )
        folium.Polygon(
            locations=coords,
            color=style["color"],
            weight=2,
            dash_array="5, 5",
            fill=True,
            fill_color=style["color"],
            fill_opacity=0.14,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{zone_id} — {tier}",
        ).add_to(flood_group)
    flood_group.add_to(fmap)

    # Layer 4: Blocked Roads (SIMULATED)
    roads_group = folium.FeatureGroup(name="Blocked Roads (SIMULATED)", show=True)
    sim_roads = [
        (
            "SIMULATED Blocked Arterial A",
            [[centre_lat + 0.009, centre_lon - 0.012], [centre_lat + 0.006, centre_lon + 0.008]],
        ),
        (
            "SIMULATED Inundated Causeway B",
            [[centre_lat - 0.009, centre_lon - 0.005], [centre_lat - 0.004, centre_lon + 0.011]],
        ),
    ]
    for road_name, pts in sim_roads:
        folium.PolyLine(
            locations=pts,
            color="#B45309",
            weight=5,
            opacity=0.85,
            dash_array="8, 6",
            tooltip=f"{road_name} (SIMULATED)",
            popup=f"<b>{road_name}</b><br>Status: SIMULATED road accessibility proxy.",
        ).add_to(roads_group)
    roads_group.add_to(fmap)

    # Layer 5: Damaged Buildings (SIMULATED)
    bld_group = folium.FeatureGroup(name="Damaged Buildings (SIMULATED)", show=True)
    sim_buildings = [
        ("Structure Proxy #1 (SIMULATED)", centre_lat + 0.010, centre_lon - 0.008),
        ("Structure Proxy #2 (SIMULATED)", centre_lat - 0.002, centre_lon + 0.009),
        ("Structure Proxy #3 (SIMULATED)", centre_lat - 0.010, centre_lon + 0.003),
    ]
    for bname, blat, blon in sim_buildings:
        folium.Marker(
            location=[blat, blon],
            tooltip=bname,
            popup=f"<b>{bname}</b><br><i>Simulated structural exposure proxy (not verified damage).</i>",
            icon=folium.Icon(color="gray", icon="home", prefix="glyphicon"),
        ).add_to(bld_group)
    bld_group.add_to(fmap)

    # Layer 6: Emergency Facilities (SIMULATED)
    fac_group = folium.FeatureGroup(name="Emergency Facilities (SIMULATED)", show=True)
    sim_facilities = [
        ("Relief Camp Alpha (SIMULATED)", centre_lat + 0.007, centre_lon + 0.010),
        ("Primary Triage Clinic (SIMULATED)", centre_lat - 0.005, centre_lon - 0.011),
    ]
    for fname, flat, flon in sim_facilities:
        folium.Marker(
            location=[flat, flon],
            tooltip=fname,
            popup=f"<b>{fname}</b><br><i>Simulated facility reference point.</i>",
            icon=folium.Icon(color="darkgreen", icon="plus-sign", prefix="glyphicon"),
        ).add_to(fac_group)
    fac_group.add_to(fmap)

    # Layer 7: Detection Markers (SIMULATED PLACEMENT)
    det_group = folium.FeatureGroup(name="Detections (SIMULATED PLACEMENT)", show=True)
    for rec in records:
        zp = zone_lookup.get(rec.zone_id)
        tier = zp.tier if zp else "Medium"
        style = TIER_STYLES.get(tier, TIER_STYLES["Medium"])
        popup_html = (
            f"<b>{html.escape(rec.class_name.upper())}</b> "
            f"(conf {rec.confidence:.2f})<br>"
            f"Priority: {style['shape']} <b>{html.escape(tier)}</b><br>"
            f"Zone: {html.escape(rec.zone_id)}<br>"
            f"Model: {html.escape(rec.model_id)}<br>"
            f"Provenance: <b>{html.escape(rec.data_provenance)}</b><br>"
            f"Coords: {rec.lat:.5f}, {rec.lon:.5f}<br>"
            f"<b>SIMULATED PLACEMENT</b> ({html.escape(rec.geolocation_method)}, "
            f"&plusmn;{rec.location_uncertainty_m:.0f} m)"
        )
        folium.Marker(
            location=[rec.lat, rec.lon],
            tooltip=f"{style['shape']} {rec.class_name} ({rec.confidence:.2f}) · {tier}",
            popup=folium.Popup(popup_html, max_width=290),
            icon=folium.Icon(
                color=style["folium_color"],
                icon=style["icon"],
                prefix="glyphicon",
            ),
        ).add_to(det_group)
    det_group.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)

    # Accessible Legend with non-colour cues and OpenStreetMap attribution
    legend_html = """
    <div style="
        position: fixed; bottom: 24px; left: 16px; z-index: 9999;
        background-color: #F7F6F2; color: #1B2622;
        border: 1px solid #3A4F41; border-radius: 6px;
        padding: 10px 12px; font-size: 12px; line-height: 1.45;
        box-shadow: 0 2px 6px rgba(0,0,0,0.18); max-width: 245px;">
      <div style="font-weight:700; margin-bottom:4px; color:#1B4332;">
        GAIAVOX Legend (SIMULATED PLACEMENT)
      </div>
      <div><span style="color:#9B2226; font-weight:700;">&#9650;</span> Critical (80-100)</div>
      <div><span style="color:#B45309; font-weight:700;">&#9670;</span> High (60-79)</div>
      <div><span style="color:#0E7490; font-weight:700;">&#9679;</span> Medium (40-59)</div>
      <div><span style="color:#2D6A4F; font-weight:700;">&#9632;</span> Low (0-39)</div>
      <hr style="margin:6px 0; border-top:1px solid #CBD5E1;">
      <div>&#9645; Dashed box: Flood Zone (SIMULATED)</div>
      <div>&#9476; Amber dash: Blocked Road (SIMULATED)</div>
      <div>+ Green pin: Facility (SIMULATED)</div>
      <div style="margin-top:4px; font-size:11px; color:#334155;">
        &copy; OpenStreetMap contributors
      </div>
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(legend_html))
    return fmap
