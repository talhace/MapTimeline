import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

# ================= PATHS & CONSTANTS =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
TILE_CACHE_DIR = os.path.join(BASE_DIR, "tile_cache")

EOX_TILE_URL = (
    "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/"
    "default/GoogleMapsCompatible/{z}/{y}/{x}.jpg"
)
LABEL_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/"
    "World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
)
OSRM_URL = (
    "https://router.project-osrm.org/route/v1/driving/"
    "{lon1:.6f},{lat1:.6f};{lon2:.6f},{lat2:.6f}?overview=full&geometries=geojson"
)
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
EOX_CREDIT = (
    "Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH "
    "(Copernicus 2024) | Labels: Esri & OpenStreetMap"
)

GAP_THRESHOLD_KM = 4.5

MONTH_ABBR = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
MONTH_COLORS = [
    (0, 229, 255),   # Jan
    (77, 171, 247),  # Feb
    (116, 143, 252), # Mar
    (177, 151, 252), # Apr
    (240, 101, 149), # May
    (255, 107, 107), # Jun
    (255, 146, 43),  # Jul
    (252, 196, 25),  # Aug
    (148, 216, 45),  # Sep
    (81, 207, 102),  # Oct
    (32, 201, 151),  # Nov
    (59, 201, 219),  # Dec
]

# Dynamic vibrant neon stops cycled smoothly along the journey (independent of month!)
NEON_PALETTE = [
    (0, 238, 255),   # Electric Cyan
    (72, 155, 255),  # Neon Sky Blue
    (170, 105, 255), # Electric Violet
    (255, 75, 185),  # Hot Magenta
    (255, 118, 82),  # Neon Coral
    (255, 208, 52),  # Solar Gold
    (72, 245, 165),  # Neon Mint
    (28, 226, 218),  # Aqua Neon
]


def neon_color_at(phase_val):
    """Smoothly interpolate vibrant neon RGB along a continuous phase value."""
    n = len(NEON_PALETTE)
    p = (phase_val % 1.0) * n
    i0 = int(p) % n
    i1 = (i0 + 1) % n
    f = p - int(p)
    c0, c1 = NEON_PALETTE[i0], NEON_PALETTE[i1]
    return (
        int(c0[0] + (c1[0] - c0[0]) * f),
        int(c0[1] + (c1[1] - c0[1]) * f),
        int(c0[2] + (c1[2] - c0[2]) * f),
    )

ROAD_KEYWORDS = ("motorway", "highway", "road", "expressway", "punjab", "pakistan", "(m-2)")
NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"

NON_COMMERCIAL_AIRPORT_WORDS = (
    "air base", "airbase", "air force", "naval", "army", "military", "heliport",
    "helipad", "airstrip", "oilfield", "dam", "flying club", "gliding", "aeroclub",
    "bhagatanwala", "tarbela", "chilas", "gujrat", "qarn alam", "fahud", "marmul",
    "mukhaizna", "rawalakot", "muzaffarabad", "adampur", "pathankot", "jask", "sirri",
    "abu musa", "delma", "masirah", "mussanah", "kohat", "mushaf", "sargodha", "risalpur",
)

# Public scheduled passenger IATA airports (supplement alongside filtered OpenStreetMap data)
COMMERCIAL_AIRPORTS = [
    # South Asia & Central Asia
    (33.560, 72.830, "Islamabad Airport"), (31.521, 74.404, "Lahore Airport"),
    (24.906, 67.161, "Karachi Airport"), (33.994, 71.515, "Peshawar Airport"),
    (32.535, 74.364, "Sialkot Airport"), (30.203, 71.419, "Multan Airport"),
    (30.248, 66.938, "Quetta Airport"), (31.365, 72.995, "Faisalabad Airport"),
    (35.335, 75.536, "Skardu Airport"), (35.919, 74.336, "Gilgit Airport"),
    (35.886, 71.801, "Chitral Airport"), (25.233, 62.329, "Gwadar Airport"),
    (25.982, 63.030, "Turbat Airport"), (27.721, 68.792, "Sukkur Airport"),
    (29.348, 71.718, "Bahawalpur Airport"), (28.567, 70.279, "Rahim Yar Khan Airport"),
    (28.556, 77.100, "Delhi Airport"), (19.089, 72.868, "Mumbai Airport"),
    (13.198, 77.706, "Bengaluru Airport"), (17.231, 78.429, "Hyderabad Airport"),
    (12.990, 80.169, "Chennai Airport"), (22.654, 88.447, "Kolkata Airport"),
    (31.709, 74.797, "Amritsar Airport"), (33.987, 74.774, "Srinagar Airport"),
    (32.689, 74.837, "Jammu Airport"), (34.136, 77.546, "Leh Airport"),
    (34.566, 69.212, "Kabul Airport"), (27.696, 85.359, "Kathmandu Airport"),
    (23.843, 90.398, "Dhaka Airport"), (7.181, 79.884, "Colombo Airport"),
    (41.258, 69.281, "Tashkent Airport"), (43.352, 77.040, "Almaty Airport"),
    (43.061, 74.477, "Bishkek Airport"), (38.543, 68.825, "Dushanbe Airport"),
    (40.467, 50.047, "Baku Airport"), (41.669, 44.955, "Tbilisi Airport"),
    # Middle East & Turkey
    (25.273, 51.608, "Hamad Airport"), (25.253, 55.366, "Dubai Airport"),
    (24.896, 55.161, "Dubai South Airport"), (24.433, 54.651, "Abu Dhabi Airport"),
    (25.329, 55.517, "Sharjah Airport"), (25.613, 55.939, "Ras Al Khaimah Airport"),
    (23.593, 58.284, "Muscat Airport"), (17.039, 54.091, "Salalah Airport"),
    (24.387, 56.624, "Suhar Airport"), (19.502, 57.641, "Duqm Airport"),
    (24.957, 46.699, "Riyadh Airport"), (21.679, 39.156, "Jeddah Airport"),
    (26.471, 49.798, "Dammam Airport"), (24.553, 39.705, "Madinah Airport"),
    (18.240, 42.656, "Abha Airport"), (29.226, 47.969, "Kuwait Airport"),
    (26.271, 50.634, "Bahrain Airport"), (31.723, 35.993, "Amman Airport"),
    (30.122, 31.406, "Cairo Airport"), (27.977, 34.395, "Sharm El Sheikh Airport"),
    (41.275, 28.752, "Istanbul Airport"), (40.898, 29.309, "Sabiha Gokcen Airport"),
    (40.128, 32.995, "Ankara Airport"), (36.899, 30.801, "Antalya Airport"),
    # Europe, East/SE Asia, Americas & Oceania
    (51.470, -0.454, "Heathrow Airport"), (51.153, -0.182, "Gatwick Airport"),
    (53.354, -2.275, "Manchester Airport"), (49.009, 2.548, "Paris CDG Airport"),
    (52.308, 4.764, "Amsterdam Airport"), (50.037, 8.562, "Frankfurt Airport"),
    (48.354, 11.786, "Munich Airport"), (47.465, 8.549, "Zurich Airport"),
    (41.800, 12.239, "Rome Airport"), (45.630, 8.728, "Milan Airport"),
    (40.472, -3.561, "Madrid Airport"), (41.297, 2.078, "Barcelona Airport"),
    (48.110, 16.570, "Vienna Airport"), (37.936, 23.944, "Athens Airport"),
    (1.364, 103.991, "Singapore Airport"), (2.746, 101.710, "Kuala Lumpur Airport"),
    (13.689, 100.750, "Bangkok Airport"), (22.308, 113.918, "Hong Kong Airport"),
    (35.549, 139.780, "Tokyo Haneda Airport"), (35.764, 140.386, "Tokyo Narita Airport"),
    (37.460, 126.441, "Seoul Incheon Airport"), (40.080, 116.585, "Beijing Airport"),
    (31.144, 121.808, "Shanghai Airport"), (40.641, -73.778, "New York JFK Airport"),
    (40.692, -74.169, "Newark Airport"), (38.947, -77.456, "Washington Dulles"),
    (41.974, -87.907, "Chicago O'Hare Airport"), (33.640, -84.427, "Atlanta Airport"),
    (32.899, -97.040, "Dallas Fort Worth"), (33.942, -118.408, "Los Angeles Airport"),
    (37.621, -122.379, "San Francisco Airport"), (43.677, -79.625, "Toronto Airport"),
    (-33.946, 151.177, "Sydney Airport"), (-37.673, 144.843, "Melbourne Airport"),
]


def _is_non_commercial_aerodrome(name, tags=None):
    low = (name or "").lower()
    if any(w in low for w in NON_COMMERCIAL_AIRPORT_WORDS):
        return True
    if tags:
        if tags.get("military") or tags.get("landuse") == "military":
            return True
        atype = str(tags.get("aerodrome:type", "")).lower()
        if any(m in atype for m in ("military", "private", "gliding", "airfield")):
            return True
    return False
# =====================================================


def fmt_eta(seconds):
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m:02d}m {s:02d}s"


def print_progress(current, total, start_time, prefix=""):
    total = max(total, 1)
    frac = min(1.0, current / total)
    bar_len = 28
    filled = int(bar_len * frac)
    bar = "#" * filled + "-" * (bar_len - filled)
    elapsed = max(time.time() - start_time, 0.001)
    eta = (elapsed / frac - elapsed) if frac > 0.01 else 0
    eta_str = fmt_eta(eta) if frac > 0.01 else "calculating..."
    sys.stdout.write(f"\r  {prefix}[{bar}] {frac*100:5.1f}%  ({current}/{total})  ETA: {eta_str}   ")
    sys.stdout.flush()


def parse_time(ts):
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_latlng(val):
    if not val or not isinstance(val, str):
        return None
    s = val.replace("°", "").strip()
    if s.lower().startswith("geo:"):
        s = s[4:].strip()
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def turn_angle_deg(b1, b2):
    diff = abs(b2 - b1) % 360.0
    return min(diff, 360.0 - diff)


def simplify_place_for_ticker(place_str):
    """Keep bottom-middle location concise and focused on main areas so it never wraps or crowds."""
    if not place_str:
        return ""
    s = place_str
    for ch in ("\u200e", "\u200f", "\ufeff", "\u200b", "\u202a", "\u202b", "\u202c"):
        s = s.replace(ch, "")
    s = s.strip()
    # Shorten long airport / compound / administrative names cleanly
    s = s.replace("International Airport", "Airport")
    s = s.replace(" Governorate", "").replace(" Province", "")
    if " / " in s:
        s = s.split(" / ")[0].strip() + ("," + s.split(",", 1)[1] if "," in s else "")
    # If mixed Latin + non-Latin (e.g. "Ash Sharqiyah, ولاية..."), keep the Latin part
    parts = [p.strip() for p in s.split(",") if p.strip()]
    latin_parts = [p for p in parts if any("a" <= ch.lower() <= "z" for ch in p)]
    if latin_parts:
        s = ", ".join(latin_parts[:2])
    if len(s) > 28:
        s = s.split(",")[0].strip()[:28]
    return s


def build_flight_arc(p1, p2):
    """Generate a smooth slightly-curved flight arc between two coordinates."""
    d_km = haversine_km(p1["lat"], p1["lon"], p2["lat"], p2["lon"])
    n_steps = max(24, min(64, int(d_km / 18)))
    lat1, lon1 = p1["lat"], p1["lon"]
    lat2, lon2 = p2["lat"], p2["lon"]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    cos_mid = max(0.25, math.cos(math.radians((lat1 + lat2) * 0.5)))
    dx = dlon * cos_mid
    dy = dlat
    chord = math.hypot(dx, dy)
    if chord < 1e-6:
        return []
    # Perpendicular normal; bias northward/upward so arcs bow gracefully on the map
    nx, ny = -dy / chord, dx / chord
    if ny < 0:
        nx, ny = -nx, -ny
    arc_h = chord * 0.13
    ctrl_lat = (lat1 + lat2) * 0.5 + ny * arc_h
    ctrl_lon = (lon1 + lon2) * 0.5 + (nx * arc_h) / cos_mid

    arc_pts = []
    for k in range(1, n_steps):
        t = k / n_steps
        omt = 1.0 - t
        lat = omt * omt * lat1 + 2.0 * omt * t * ctrl_lat + t * t * lat2
        lon = omt * omt * lon1 + 2.0 * omt * t * ctrl_lon + t * t * lon2
        ts = p1["ts"] + t * (p2["ts"] - p1["ts"])
        dt = datetime.fromtimestamp(ts, tz=p1["dt"].tzinfo)
        arc_pts.append({
            "ts": ts,
            "dt": dt,
            "lat": lat,
            "lon": lon,
            "place": p1.get("place", "") if t < 0.5 else p2.get("place", ""),
            "mode": "flight",
        })
    return arc_pts


def find_json_files():
    files = sorted(glob.glob(os.path.join(BASE_DIR, "*.json")))
    if os.path.isdir(DATA_DIR):
        files.extend(sorted(glob.glob(os.path.join(DATA_DIR, "*.json"))))
    if not files:
        raise FileNotFoundError(f"No .json files found in '{BASE_DIR}' or '{DATA_DIR}'")
    return files


def select_json_files(json_files):
    if len(json_files) == 1:
        print(f"Found 1 JSON file: {os.path.relpath(json_files[0], BASE_DIR)}")
        return json_files, False

    print(f"Found {len(json_files)} JSON files:")
    print("   [0] Merge ALL JSON files into one timeline (Recommended)")
    for i, jf in enumerate(json_files, start=1):
        size_kb = os.path.getsize(jf) / 1024.0
        print(f"   [{i}] {os.path.relpath(jf, BASE_DIR)} ({size_kb:,.1f} KB)")

    while True:
        ch = input(f"   Choose [0-{len(json_files)}] (default 0): ").strip()
        if ch == "" or ch == "0":
            return json_files, True
        if ch.isdigit() and 1 <= int(ch) <= len(json_files):
            return [json_files[int(ch) - 1]], False
        print("   Invalid choice, please try again.")


def load_timeline_points(selected_files):
    print("\n[Step 1/4] Loading timeline JSON...")
    all_pts = []
    flight_windows = []
    year_detected = None

    for path in selected_files:
        print(f"  Reading: {os.path.basename(path)}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "points" in data and isinstance(data["points"], list):
            if data.get("year"):
                year_detected = data["year"]
            for p in data["points"]:
                dt = parse_time(p.get("time"))
                if dt is not None and "lat" in p and "lon" in p:
                    all_pts.append({
                        "ts": dt.timestamp(),
                        "dt": dt,
                        "lat": float(p["lat"]),
                        "lon": float(p["lon"]),
                        "place": str(p.get("place", "")).strip(),
                        "mode": str(p.get("mode", "ground")).strip() or "ground",
                        "is_visit": bool(p.get("is_visit", False)),
                        "dwell_min": float(p.get("dwell_min", 0.0)),
                        **({"auto_plot_override": bool(p["auto_plot_override"])} if "auto_plot_override" in p else {}),
                    })
        if isinstance(data, list) or "semanticSegments" in data:
            segs = data if isinstance(data, list) else data.get("semanticSegments", [])
            tp_times = []
            for seg in segs:
                seg_dt_s = parse_time(seg.get("startTime"))
                for tp in seg.get("timelinePath", []):
                    dt = parse_time(tp.get("time"))
                    if dt is None and seg_dt_s is not None and "durationMinutesOffsetFromStartTime" in tp:
                        try:
                            off_min = float(tp["durationMinutesOffsetFromStartTime"])
                            dt = datetime.fromtimestamp(seg_dt_s.timestamp() + off_min * 60.0, tz=seg_dt_s.tzinfo)
                        except Exception:
                            dt = None
                    if dt is not None:
                        tp_times.append(dt.timestamp())
            tp_times.sort()

            def _has_tp_near(t_s, t_e):
                if not tp_times:
                    return False
                import bisect
                idx0 = bisect.bisect_left(tp_times, t_s - 60.0)
                return idx0 < len(tp_times) and tp_times[idx0] <= (t_e + 60.0)

            for seg in segs:
                if "visit" in seg:
                    cand = seg["visit"].get("topCandidate", {})
                    ploc = cand.get("placeLocation", {})
                    pt = parse_latlng(ploc.get("latLng") if isinstance(ploc, dict) else ploc)
                    dt_s = parse_time(seg.get("startTime"))
                    dt_e = parse_time(seg.get("endTime"))
                    if pt and dt_s:
                        dwell_min = max(0.0, (dt_e.timestamp() - dt_s.timestamp()) / 60.0) if dt_e else 15.0
                        all_pts.append({
                            "ts": dt_s.timestamp(),
                            "dt": dt_s,
                            "lat": pt[0],
                            "lon": pt[1],
                            "place": "",
                            "mode": "ground",
                            "is_visit": True,
                            "dwell_min": dwell_min,
                        })
                if "activity" in seg:
                    act = seg["activity"]
                    act_type = str(act.get("topCandidate", {}).get("type", "")).upper()
                    s_raw = act.get("start", {})
                    e_raw = act.get("end", {})
                    p_start = parse_latlng(s_raw.get("latLng") if isinstance(s_raw, dict) else s_raw)
                    p_end = parse_latlng(e_raw.get("latLng") if isinstance(e_raw, dict) else e_raw)
                    dt_s = parse_time(seg.get("startTime"))
                    dt_e = parse_time(seg.get("endTime"))
                    if act_type == "FLYING":
                        if p_start and p_end and dt_s and dt_e:
                            if haversine_km(p_start[0], p_start[1], p_end[0], p_end[1]) > 60.0:
                                all_pts.append({
                                    "ts": dt_s.timestamp(),
                                    "dt": dt_s,
                                    "lat": p_start[0],
                                    "lon": p_start[1],
                                    "place": "",
                                    "mode": "flight_candidate",
                                    "is_visit": True,
                                    "dwell_min": 30.0,
                                })
                                all_pts.append({
                                    "ts": dt_e.timestamp(),
                                    "dt": dt_e,
                                    "lat": p_end[0],
                                    "lon": p_end[1],
                                    "place": "",
                                    "mode": "flight_candidate",
                                    "is_visit": True,
                                    "dwell_min": 30.0,
                                })
                                flight_windows.append((dt_s.timestamp(), dt_e.timestamp()))
                    elif p_start and p_end and dt_s and dt_e and not _has_tp_near(dt_s.timestamp(), dt_e.timestamp()):
                        all_pts.append({
                            "ts": dt_s.timestamp(),
                            "dt": dt_s,
                            "lat": p_start[0],
                            "lon": p_start[1],
                            "place": "",
                            "mode": "ground",
                            "is_visit": False,
                            "dwell_min": 0.0,
                        })
                        all_pts.append({
                            "ts": dt_e.timestamp(),
                            "dt": dt_e,
                            "lat": p_end[0],
                            "lon": p_end[1],
                            "place": "",
                            "mode": "ground",
                            "is_visit": False,
                            "dwell_min": 0.0,
                        })
                seg_dt_s = parse_time(seg.get("startTime"))
                for tp in seg.get("timelinePath", []):
                    pt = parse_latlng(tp.get("point"))
                    dt = parse_time(tp.get("time"))
                    if dt is None and seg_dt_s is not None and "durationMinutesOffsetFromStartTime" in tp:
                        try:
                            off_min = float(tp["durationMinutesOffsetFromStartTime"])
                            dt = datetime.fromtimestamp(seg_dt_s.timestamp() + off_min * 60.0, tz=seg_dt_s.tzinfo)
                        except Exception:
                            dt = None
                    if pt and dt:
                        all_pts.append({
                            "ts": dt.timestamp(),
                            "dt": dt,
                            "lat": pt[0],
                            "lon": pt[1],
                            "place": "",
                            "mode": "ground",
                            "is_visit": False,
                            "dwell_min": 0.0,
                        })
            if isinstance(data, dict):
                for sig in data.get("rawSignals", []):
                    pos = sig.get("position", {})
                    pt = parse_latlng(pos.get("LatLng") or pos.get("latLng"))
                    dt = parse_time(pos.get("timestamp"))
                    acc = pos.get("accuracyMeters", 0)
                    if pt and dt and acc <= 50:
                        all_pts.append({
                            "ts": dt.timestamp(),
                            "dt": dt,
                            "lat": pt[0],
                            "lon": pt[1],
                            "place": "",
                            "mode": "ground",
                            "is_visit": False,
                            "dwell_min": 0.0,
                        })

    if not all_pts:
        raise ValueError("No valid GPS points found in the selected .json file(s).")

    all_pts.sort(key=lambda x: x["ts"])

    # Drop raw GPS pings & overlapping ground visits inside explicit FLYING windows so arcs stay contiguous
    if flight_windows:
        all_pts = [
            p for p in all_pts
            if p.get("mode") == "flight_candidate" or not any(s - 5.0 <= p["ts"] <= e + 5.0 for s, e in flight_windows)
        ]

    deduped = [all_pts[0]]
    for p in all_pts[1:]:
        prev = deduped[-1]
        if p.get("mode") in ("flight", "flight_candidate") or p.get("is_visit"):
            deduped.append(p)
            continue
        dist = haversine_km(prev["lat"], prev["lon"], p["lat"], p["lon"])
        dt_hr = max((p["ts"] - prev["ts"]) / 3600.0, 1e-4)
        if abs(p["ts"] - prev["ts"]) < 2.0 and dist < 0.05:
            continue
        if dist < 0.03:
            continue
        if dist / dt_hr > 320 and dist < 350:
            continue
        deduped.append(p)

    # Filter out single-point GPS bounce glitches (>35 km in <4 min that bounce right back)
    cleaned = [deduped[0]]
    for idx_d in range(1, len(deduped)):
        p = deduped[idx_d]
        prev = cleaned[-1]
        if idx_d + 1 < len(deduped) and p.get("mode") not in ("flight", "flight_candidate"):
            nxt = deduped[idx_d + 1]
            d_in = haversine_km(prev["lat"], prev["lon"], p["lat"], p["lon"])
            dt_min = max((p["ts"] - prev["ts"]) / 60.0, 0.01)
            d_back = haversine_km(prev["lat"], prev["lon"], nxt["lat"], nxt["lon"])
            if d_in > 35.0 and dt_min < 6.0 and d_back < 10.0:
                continue
        cleaned.append(p)

    if year_detected is None:
        year_detected = cleaned[-1]["dt"].year

    print(f"  Loaded {len(cleaned):,} points ({cleaned[0]['dt'].strftime('%b %d')} - {cleaned[-1]['dt'].strftime('%b %d, %Y')}).")
    return cleaned, year_detected


def build_ground_curve_arc(p1, p2, idx_hint=0):
    """Generate a gentle curved road/ground arc when two cities lack connecting road points or OSRM routing."""
    d_km = haversine_km(p1["lat"], p1["lon"], p2["lat"], p2["lon"])
    n_steps = max(8, min(32, int(math.ceil(d_km / 3.5))))
    lat1, lon1 = p1["lat"], p1["lon"]
    lat2, lon2 = p2["lat"], p2["lon"]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    cos_mid = max(0.25, math.cos(math.radians((lat1 + lat2) * 0.5)))
    dx = dlon * cos_mid
    dy = dlat
    chord = math.hypot(dx, dy)
    if chord < 1e-6:
        return []
    nx, ny = -dy / chord, dx / chord
    sign = 1.0 if (idx_hint % 2 == 0) else -1.0
    arc_h = chord * 0.14 * sign
    ctrl_lat = (lat1 + lat2) * 0.5 + ny * arc_h
    ctrl_lon = (lon1 + lon2) * 0.5 + (nx * arc_h) / cos_mid

    arc_pts = []
    for k in range(1, n_steps):
        t = k / n_steps
        omt = 1.0 - t
        lat = omt * omt * lat1 + 2.0 * omt * t * ctrl_lat + t * t * lat2
        lon = omt * omt * lon1 + 2.0 * omt * t * ctrl_lon + t * t * lon2
        ts = p1["ts"] + t * (p2["ts"] - p1["ts"])
        dt = datetime.fromtimestamp(ts, tz=p1["dt"].tzinfo)
        arc_pts.append({
            "ts": ts,
            "dt": dt,
            "lat": lat,
            "lon": lon,
            "place": p1.get("place", "") if t < 0.45 else p2.get("place", ""),
            "mode": "ground",
            "is_visit": False,
            "dwell_min": 0.0,
        })
    return arc_pts


def verify_and_curve_flights(points, osm_landmarks, curve_unrouted_ground=True):
    """
    Commercial-airport-aware flight verification + smooth ground curves:
    - Merges contiguous >= 195 km/h aerial runs (even across pre-interpolated clean JSON chords).
    - Converts direct city-to-city hops to curved Airplane arcs ONLY when both endpoints have real
      civil/commercial passenger airports (or valid flight_candidate / ultra-long >= 1,100 km hops).
    - Prevents false flights at military airbases / small strips (e.g. Nowshera, Murree, Tarbela, Chilas).
    - Turns any remaining un-snapped straight ground jump (>= 14 km) into a smooth curved ground arc
      so routes never render as harsh ruler-straight lines.
    """
    osm_civil_airports = [
        (lm["lat"], lm["lon"], lm.get("is_commercial", False))
        for lm in (osm_landmarks or [])
        if lm.get("is_airport") and not _is_non_commercial_aerodrome(lm.get("name", ""))
    ]

    def _near_airport(pt, max_km=28.0):
        for alat, alon, _ in COMMERCIAL_AIRPORTS:
            if haversine_km(pt["lat"], pt["lon"], alat, alon) <= max_km:
                return True
        pl = pt.get("place", "").lower()
        if ("airport" in pl or "aerodrome" in pl) and not _is_non_commercial_aerodrome(pl):
            return True
        lim = min(max_km, 24.0)
        for alat, alon, is_comm in osm_civil_airports:
            if is_comm and haversine_km(pt["lat"], pt["lon"], alat, alon) <= lim:
                return True
        return False

    def _is_valid_flight_pair(p_start, p_end, is_cand=False):
        d = haversine_km(p_start["lat"], p_start["lon"], p_end["lat"], p_end["lon"])
        if d < (60.0 if is_cand else 195.0):
            return False
        both_airports = _near_airport(p_start, 28.0 if not is_cand else 32.0) and _near_airport(p_end, 28.0 if not is_cand else 32.0)
        one_airport_long = d >= 550.0 and (_near_airport(p_start, 45.0) or _near_airport(p_end, 45.0))
        if is_cand:
            return both_airports or one_airport_long or d >= 1100.0
        # Un-tagged direct jump between cities: convert to plane if both cities have real civil airports (or >= 1,100 km transcontinental)
        return both_airports or d >= 1100.0

    # Collapse contiguous high-speed >= 195 km/h aerial runs (recovers flights from pre-chopped *_clean.json!)
    raw_pts = [dict(p) for p in points]
    merged_pts = [raw_pts[0]]
    idx = 1
    while idx < len(raw_pts):
        prev = merged_pts[-1]
        cur = raw_pts[idx]
        d_step = haversine_km(prev["lat"], prev["lon"], cur["lat"], cur["lon"])
        dt_hr = max((cur["ts"] - prev["ts"]) / 3600.0, 1e-4)
        spd_kmh = d_step / dt_hr
        if spd_kmh >= 195.0 and d_step >= 0.3 and cur.get("mode") not in ("flight", "flight_candidate"):
            j = idx
            while j + 1 < len(raw_pts) and not raw_pts[j].get("is_visit"):
                nxt = raw_pts[j + 1]
                nd = haversine_km(raw_pts[j]["lat"], raw_pts[j]["lon"], nxt["lat"], nxt["lon"])
                ndt = max((nxt["ts"] - raw_pts[j]["ts"]) / 3600.0, 1e-4)
                if nd / ndt >= 195.0 and nd >= 0.3:
                    j += 1
                else:
                    break
            span_d = haversine_km(prev["lat"], prev["lon"], raw_pts[j]["lat"], raw_pts[j]["lon"])
            if span_d >= 75.0 and _is_valid_flight_pair(prev, raw_pts[j], is_cand=True):
                end_p = dict(raw_pts[j])
                prev["mode"] = "flight_candidate"
                end_p["mode"] = "flight_candidate"
                merged_pts.append(end_p)
                idx = j + 1
                continue
        merged_pts.append(cur)
        idx += 1

    # Validate any pre-existing "flight" blocks cleanly
    i = 0
    while i < len(merged_pts):
        if merged_pts[i].get("mode") == "flight":
            j = i
            while j < len(merged_pts) and merged_pts[j].get("mode") == "flight":
                j += 1
            anchor_a = merged_pts[max(0, i - 1)]
            anchor_b = merged_pts[j - 1]
            if not _is_valid_flight_pair(anchor_a, anchor_b, is_cand=True):
                for k in range(i, j):
                    merged_pts[k]["mode"] = "ground"
            i = j
        else:
            i += 1

    out = [merged_pts[0]]
    for i in range(1, len(merged_pts)):
        prev = out[-1]
        curr = dict(merged_pts[i])
        if curr.get("mode") == "flight":
            out.append(curr)
            continue
        d = haversine_km(prev["lat"], prev["lon"], curr["lat"], curr["lon"])
        is_cand = (curr.get("mode") == "flight_candidate" and prev.get("mode") == "flight_candidate")
        if curr.get("mode") == "flight_candidate":
            curr["mode"] = "ground"

        if _is_valid_flight_pair(prev, curr, is_cand=is_cand):
            prev_copy = dict(prev)
            out[-1] = prev_copy
            out.extend(build_flight_arc(prev_copy, curr))
            curr["mode"] = "flight"
        elif curve_unrouted_ground and d >= 14.0:
            out.extend(build_ground_curve_arc(prev, curr, idx_hint=i))
        out.append(curr)

    return out


def fetch_osrm_road_route(p1, p2, session):
    url = OSRM_URL.format(lat1=p1["lat"], lon1=p1["lon"], lat2=p2["lat"], lon2=p2["lon"])
    try:
        r = session.get(url, timeout=12)
        if r.status_code == 200:
            data = r.json()
            if data.get("routes"):
                coords = data["routes"][0]["geometry"]["coordinates"]
                return [(c[1], c[0]) for c in coords]
    except Exception:
        pass
    return None


def _collapse_collinear_straight_chains(points, min_chain_km=GAP_THRESHOLD_KM):
    """
    Collapse ONLY 100% synthetic linear-interpolated straight-line chains
    (>= 3 consecutive steps with ~0 deg turn angle, uniform step lengths, direct <= 35 km)
    so real long motorway routes (e.g. RWP <-> LHR M-2) are never altered.
    """
    n = len(points)
    if n < 4:
        return points
    out = [points[0]]
    i = 0
    while i < n - 1:
        if points[i].get("mode") in ("flight", "flight_candidate"):
            out.append(points[i + 1])
            i += 1
            continue
        j = i + 1
        b0 = bearing_deg(points[i]["lat"], points[i]["lon"], points[j]["lat"], points[j]["lon"])
        seg0 = haversine_km(points[i]["lat"], points[i]["lon"], points[j]["lat"], points[j]["lon"])
        if seg0 < 0.25 or points[j].get("mode") in ("flight", "flight_candidate"):
            out.append(points[j])
            i = j
            continue
        segs = [seg0]
        sum_d = seg0
        while j + 1 < n:
            if points[j + 1].get("mode") in ("flight", "flight_candidate") or points[j].get("is_visit"):
                break
            seg_k = haversine_km(points[j]["lat"], points[j]["lon"], points[j + 1]["lat"], points[j + 1]["lon"])
            if seg_k < 0.25 or abs(seg_k - seg0) > max(0.12, seg0 * 0.12):
                break
            bk = bearing_deg(points[j]["lat"], points[j]["lon"], points[j + 1]["lat"], points[j + 1]["lon"])
            if turn_angle_deg(b0, bk) > 0.8:
                break
            segs.append(seg_k)
            sum_d += seg_k
            j += 1
        steps = j - i
        direct_d = haversine_km(points[i]["lat"], points[i]["lon"], points[j]["lat"], points[j]["lon"])
        is_hw = any(
            kw in (points[k].get("place", "").lower())
            for k in (i, j)
            for kw in ("motorway", "highway", "expressway", "m-1", "m-2", "m-3", "m-4", "m-5", "gt road")
        )
        if steps >= 4 and not is_hw and min_chain_km <= direct_d <= 12.0 and sum_d > 0 and (direct_d / sum_d) >= 0.9995:
            out.append(points[j])
            i = j
        else:
            out.append(points[i + 1])
            i += 1
    return out


def maybe_interpolate_straight_lines(points, was_merged, year):
    points = _collapse_collinear_straight_chains(points)
    gaps = []
    for i in range(1, len(points)):
        if points[i].get("mode") in ("flight", "flight_candidate") or points[i - 1].get("mode") in ("flight", "flight_candidate"):
            continue
        d = haversine_km(points[i - 1]["lat"], points[i - 1]["lon"], points[i]["lat"], points[i]["lon"])
        if d > GAP_THRESHOLD_KM:
            gaps.append((i, d))

    if not gaps:
        print("\n[Step 2/4] Straight-line check: No long straight-line gaps detected.")
        return points

    max_gap = max(d for _, d in gaps)
    print(f"\n[Step 2/4] Straight-line check: Found {len(gaps)} gap(s) > {GAP_THRESHOLD_KM} km (longest: {max_gap:,.1f} km).")
    ans = input("  Interpolate & snap these gaps along major roads so routes look natural? [Y/n] (default Y): ").strip().lower()
    if ans == "n":
        print("  Skipping road interpolation.")
        return points

    session = requests.Session()
    session.headers.update({"User-Agent": "TimelineRoadRouter/6.0"})
    gap_set = {idx for idx, _ in gaps}
    routed = [points[0]]
    t0 = time.time()
    done = 0
    snapped_count = 0

    for i in range(1, len(points)):
        prev, curr = routed[-1], points[i]
        if i in gap_set:
            done += 1
            print_progress(done, len(gaps), t0, prefix="Snapping roads ")
            straight_d = haversine_km(prev["lat"], prev["lon"], curr["lat"], curr["lon"])
            poly = fetch_osrm_road_route(prev, curr, session) if straight_d < 500.0 else None
            time.sleep(0.25)
            if poly and len(poly) > 2:
                snapped_count += 1
                sampled = [poly[0]]
                for lat, lon in poly[1:-1]:
                    if haversine_km(sampled[-1][0], sampled[-1][1], lat, lon) >= 0.8:
                        sampled.append((lat, lon))
                n = len(sampled)
                for k, (lat, lon) in enumerate(sampled[1:], start=1):
                    frac = k / (n + 1)
                    ts = prev["ts"] + frac * (curr["ts"] - prev["ts"])
                    dt = datetime.fromtimestamp(ts, tz=prev["dt"].tzinfo)
                    routed.append({
                        "ts": ts,
                        "dt": dt,
                        "lat": lat,
                        "lon": lon,
                        "place": prev["place"] if frac < 0.5 else curr["place"],
                        "mode": "ground",
                        "is_visit": False,
                        "dwell_min": 0.0,
                    })
        routed.append(curr)

    print(f"\n  Snapped {snapped_count}/{len(gaps)} gaps to real roads -> {len(routed):,} total points.")

    if was_merged or snapped_count > 0:
        save_ans = input("  Save this cleaned/road-snapped timeline as 'merged_timeline_clean.json'? [Y/n] (default Y): ").strip().lower()
        if save_ans != "n":
            save_dir = DATA_DIR if os.path.isdir(DATA_DIR) else BASE_DIR
            out_json = os.path.join(save_dir, "merged_timeline_clean.json")
            total_km = sum(
                haversine_km(routed[i - 1]["lat"], routed[i - 1]["lon"], routed[i]["lat"], routed[i]["lon"])
                for i in range(1, len(routed))
            )
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump({
                    "year": year,
                    "total_km": round(total_km, 2),
                    "point_count": len(routed),
                    "points": [
                        {
                            "time": p["dt"].isoformat(),
                            "lat": round(p["lat"], 6),
                            "lon": round(p["lon"], 6),
                            "place": p["place"],
                            **({"mode": p["mode"]} if p.get("mode") == "flight" else {}),
                            **({"is_visit": True, "dwell_min": round(p.get("dwell_min", 0.0), 1)} if p.get("is_visit") else {}),
                        }
                        for p in routed
                    ],
                }, f, indent=2)
            print(f"  Saved: {os.path.basename(out_json)}")

    return routed


def fetch_osm_map_landmarks(points, session):
    """
    Fetch real cities, towns, major suburbs, and airports inside the route bounding box
    from OpenStreetMap (Overpass API) and cache locally so important places show on the map
    even if not visited.
    """
    os.makedirs(TILE_CACHE_DIR, exist_ok=True)
    lats = [p["lat"] for p in points]
    lons = [p["lon"] for p in points]
    s_lat = round(min(lats) - 0.18, 2)
    n_lat = round(max(lats) + 0.18, 2)
    w_lon = round(min(lons) - 0.18, 2)
    e_lon = round(max(lons) + 0.18, 2)

    key = hashlib.md5(f"v4_{s_lat}_{w_lon}_{n_lat}_{e_lon}".encode()).hexdigest()[:10]
    cache_path = os.path.join(TILE_CACHE_DIR, f"osm_places_{key}.json")

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    print("  Fetching nearby cities & major landmarks from OpenStreetMap (cached once)...")
    span_deg = max(n_lat - s_lat, e_lon - w_lon)
    place_regex = "^(city|town)$" if span_deg > 5.0 else "^(city|town|suburb)$"
    query = f"""
    [out:json][timeout:30];
    (
      node["place"~"{place_regex}"]["name"]({s_lat},{w_lon},{n_lat},{e_lon});
      nwr["aeroway"="aerodrome"]["iata"]["name"]({s_lat},{w_lon},{n_lat},{e_lon});
    );
    out tags center;
    """
    landmarks = []
    try:
        r = session.post(OVERPASS_URL, data={"data": query}, timeout=32)
        if r.status_code == 200:
            els = r.json().get("elements", [])
            seen_names = set()
            for el in els:
                tags = el.get("tags", {})
                orig_name = (tags.get("name:en") or tags.get("name") or "").strip()
                if not orig_name:
                    continue
                is_airport = bool(tags.get("aeroway") == "aerodrome")
                if not is_airport and len(orig_name) > 28:
                    continue
                if is_airport and _is_non_commercial_aerodrome(orig_name, tags):
                    continue
                name = orig_name.replace("International Airport", "Airport").replace("Domestic Airport", "Airport")
                if len(name) > 28:
                    name = name[:28].strip()
                low = name.lower()
                if low in seen_names:
                    continue
                lat_v = el.get("lat") or (el.get("center") or {}).get("lat")
                lon_v = el.get("lon") or (el.get("center") or {}).get("lon")
                if lat_v is None or lon_v is None:
                    continue
                seen_names.add(low)
                is_commercial = is_airport and (
                    "international" in orig_name.lower()
                    or "intl" in orig_name.lower()
                    or any(w in str(tags.get("aerodrome:type", "")).lower() for w in ("international", "public", "regional", "commercial"))
                )
                ptype = "airport" if is_airport else tags.get("place", "suburb")
                # Tier: 1=city (always visible), 2=airport/town (visible z>=8.0), 3=suburb (visible z>=11.2)
                tier = 1 if ptype == "city" else (2 if ptype in ("town", "airport") else 3)
                try:
                    pop = int(str(tags.get("population", "0")).replace(",", "").split(";")[0])
                except Exception:
                    pop = 0
                if is_airport:
                    pop = max(pop, 250000)
                landmarks.append({
                    "name": name,
                    "lat": float(lat_v),
                    "lon": float(lon_v),
                    "tier": tier,
                    "pop": pop,
                    "is_airport": is_airport,
                    "is_commercial": is_commercial,
                })
            # Sort by tier then population descending so major cities win label space
            landmarks.sort(key=lambda x: (x["tier"], -x["pop"], x["name"]))
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(landmarks, f)
            print(f"  Cached {len(landmarks)} map cities & landmarks.")
    except Exception:
        # Graceful offline fallback to legacy v3 cache if present
        v3_key = hashlib.md5(f"v3_{s_lat}_{w_lon}_{n_lat}_{e_lon}".encode()).hexdigest()[:10]
        v3_path = os.path.join(TILE_CACHE_DIR, f"osm_places_{v3_key}.json")
        if os.path.exists(v3_path):
            try:
                with open(v3_path, "r", encoding="utf-8") as f:
                    landmarks = json.load(f)
            except Exception:
                pass
        if not landmarks:
            print("  (Skipped OSM landmark fetch - using Esri map labels only.)")

    return landmarks


def _extract_short_nominatim_place(addr):
    if not addr or not isinstance(addr, dict):
        return ""
    airport = addr.get("aeroway")
    sub = addr.get("suburb") or addr.get("neighbourhood") or addr.get("quarter") or addr.get("town") or addr.get("village")
    city = addr.get("city") or addr.get("state_district") or addr.get("county") or addr.get("state")
    if airport:
        return f"{airport}, {city}" if city else airport
    if sub and city and sub.lower() != city.lower():
        return f"{sub}, {city}"
    return city or sub or addr.get("country", "")


def _find_turnaround_indices(points):
    """Detect macro >=115 deg turnaround apex indices on trips with >=10 km reach (handles stationary stops via >=1.2 km arm walk)."""
    turn_idxs = set()
    n = len(points)
    if n < 5:
        return turn_idxs
    last_anchor = 0
    for i in range(1, n - 1):
        if points[i].get("mode") == "flight":
            last_anchor = i
            continue
        p_curr = points[i]
        # Walk backward/forward to >= 1.2 km along road so parked GPS clusters never hide 180-deg turnarounds
        k_prev = i - 1
        while k_prev > 0 and points[k_prev].get("mode") != "flight" and haversine_km(points[k_prev]["lat"], points[k_prev]["lon"], p_curr["lat"], p_curr["lon"]) < 1.2:
            k_prev -= 1
        k_next = i + 1
        while k_next < n - 1 and points[k_next].get("mode") != "flight" and haversine_km(p_curr["lat"], p_curr["lon"], points[k_next]["lat"], points[k_next]["lon"]) < 1.2:
            k_next += 1
        p_prev = points[k_prev]
        p_next = points[k_next]
        if p_prev.get("mode") == "flight" or p_next.get("mode") == "flight":
            continue
        d_in = haversine_km(p_prev["lat"], p_prev["lon"], p_curr["lat"], p_curr["lon"])
        d_out = haversine_km(p_curr["lat"], p_curr["lon"], p_next["lat"], p_next["lon"])
        if d_in < 1.0 or d_out < 1.0:
            continue
        ang = turn_angle_deg(
            bearing_deg(p_prev["lat"], p_prev["lon"], p_curr["lat"], p_curr["lon"]),
            bearing_deg(p_curr["lat"], p_curr["lon"], p_next["lat"], p_next["lon"]),
        )
        reach_km = haversine_km(points[last_anchor]["lat"], points[last_anchor]["lon"], p_curr["lat"], p_curr["lon"])
        if ang >= 115.0 and reach_km >= 10.0:
            turn_idxs.add(i)
            last_anchor = i
    return turn_idxs


def enrich_places_if_missing(points, osm_landmarks, session):
    """
    Fill missing place names (especially sparse Android exports, midpoint subdivisions, and 180-deg turnarounds):
    - Uses Nominatim reverse-geocode (cached) for major unnamed stops & macro turnaround apexes.
    - Uses OSM cities/towns/suburbs + nearest named timeline points to eliminate blank '' labels.
    """
    os.makedirs(TILE_CACHE_DIR, exist_ok=True)
    geo_cache_path = os.path.join(TILE_CACHE_DIR, "geocode_cache.json")
    geo_cache = {}
    if os.path.exists(geo_cache_path):
        try:
            with open(geo_cache_path, "r", encoding="utf-8") as f:
                geo_cache = json.load(f)
        except Exception:
            geo_cache = {}

    named_count = sum(1 for p in points if p.get("place"))
    turn_idxs = _find_turnaround_indices(points)
    for ti in turn_idxs:
        points[ti]["_turn_apex"] = True

    clusters = []
    if named_count < max(10, int(len(points) * 0.05)):
        for i, p in enumerate(points):
            is_important = p.get("is_visit") or p.get("mode") == "flight" or (i in turn_idxs)
            dwell = p.get("dwell_min", 0.0)
            if not is_important and i > 0:
                dt_min = max(0.0, (p["ts"] - points[i - 1]["ts"]) / 60.0)
                if dt_min >= 12.0 and haversine_km(p["lat"], p["lon"], points[i - 1]["lat"], points[i - 1]["lon"]) < 1.0:
                    dwell = min(dt_min, 180.0)
                    is_important = True
            if not is_important:
                continue
            matched = False
            for c in clusters:
                if haversine_km(p["lat"], p["lon"], c["lat"], c["lon"]) < 2.5:
                    c["dwell"] += max(dwell, 5.0)
                    c["hits"] += 1
                    matched = True
                    break
            if not matched:
                clusters.append({"lat": p["lat"], "lon": p["lon"], "dwell": max(dwell, 10.0), "hits": 1, "name": ""})
        clusters.sort(key=lambda c: c["dwell"] + c["hits"] * 12.0, reverse=True)
    else:
        for ti in turn_idxs:
            if not points[ti].get("place"):
                clusters.append({"lat": points[ti]["lat"], "lon": points[ti]["lon"], "dwell": 60.0, "hits": 2, "name": ""})

    top_clusters = clusters[:28]
    uncached = 0
    for c in top_clusters:
        ckey = f"{round(c['lat'], 3)}_{round(c['lon'], 3)}"
        if ckey in geo_cache:
            c["name"] = geo_cache[ckey]
            continue
        if uncached >= 24:
            continue
        try:
            r = session.get(
                NOMINATIM_URL,
                params={"format": "jsonv2", "lat": f"{c['lat']:.5f}", "lon": f"{c['lon']:.5f}", "zoom": 14, "accept-language": "en"},
                timeout=8,
            )
            uncached += 1
            if r.status_code == 200:
                data = r.json()
                name = _extract_short_nominatim_place(data.get("address", {}))
                if not name:
                    name = (data.get("name") or "").strip()
                c["name"] = name
                geo_cache[ckey] = name
            time.sleep(1.05)
        except Exception:
            pass

    if uncached > 0:
        try:
            with open(geo_cache_path, "w", encoding="utf-8") as f:
                json.dump(geo_cache, f, indent=2)
        except Exception:
            pass

    named_clusters = [c for c in top_clusters if c.get("name")]
    all_osm = osm_landmarks or []
    named_pts = [(p["lat"], p["lon"], p["place"]) for p in points if p.get("place") and not any(rw in p["place"].lower() for rw in ROAD_KEYWORDS)]

    for p in points:
        if p.get("place"):
            continue
        best_name = ""
        best_d = 3.5
        for c in named_clusters:
            d = haversine_km(p["lat"], p["lon"], c["lat"], c["lon"])
            if d < best_d:
                best_d = d
                best_name = c["name"]
        if not best_name and all_osm and p.get("mode") != "flight":
            best_d = 16.0
            for lm in all_osm:
                lim = 4.0 if lm.get("tier", 3) >= 3 else 16.0
                d = haversine_km(p["lat"], p["lon"], lm["lat"], lm["lon"])
                if d <= lim and d < best_d:
                    best_d = d
                    best_name = lm["name"]
        if not best_name and named_pts and p.get("mode") != "flight":
            best_d = 8.0
            for nlat, nlon, npl in named_pts:
                d = haversine_km(p["lat"], p["lon"], nlat, nlon)
                if d < best_d:
                    best_d = d
                    best_name = npl
        # Regional corridor fallback (mountain passes / highway stretches between towns) so ticker never goes blank
        if not best_name and p.get("mode") != "flight":
            best_d = 85.0
            for lm in all_osm:
                if lm.get("tier", 3) <= 2:
                    d = haversine_km(p["lat"], p["lon"], lm["lat"], lm["lon"])
                    if d < best_d:
                        best_d = d
                        best_name = lm["name"]
            if not best_name and named_pts:
                best_d = 75.0
                for nlat, nlon, npl in named_pts:
                    d = haversine_km(p["lat"], p["lon"], nlat, nlon)
                    if d < best_d:
                        best_d = d
                        best_name = npl
        if best_name:
            p["place"] = best_name

    return points


def auto_detect_pins(points, osm_landmarks=None, max_pins=34):
    """
    Balanced destination detector:
    - Combines visited stays, airports, AND 180-deg excursion turnaround apexes so return trips
      clearly show the turnaround place name instead of looking like mid-road U-turns.
    - Enforces regional spread (<= 3 pins per 14 km cluster) and no duplicate labels within 25 km.
    """
    place_coords = defaultdict(list)
    place_dwell_min = defaultdict(float)
    place_has_visit = defaultdict(bool)
    place_turn_bonus = defaultdict(float)
    first_seen = {}

    suffix_cities = set()
    for p in points:
        pl = p.get("place", "").strip()
        if "," in pl:
            suffix_cities.add(pl.split(",")[-1].strip().lower())

    turn_idxs = _find_turnaround_indices(points)
    all_osm = osm_landmarks or []
    turn_reach_bonus = {}
    last_anc = 0
    for ti in sorted(turn_idxs):
        rk = haversine_km(points[last_anc]["lat"], points[last_anc]["lon"], points[ti]["lat"], points[ti]["lon"])
        turn_reach_bonus[ti] = 260.0 if rk >= 18.0 else 150.0
        last_anc = ti

    for i, p in enumerate(points):
        pl = p.get("place", "").strip()
        is_turn = (i in turn_idxs) or bool(p.get("_turn_apex"))
        if is_turn and not pl and all_osm:
            best_lm = min(all_osm, key=lambda lm: haversine_km(p["lat"], p["lon"], lm["lat"], lm["lon"]))
            if haversine_km(p["lat"], p["lon"], best_lm["lat"], best_lm["lon"]) <= 22.0:
                pl = best_lm["name"]
                p["place"] = pl
        if not pl:
            continue
        low = pl.lower()
        if any(k in low for k in ROAD_KEYWORDS) and not is_turn:
            continue
        if "," not in pl and low in suffix_cities and not is_turn:
            continue
        place_coords[pl].append((p["lat"], p["lon"]))
        if p.get("is_visit") or p.get("mode") == "flight":
            place_has_visit[pl] = True
            place_dwell_min[pl] += max(p.get("dwell_min", 0.0), 15.0)
        if is_turn:
            place_turn_bonus[pl] = max(place_turn_bonus[pl], turn_reach_bonus.get(i, 150.0))
        if pl not in first_seen:
            first_seen[pl] = i
        if i > 0 and points[i - 1].get("place", "").strip() == pl:
            dt_min = max(0.0, (p["ts"] - points[i - 1]["ts"]) / 60.0)
            place_dwell_min[pl] += min(dt_min, 180.0)

    if not place_coords:
        return {}

    origin_lat, origin_lon = points[0]["lat"], points[0]["lon"]
    scored = []
    for pl, coords in place_coords.items():
        if len(coords) < 2 and not place_has_visit[pl] and place_turn_bonus[pl] <= 0.0:
            continue
        avg_lat = float(np.mean([c[0] for c in coords]))
        avg_lon = float(np.mean([c[1] for c in coords]))
        dist_from_origin = haversine_km(origin_lat, origin_lon, avg_lat, avg_lon)
        is_airport = "airport" in pl.lower()
        if dist_from_origin < 1.0 and not is_airport:
            continue
        dwell_score = min(place_dwell_min[pl], 360.0) * 0.85
        dist_score = min(dist_from_origin, 420.0) * 0.50
        freq_score = min(len(coords), 35) * 1.8
        visit_bonus = 40.0 if place_has_visit[pl] else 0.0
        score = dwell_score + dist_score + freq_score + visit_bonus + place_turn_bonus[pl]
        scored.append((score, pl, avg_lat, avg_lon, first_seen[pl], place_turn_bonus[pl] > 0.0))

    scored.sort(reverse=True)
    pins = {}
    selected_coords = []
    label_locs = defaultdict(list)
    for _, pl, lat, lon, hit_idx, is_turn in scored:
        sep_km = 5.5 if not is_turn else 3.5
        if any(haversine_km(lat, lon, clat, clon) < sep_km for clat, clon in selected_coords):
            continue
        # Regional cluster cap: prevent one valley/city from taking all 34 pin slots
        nearby_cnt = sum(1 for clat, clon in selected_coords if haversine_km(lat, lon, clat, clon) <= 16.0)
        if nearby_cnt >= (4 if is_turn else 3):
            continue
        short_label = simplify_place_for_ticker(pl).split(",")[0].strip()
        if short_label and short_label.islower():
            short_label = short_label.title()
        if not short_label:
            continue
        low_lbl = short_label.lower()
        if any(haversine_km(lat, lon, llat, llon) < 25.0 for llat, llon in label_locs[low_lbl]):
            continue
        pins[pl] = {"label": short_label, "lat": lat, "lon": lon, "hit_idx": hit_idx}
        selected_coords.append((lat, lon))
        label_locs[low_lbl].append((lat, lon))
        if len(pins) >= max_pins:
            break
    return pins


BASE_POINTER_RATE = 1.0  # Weights represent true seconds at calibrated screen-space speed


def _smooth_bool_runs(flags, min_run=10):
    """Absorb tiny < min_run flicker islands into surrounding segments."""
    n = len(flags)
    if n <= min_run:
        return list(flags)
    out = list(flags)
    i = 0
    while i < n:
        j = i
        while j < n and out[j] == out[i]:
            j += 1
        if (j - i) < min_run and i > 0:
            for k in range(i, j):
                out[k] = out[i - 1]
        i = j
    return out


def subdivide_long_ground_segments(points, max_step_km=4.0):
    """Add intermediate checkpoints along sparse >4 km ground segments so zoom, camera, and place track smoothly en route."""
    if len(points) < 2:
        return points
    out = [points[0]]
    for i in range(1, len(points)):
        prev = out[-1]
        curr = points[i]
        if curr.get("mode") != "flight" and prev.get("mode") != "flight":
            d = haversine_km(prev["lat"], prev["lon"], curr["lat"], curr["lon"])
            if d > max_step_km:
                n_sub = min(40, int(math.ceil(d / max_step_km)))
                for k in range(1, n_sub):
                    frac = k / n_sub
                    ts = prev["ts"] + frac * (curr["ts"] - prev["ts"])
                    dt = datetime.fromtimestamp(ts, tz=prev["dt"].tzinfo)
                    out.append({
                        "ts": ts,
                        "dt": dt,
                        "lat": prev["lat"] + frac * (curr["lat"] - prev["lat"]),
                        "lon": prev["lon"] + frac * (curr["lon"] - prev["lon"]),
                        "place": prev["place"] if frac < 0.5 else (curr["place"] or prev["place"]),
                        "mode": "ground",
                        "is_visit": False,
                        "dwell_min": 0.0,
                    })
        out.append(curr)
    return out


def detect_hubs(points, radius_km=8.5, min_pts=6):
    """
    Detect major & smaller city Hubs (central point + zoomed-in city framing matching initial zoom).
    Inside a hub (<= 8.5 km from center), the camera stays steadily locked and zoomed in.
    """
    n = len(points)
    if n == 0:
        return [], [-1] * n, [999.0] * n

    cells = defaultdict(list)
    for i, p in enumerate(points):
        c = (round(p["lat"] / 0.10), round(p["lon"] / 0.10))
        cells[c].append(i)

    ranked_cells = sorted(
        cells.items(),
        key=lambda kv: len(kv[1]) + sum(8 for idx in kv[1] if points[idx].get("is_visit")),
        reverse=True,
    )
    hubs = []
    for _, idxs in ranked_cells:
        has_visit = any(points[idx].get("is_visit") or points[idx].get("dwell_min", 0.0) >= 15.0 for idx in idxs)
        if len(idxs) < max(4, min_pts // 2) and not has_visit:
            break
        clat = float(np.mean([points[i]["lat"] for i in idxs]))
        clon = float(np.mean([points[i]["lon"] for i in idxs]))
        if any(haversine_km(clat, clon, h["lat"], h["lon"]) < radius_km * 2.1 for h in hubs):
            continue
        members = [i for i, p in enumerate(points) if haversine_km(p["lat"], p["lon"], clat, clon) <= radius_km]
        m_visit = any(points[i].get("is_visit") or points[i].get("dwell_min", 0.0) >= 20.0 for i in members)
        if len(members) < min_pts and not (m_visit and len(members) >= 3):
            continue
        hlat = float(np.mean([points[i]["lat"] for i in members]))
        hlon = float(np.mean([points[i]["lon"] for i in members]))
        lats_m = [points[i]["lat"] for i in members]
        lons_m = [points[i]["lon"] for i in members]
        sp_lat = max(max(lats_m) - min(lats_m), 0.04)
        sp_lon = max(max(lons_m) - min(lons_m), 0.04)
        # Zoomed IN crisply inside cities & small towns (12.9 - 13.6) matching opening zoom!
        hub_z = min(13.6, max(12.9, math.log2(360.0 / (sp_lon * 1.65)), math.log2(180.0 / (sp_lat * 1.65))))
        hubs.append({"id": len(hubs), "lat": hlat, "lon": hlon, "zoom": hub_z, "count": len(members)})
        if len(hubs) >= 24:
            break

    hub_ids = [-1] * n
    hub_dists = [999.0] * n
    for i, p in enumerate(points):
        best_d = 999.0
        best_h = -1
        for h in hubs:
            d = haversine_km(p["lat"], p["lon"], h["lat"], h["lon"])
            if d < best_d:
                best_d = d
                best_h = h["id"]
        hub_dists[i] = best_d
        if best_d <= radius_km:
            hub_ids[i] = best_h

    i = 0
    while i < n:
        j = i
        while j < n and hub_ids[j] == hub_ids[i]:
            j += 1
        if hub_ids[i] == -1 and (j - i) < 6 and i > 0 and j < n and hub_ids[i - 1] == hub_ids[j] and hub_ids[i - 1] >= 0:
            for k in range(i, j):
                hub_ids[k] = hub_ids[i - 1]
        i = j

    return hubs, hub_ids, hub_dists


def _gaussian_smooth_1d(vals, sigma_samples):
    """Zero-phase Gaussian low-pass filter using edge-clamped reflection padding."""
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < 3 or sigma_samples <= 0.35:
        return arr.copy()
    rad = max(1, int(math.ceil(3.0 * sigma_samples)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (x / sigma_samples) ** 2)
    ker /= ker.sum()
    left = np.full(rad, arr[0], dtype=np.float64)
    right = np.full(rad, arr[-1], dtype=np.float64)
    padded = np.concatenate((left, arr, right))
    return np.convolve(padded, ker, mode="valid")


def compute_regime_zooms(points, hubs, hub_ids, z_off=0.0):
    """
    Macro chapter zoom levels used both for visual arc-length speed calibration and camera framing.
    """
    n = len(points)
    if n == 0:
        return []
    reg_z = [11.6] * n
    i = 0
    while i < n:
        is_fly = points[i].get("mode") == "flight"
        hid = hub_ids[i] if i < len(hub_ids) else -1
        j = i
        while j < n and (points[j].get("mode") == "flight") == is_fly and (is_fly or (hub_ids[j] if j < len(hub_ids) else -1) == hid):
            j += 1
        if is_fly:
            lats = [points[k]["lat"] for k in range(max(0, i - 1), min(n, j + 1))]
            lons = [points[k]["lon"] for k in range(max(0, i - 1), min(n, j + 1))]
            sp_lat = max(max(lats) - min(lats), 0.8)
            sp_lon = max(max(lons) - min(lons), 0.8)
            fit_fz = min(7.8, max(5.6, math.log2((1080.0 / 256.0) * 360.0 / (sp_lon * 2.2)), math.log2((1920.0 / 256.0) * 180.0 / (sp_lat * 2.4))))
            z = fit_fz + min(0.25, z_off * 0.20)
        elif hid >= 0 and hid < len(hubs):
            z = min(13.6, hubs[hid]["zoom"] + z_off * 0.45)
        else:
            i0 = max(0, i - 1)
            j0 = min(n - 1, j)
            lats = [points[k]["lat"] for k in range(i0, j0 + 1)]
            lons = [points[k]["lon"] for k in range(i0, j0 + 1)]
            sp_lat = max(max(lats) - min(lats), 0.20)
            sp_lon = max(max(lons) - min(lons), 0.20)
            fit_z = min(
                10.2,
                max(
                    8.4,
                    math.log2((1080.0 / 256.0) * 360.0 / (sp_lon * 2.4)),
                    math.log2((1920.0 / 256.0) * 180.0 / (sp_lat * 2.6)),
                ),
            )
            z = fit_z + z_off * 0.28
        z = max(5.2, min(13.6, z))
        for k in range(i, j):
            reg_z[k] = z
        i = j
    return _gaussian_smooth_1d(reg_z, 3.0).tolist()


def _select_auto_plot_loops(points, seg_dists, cum_km, pin_hit_indices, hubs, hub_ids, hub_dists, montage_strength=1.0):
    """
    Partition a timeline into:
      - FOLLOW (Hero Track segments where the car/airplane moves smoothly)
      - AUTO-PLOT (closed return loops B -> ... -> B with gap <= 8.5 km that bloom gently in the background)
    Guarantees active-month preservation and zero city-to-city pointer teleports.
    """
    n = len(points)
    regime_z = compute_regime_zooms(points, hubs, hub_ids, z_off=0.90)
    follow_sec = [0.0] * n
    for i in range(1, n):
        z = regime_z[i]
        wx1, wy1 = latlon_to_world(points[i - 1]["lat"], points[i - 1]["lon"], z)
        wx2, wy2 = latlon_to_world(points[i]["lat"], points[i]["lon"], z)
        px_d = math.hypot(wx2 - wx1, wy2 - wy1)
        if points[i].get("mode") == "flight" or points[i - 1].get("mode") == "flight":
            spd_px = 265.0
        else:
            dh = hub_dists[i]
            if dh <= 9.5:
                spd_px = 86.0
            elif dh <= 28.0:
                ramp = (dh - 9.5) / 18.5
                ramp = ramp * ramp * (3.0 - 2.0 * ramp)
                spd_px = 86.0 + 89.0 * ramp
            else:
                ramp2 = min(1.0, (dh - 28.0) / 65.0)
                ramp2 = ramp2 * ramp2 * (3.0 - 2.0 * ramp2)
                spd_px = 175.0 + 110.0 * ramp2
        dt_s = px_d / spd_px
        if px_d > 0.25:
            dt_s = max(0.004, dt_s)
        follow_sec[i] = dt_s

    total_scenic_s = sum(follow_sec)
    total_km_all = cum_km[-1] if cum_km else 0.0
    if montage_strength <= 0.0 or total_scenic_s <= 110.0 or total_km_all <= 2200.0:
        auto_plot = [bool(points[i].get("auto_plot_override") is True) for i in range(n)]
        auto_plot[0] = False
        return auto_plot, follow_sec

    is_reel = montage_strength >= 0.9
    target_hero_s = 68.0 if is_reel else 108.0
    # Aim to keep ~1,250-1,850 km FOLLOW on Smart Reel (if available) so 1-2m videos don't skip too aggressively on medium timelines
    min_target_follow_km = 1250.0 if is_reel else 2100.0
    cur_follow_km = cum_km[-1]

    month_keys = [(p["dt"].year, p["dt"].month) for p in points]
    month_orig_s = defaultdict(float)
    for i in range(1, n):
        month_orig_s[month_keys[i]] += follow_sec[i]
    month_rem_s = dict(month_orig_s)
    min_month_keep = {
        m: min(s * 0.18, 0.65 if is_reel else 1.4)
        for m, s in month_orig_s.items()
        if s >= 1.5
    }

    near_pin = set()
    for pi in pin_hit_indices:
        for off in range(-4, 5):
            if 0 <= pi + off < n:
                near_pin.add(pi + off)

    seen_012 = {}
    is_new_area = [False] * n
    for i, p in enumerate(points):
        c = (round(p["lat"] / 0.12), round(p["lon"] / 0.12))
        if c not in seen_012:
            seen_012[c] = i
            is_new_area[i] = True

    loop_specs = (
        [(0.035, 365.0, 180.0), (0.065, 30.0, 440.0), (0.10, 21.0, 820.0)]
        if is_reel else
        [(0.035, 180.0, 150.0), (0.065, 15.0, 340.0), (0.10, 15.0, 680.0)]
    )
    cands = []
    seen_pair = set()
    for node_deg, max_days, max_km in loop_specs:
        nodes = [(round(p["lat"] / node_deg), round(p["lon"] / node_deg)) for p in points]
        recent_visits = defaultdict(list)
        max_gap = 10.5 if (is_reel and max_km <= 450.0) else 8.5
        keep_hist = 28 if node_deg <= 0.04 else 12
        for i in range(1, n):
            if points[i].get("mode") == "flight":
                recent_visits.clear()
                continue
            nd = nodes[i]
            for prev_i in recent_visits[nd][-keep_hist:]:
                gap_km = haversine_km(points[prev_i]["lat"], points[prev_i]["lon"], points[i]["lat"], points[i]["lon"])
                days = (points[i]["ts"] - points[prev_i]["ts"]) / 86400.0
                km = cum_km[i] - cum_km[prev_i]
                same_metro = (hub_dists[prev_i] <= 15.0 and hub_dists[i] <= 15.0)
                if not same_metro and days > (30.0 if is_reel else 15.0):
                    continue
                if (i - prev_i) >= 4 and gap_km <= max_gap and days <= max_days and 2.5 <= km <= max_km:
                    pair = (prev_i + 1, i)
                    if pair not in seen_pair and not any(points[k].get("mode") == "flight" for k in range(prev_i + 1, i + 1)):
                        seen_pair.add(pair)
                        save_s = sum(follow_sec[k] for k in range(prev_i + 1, i + 1))
                        if save_s >= 0.12:
                            new_cells = sum(1 for k in range(prev_i + 1, i + 1) if is_new_area[k] and hub_dists[k] > 22.0)
                            # Keep major multi-region first-time expeditions on Hero; allow unique short/medium side-loops & repeat city loops to auto-plot!
                            hit_pins = {pi for pi in range(prev_i + 1, i + 1) if pi in pin_hit_indices}
                            if new_cells >= 7 or len(hit_pins) >= 4:
                                continue
                            pin_cnt = sum(1 for k in range(prev_i + 1, i + 1) if k in near_pin)
                            hub_frac = sum(1 for k in range(prev_i + 1, i + 1) if hub_dists[k] <= 12.0) / max(1, i - prev_i)
                            # Prefer cutting heavy same-city/same-area wandering first, saving distinct new routes
                            novelty = new_cells * 70.0 + pin_cnt * 24.0 + gap_km * 1.2 - hub_frac * 28.0
                            score = novelty / max(min(save_s, 10.0), 0.2)
                            cands.append((score, prev_i + 1, i))
            recent_visits[nd].append(i)
            if len(recent_visits[nd]) > keep_hist:
                recent_visits[nd].pop(0)

    cands.sort(key=lambda x: x[0])

    # Protect opening city impression (first ~1-2 real trips) + distinct route coverage per Hub with max lingering ceiling
    open_protect_end = 1
    while open_protect_end < n - 1 and cum_km[open_protect_end] < min(24.0, cum_km[-1] * 0.05):
        open_protect_end += 1

    hub_orig_km = defaultdict(float)
    for k in range(1, n):
        if hub_ids[k] >= 0:
            hub_orig_km[hub_ids[k]] += seg_dists[k]
    hub_rem_km = dict(hub_orig_km)
    min_hub_follow_km = {hid: min(km * 0.25, 7.0 if is_reel else 15.0) for hid, km in hub_orig_km.items()}
    max_hub_follow_km = {hid: (17.0 if is_reel else 30.0) for hid in hub_orig_km}

    # Live grid cell coverage counts (~5 km cells) so overlapping repeat city streets auto-plot while distinct streets stay!
    cell_045 = [(round(p["lat"] / 0.045), round(p["lon"] / 0.045)) for p in points]
    follow_cell_cnt = defaultdict(int)
    for c in cell_045:
        follow_cell_cnt[c] += 1

    is_follow = [True] * n
    cur_fs = total_scenic_s
    for _, bi, bj in cands:
        # Stop once global follow-km/duration target is balanced AND no city Hub is still lingering over its budget
        over_hub_budget = any(hub_rem_km[h] > max_hub_follow_km[h] for h in hub_rem_km)
        if (cur_fs <= target_hero_s or cur_follow_km <= min_target_follow_km) and not over_hub_budget:
            break
        if bi <= open_protect_end:
            continue
        touches_over_hub = any(hub_ids[k] >= 0 and hub_rem_km[hub_ids[k]] > max_hub_follow_km[hub_ids[k]] for k in range(bi, bj + 1))
        if (cur_fs <= target_hero_s or cur_follow_km <= min_target_follow_km) and not touches_over_hub:
            continue

        gain_s = 0.0
        gain_km = 0.0
        m_delta = defaultdict(float)
        h_delta = defaultdict(float)
        c_delta = defaultdict(int)
        for k in range(bi, bj + 1):
            if is_follow[k]:
                if points[k].get("auto_plot_override") is False:
                    continue
                gain_s += follow_sec[k]
                gain_km += seg_dists[k]
                m_delta[month_keys[k]] += follow_sec[k]
                if hub_ids[k] >= 0:
                    h_delta[hub_ids[k]] += seg_dists[k]
                c_delta[cell_045[k]] += 1
        if gain_s < 0.2:
            continue
        if any(month_rem_s[m] - dm < min_month_keep.get(m, 0.0) for m, dm in m_delta.items()):
            continue
        if any(hub_rem_km[h] - dkm < min_hub_follow_km.get(h, 0.0) for h, dkm in h_delta.items()):
            continue
        # Keep distinct non-overlapping city routes when hub is already reasonably concise
        if not touches_over_hub and h_delta:
            unique_cells_lost = sum(1 for c, dc in c_delta.items() if follow_cell_cnt[c] <= dc)
            if unique_cells_lost > max(2, len(c_delta) // 2):
                continue

        left = bi
        while left > 1 and not is_follow[left - 1]:
            left -= 1
        right = bj
        while right < n - 1 and not is_follow[right + 1]:
            right += 1
        if haversine_km(points[left - 1]["lat"], points[left - 1]["lon"], points[right]["lat"], points[right]["lon"]) > 11.5:
            continue

        for k in range(bi, bj + 1):
            if is_follow[k] and points[k].get("auto_plot_override") is not False:
                is_follow[k] = False
                cur_fs -= follow_sec[k]
                cur_follow_km -= seg_dists[k]
                month_rem_s[month_keys[k]] -= follow_sec[k]
                follow_cell_cnt[cell_045[k]] -= 1
                if hub_ids[k] >= 0:
                    hub_rem_km[hub_ids[k]] -= seg_dists[k]

    for k in range(1, n):
        ov = points[k].get("auto_plot_override")
        if ov is True:
            is_follow[k] = False
        elif ov is False:
            is_follow[k] = True

    ai = 1
    while ai < n:
        if not is_follow[ai]:
            aj = ai
            while aj < n and not is_follow[aj]:
                aj += 1
            if (aj - ai) < 4 and not any(points[k].get("auto_plot_override") is True for k in range(ai, aj)):
                for k in range(ai, aj):
                    is_follow[k] = True
            else:
                end_pt_i = min(aj - 1, n - 1)
                if not any(points[k].get("auto_plot_override") is True for k in range(ai, aj)):
                    if haversine_km(points[ai - 1]["lat"], points[ai - 1]["lon"], points[end_pt_i]["lat"], points[end_pt_i]["lon"]) > 11.5:
                        for k in range(ai, aj):
                            is_follow[k] = True
            ai = aj
        else:
            ai += 1

    auto_plot = [not f for f in is_follow]
    auto_plot[0] = False
    return auto_plot, follow_sec


def _smooth_ground_run(run_pts):
    """Prune <120m GPS micro-jitter while preserving turns/bridges/stays, then apply 1 gentle Chaikin pass."""
    if len(run_pts) <= 3:
        return [dict(p) for p in run_pts]

    # Step 1: drop tiny sub-60m redundant samples unless carrying a visit/anchor tag
    dedup = [dict(run_pts[0])]
    for i in range(1, len(run_pts) - 1):
        p = run_pts[i]
        if p.get("is_visit") or p.get("_pin_lock") or p.get("_loop_anchor"):
            dedup.append(dict(p))
            continue
        if haversine_km(dedup[-1]["lat"], dedup[-1]["lon"], p["lat"], p["lon"]) >= 0.08:
            dedup.append(dict(p))
    dedup.append(dict(run_pts[-1]))

    if len(dedup) <= 3:
        return dedup

    # Step 2: perpendicular deviation filter (<0.11 km wobble) keeping turns > 32 deg & anchors
    pruned = [dedup[0]]
    for i in range(1, len(dedup) - 1):
        prev = pruned[-1]
        cur = dedup[i]
        nxt = dedup[i + 1]
        if cur.get("is_visit") or cur.get("_pin_lock") or cur.get("_loop_anchor"):
            pruned.append(cur)
            continue
        d1 = haversine_km(prev["lat"], prev["lon"], cur["lat"], cur["lon"])
        d2 = haversine_km(cur["lat"], cur["lon"], nxt["lat"], nxt["lon"])
        if d1 > 2.2 or d2 > 2.2:
            pruned.append(cur)
            continue
        b1 = bearing_deg(prev["lat"], prev["lon"], cur["lat"], cur["lon"])
        b2 = bearing_deg(cur["lat"], cur["lon"], nxt["lat"], nxt["lon"])
        if turn_angle_deg(b1, b2) >= 32.0:
            pruned.append(cur)
            continue
        # Perpendicular height from cur to chord prev->nxt in km
        ax, ay = cur["lon"] - prev["lon"], cur["lat"] - prev["lat"]
        bx, by = nxt["lon"] - prev["lon"], nxt["lat"] - prev["lat"]
        blen = math.hypot(bx, by)
        if blen < 1e-8:
            continue
        perp_deg = abs(ax * by - ay * bx) / blen
        if perp_deg * 111.0 >= 0.11:
            pruned.append(cur)
    pruned.append(dedup[-1])

    if len(pruned) <= 3:
        return pruned

    # Step 3: 1 gentle corner-smoothing Chaikin pass on road vertices (<8.5 km) so turns flow cleanly
    out = [pruned[0]]
    for i in range(1, len(pruned) - 1):
        a = pruned[i - 1]
        b = pruned[i]
        c = pruned[i + 1]
        d_ab = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])
        d_bc = haversine_km(b["lat"], b["lon"], c["lat"], c["lon"])
        if d_ab < 8.5 and d_bc < 8.5 and not b.get("_pin_lock") and not b.get("_loop_anchor"):
            q1 = dict(b)
            q1["lat"] = 0.75 * b["lat"] + 0.25 * a["lat"]
            q1["lon"] = 0.75 * b["lon"] + 0.25 * a["lon"]
            q1["ts"] = 0.75 * b["ts"] + 0.25 * a["ts"]
            q1["dt"] = datetime.fromtimestamp(q1["ts"], tz=b["dt"].tzinfo)
            q2 = dict(b)
            q2["lat"] = 0.75 * b["lat"] + 0.25 * c["lat"]
            q2["lon"] = 0.75 * b["lon"] + 0.25 * c["lon"]
            q2["ts"] = 0.75 * b["ts"] + 0.25 * c["ts"]
            q2["dt"] = datetime.fromtimestamp(q2["ts"], tz=b["dt"].tzinfo)
            out.append(q1)
            out.append(q2)
        else:
            out.append(b)
    out.append(pruned[-1])
    return out


def build_dual_track(points, seg_dists, cum_km, auto_plot, pins, hubs, target_hero_s=None):
    """
    Cleanly decouple Hero Track (smooth continuous Car & Airplane path) from Track 2 (bg_loops).
    - Skipped AUTO-PLOT loops are completely removed from Hero so the Car NEVER races through them.
    - Each extracted loop stores world coords + reveal anchor onto Hero playback time so it gently
      draws & fades in the background in lockstep with the journey.
    """
    n = len(points)
    pin_pts = [(info["hit_idx"], pl_key) for pl_key, info in pins.items()]
    pin_by_idx = {hi: pl_key for hi, pl_key in pin_pts}

    # Build Hero raw points + capture extracted AUTO-PLOT loops
    hero_raw = [dict(points[0])]
    hero_raw[0]["_orig_idx"] = 0
    bg_loops = []

    i = 1
    while i < n:
        if auto_plot[i]:
            j = i
            while j < n and auto_plot[j]:
                j += 1
            # Extract polyline from anchor i-1 through j-1 (closed loop gap <= 9.5 km back to bridge target)
            anchor_idx = len(hero_raw) - 1
            hero_raw[anchor_idx]["_loop_anchor"] = True
            loop_pts = [points[i - 1]]
            loop_km = 0.0
            for k in range(i, j):
                loop_km += seg_dists[k]
                # Lightly downsample ultra-dense <0.12km vertices inside bg loops for crisp fast drawing
                if k == j - 1 or haversine_km(loop_pts[-1]["lat"], loop_pts[-1]["lon"], points[k]["lat"], points[k]["lon"]) >= 0.12:
                    loop_pts.append(points[k])

            # Compute zoom0 world coords once for C++ drawing
            if len(loop_pts) >= 2 and loop_km > 0.2:
                lats_l = np.clip(np.array([p["lat"] for p in loop_pts], dtype=np.float64), -85.0511, 85.0511)
                lons_l = np.array([p["lon"] for p in loop_pts], dtype=np.float64)
                wx0_l = (lons_l + 180.0) / 360.0 * 256.0
                lr_l = np.radians(lats_l)
                wy0_l = (1.0 - np.log(np.tan(lr_l) + 1.0 / np.cos(lr_l)) / math.pi) / 2.0 * 256.0
                bg_loops.append({
                    "wx0": wx0_l,
                    "wy0": wy0_l,
                    "km": loop_km,
                    "month": points[i]["dt"].month - 1,
                    "anchor_raw_idx": anchor_idx,
                    "orig_i0": i,
                    "orig_i1": j - 1,
                    "t0": points[i]["ts"],
                    "t1": points[j - 1]["ts"],
                })

            # Bridge seamlessly across <= 9.5 km closed loop gap if > 1.2 km so Hero stays physically continuous
            if j < n:
                p_from = hero_raw[-1]
                p_to = points[j]
                gap = haversine_km(p_from["lat"], p_from["lon"], p_to["lat"], p_to["lon"])
                if gap > 1.2:
                    n_br = min(8, int(math.ceil(gap / 1.2)))
                    for bstep in range(1, n_br):
                        fr = bstep / n_br
                        bts = p_from["ts"] + fr * (p_to["ts"] - p_from["ts"])
                        hero_raw.append({
                            "ts": bts,
                            "dt": datetime.fromtimestamp(bts, tz=p_to["dt"].tzinfo),
                            "lat": p_from["lat"] + fr * (p_to["lat"] - p_from["lat"]),
                            "lon": p_from["lon"] + fr * (p_to["lon"] - p_from["lon"]),
                            "place": p_from.get("place", "") if fr < 0.5 else p_to.get("place", ""),
                            "mode": "ground",
                            "is_visit": False,
                            "dwell_min": 0.0,
                            "_orig_idx": j,
                        })
                nxt_p = dict(p_to)
                nxt_p["_orig_idx"] = j
                if j in pin_by_idx:
                    nxt_p["_pin_lock"] = pin_by_idx[j]
                hero_raw.append(nxt_p)
            i = j + 1 if j < n else j
        else:
            cp = dict(points[i])
            cp["_orig_idx"] = i
            if i in pin_by_idx:
                cp["_pin_lock"] = pin_by_idx[i]
            hero_raw.append(cp)
            i += 1

    # Smooth contiguous ground runs while leaving curved flight arcs intact
    smoothed = []
    ri = 0
    while ri < len(hero_raw):
        is_fly = (hero_raw[ri].get("mode") == "flight")
        rj = ri
        while rj < len(hero_raw) and (hero_raw[rj].get("mode") == "flight") == is_fly:
            rj += 1
        chunk = hero_raw[ri:rj]
        if is_fly:
            smoothed.extend(dict(p) for p in chunk)
        else:
            smoothed.extend(_smooth_ground_run(chunk))
        ri = rj

    # Dense uniform road subdivision (< 3.0 km steps) + strictly monotonic timestamps
    hero_pts = subdivide_long_ground_segments(smoothed, max_step_km=3.0)
    for k in range(1, len(hero_pts)):
        if hero_pts[k]["ts"] < hero_pts[k - 1]["ts"]:
            hero_pts[k]["ts"] = hero_pts[k - 1]["ts"]
            hero_pts[k]["dt"] = hero_pts[k - 1]["dt"]

    nh = len(hero_pts)
    h_seg_dists = [0.0] * nh
    h_cum_km = [0.0] * nh
    for k in range(1, nh):
        h_seg_dists[k] = haversine_km(hero_pts[k - 1]["lat"], hero_pts[k - 1]["lon"], hero_pts[k]["lat"], hero_pts[k]["lon"])
        h_cum_km[k] = h_cum_km[k - 1] + h_seg_dists[k]

    # Normalize bg loop displayed distance so Hero + AUTO-PLOT sum cleanly to raw total_km
    raw_bg_sum = sum(lp["km"] for lp in bg_loops)
    if raw_bg_sum > 1e-6:
        rem_km = max(0.0, cum_km[-1] - h_cum_km[-1])
        bg_sc = rem_km / raw_bg_sum
        for lp in bg_loops:
            lp["km"] *= bg_sc

    # Map Hero points to Hubs + Transit Corridor detection (pass-through past Hubs stays highway speed!)
    h_hub_ids = [-1] * nh
    h_hub_dists = [999.0] * nh
    for k, p in enumerate(hero_pts):
        bd, bh = 999.0, -1
        for h in hubs:
            dh = haversine_km(p["lat"], p["lon"], h["lat"], h["lon"])
            if dh < bd:
                bd, bh = dh, h["id"]
        h_hub_dists[k] = bd
        if bd <= 10.5:
            h_hub_ids[k] = bh

    eff_dh = list(h_hub_dists)
    for k in range(nh):
        if h_hub_dists[k] <= 18.0 and hero_pts[k].get("mode") != "flight":
            k0 = max(0, k - 12)
            k1 = min(nh - 1, k + 12)
            span_disp = haversine_km(hero_pts[k0]["lat"], hero_pts[k0]["lon"], hero_pts[k1]["lat"], hero_pts[k1]["lon"])
            # Moving cleanly across a >= 22 km corridor past/through an intermediate hub -> treat as fast transit!
            if span_disp >= 22.0 and (h_cum_km[k1] - h_cum_km[k0]) <= span_disp * 1.45:
                eff_dh[k] = max(eff_dh[k], 24.0)

    z_off_nom = 0.90
    h_reg_z = compute_regime_zooms(hero_pts, hubs, h_hub_ids, z_off=z_off_nom)
    raw_spd = np.zeros(nh, dtype=np.float64)
    raw_spd[0] = 92.0
    for k in range(1, nh):
        if hero_pts[k].get("mode") == "flight" or hero_pts[k - 1].get("mode") == "flight":
            raw_spd[k] = 300.0
        else:
            dh = eff_dh[k]
            if dh <= 9.5:
                # Calm, gradual movement inside true city Hubs
                raw_spd[k] = 92.0
            elif dh <= 20.0:
                ramp = (dh - 9.5) / 10.5
                ramp = ramp * ramp * (3.0 - 2.0 * ramp)
                raw_spd[k] = 92.0 + 143.0 * ramp
            else:
                # Long far-away inter-city stretches accelerate smoothly without overspeeding
                ramp2 = min(1.0, (dh - 20.0) / 48.0)
                ramp2 = ramp2 * ramp2 * (3.0 - 2.0 * ramp2)
                raw_spd[k] = 205.0 + 105.0 * ramp2

    spd_smooth = _gaussian_smooth_1d(raw_spd, 6.0)
    init_zoom = _gaussian_smooth_1d(h_reg_z, 12.0)
    hero_dt_sec = [0.0] * nh
    for k in range(1, nh):
        z = float(init_zoom[k])
        wx1, wy1 = latlon_to_world(hero_pts[k - 1]["lat"], hero_pts[k - 1]["lon"], z)
        wx2, wy2 = latlon_to_world(hero_pts[k]["lat"], hero_pts[k]["lon"], z)
        px_d = math.hypot(wx2 - wx1, wy2 - wy1)
        if px_d > 0.2:
            hero_dt_sec[k] = max(0.004, px_d / max(spd_smooth[k], 78.0))

    def _compress_highways_only(dt_list, tot_target):
        tot = sum(dt_list)
        if tot_target is None or tot <= tot_target * 1.05:
            return
        # Never compress opening ~3.0s or ending ~3.0s (2x zoom transitions!)
        cum_t = [0.0] * nh
        for k in range(1, nh):
            cum_t[k] = cum_t[k - 1] + dt_list[k]
        hw_mask = [
            1.0 if (
                k > 0
                and hero_pts[k].get("mode") != "flight"
                and eff_dh[k] > 11.0
                and cum_t[k] > 3.0
                and (tot - cum_t[k]) > 3.0
            ) else 0.0
            for k in range(nh)
        ]
        hw_sum = sum(dt_list[k] * hw_mask[k] for k in range(1, nh))
        if hw_sum > 3.0:
            need_save = max(0.0, tot - tot_target)
            target_hw = max(hw_sum * 0.42, hw_sum - need_save)
            hw_sc = min(2.05, hw_sum / max(target_hw, 1.0))
            for k in range(1, nh):
                if hw_mask[k] > 0.0:
                    w_dist = min(1.0, (eff_dh[k] - 11.0) / 18.0)
                    dt_list[k] /= (1.0 + (hw_sc - 1.0) * w_dist)

        # Stage 2: If still above target duration (e.g., 100% manual FOLLOW or dense city timeline),
        # scale middle travel cleanly so Smart Reel stays ~60-85s max (never 3-4 mins!).
        tot2 = sum(dt_list)
        max_cap = tot_target * 1.25  # ~75s for 60s Smart Reel, ~125s for 100s Balanced
        if tot2 > max_cap:
            mid_sum = sum(dt_list[k] for k in range(1, nh) if cum_t[k] > 3.0 and (tot - cum_t[k]) > 3.0)
            if mid_sum > 6.0:
                fixed = tot2 - mid_sum
                want_mid = max(mid_sum * 0.12, tot_target - fixed)
                g_sc = min(12.0, mid_sum / max(want_mid, 1.0))
                for k in range(1, nh):
                    if cum_t[k] > 3.0 and (tot - cum_t[k]) > 3.0:
                        # Protect city Hubs slightly more than open roads so relative rhythm holds cleanly
                        k_sc = g_sc * (0.85 if eff_dh[k] <= 11.0 else 1.15)
                        dt_list[k] /= max(1.0, k_sc)

    _compress_highways_only(hero_dt_sec, target_hero_s)

    hero_weights = [0.0] * nh
    for k in range(1, nh):
        hero_weights[k] = hero_weights[k - 1] + hero_dt_sec[k]

    # Pass 2: Equalize segment dt against REAL drone camera zoom (including 2x opening & closing zoom!)
    if nh >= 4 and hero_weights[-1] > 0.5:
        fps_est = 30
        n_est = max(60, int(round(hero_weights[-1] * fps_est)))
        est_cam = precompute_drone_camera(
            hero_pts, hero_weights, hubs, z_off_nom, 0.0, n_est, n_est, 1, 0.0, 0.0, 7.0, fps_est, 1080, 1920
        )
        seg_w_mids = np.array([0.5 * (hero_weights[k - 1] + hero_weights[k]) for k in range(1, nh)], dtype=np.float64)
        cam_zoom_at_seg = np.interp(seg_w_mids, est_cam["h_w"], est_cam["cam_zoom"])
        for k in range(1, nh):
            z = float(cam_zoom_at_seg[k - 1])
            wx1, wy1 = latlon_to_world(hero_pts[k - 1]["lat"], hero_pts[k - 1]["lon"], z)
            wx2, wy2 = latlon_to_world(hero_pts[k]["lat"], hero_pts[k]["lon"], z)
            px_actual = math.hypot(wx2 - wx1, wy2 - wy1)
            if px_actual > 0.25:
                hero_dt_sec[k] = max(0.004, px_actual / min(330.0, max(78.0, float(spd_smooth[k]))))
        _compress_highways_only(hero_dt_sec, target_hero_s)
        # Hard cap: prevent any ground return leg (e.g. M-2 Motorway) from leaping > 620 px/s,
        # while keeping Smart Reel / Balanced within target duration cap
        for k in range(1, nh):
            if hero_pts[k].get("mode") != "flight" and hero_pts[k - 1].get("mode") != "flight":
                z = float(cam_zoom_at_seg[k - 1])
                wx1, wy1 = latlon_to_world(hero_pts[k - 1]["lat"], hero_pts[k - 1]["lon"], z)
                wx2, wy2 = latlon_to_world(hero_pts[k]["lat"], hero_pts[k]["lon"], z)
                px_actual = math.hypot(wx2 - wx1, wy2 - wy1)
                if px_actual > 0.25:
                    hero_dt_sec[k] = max(hero_dt_sec[k], px_actual / 620.0)
        _compress_highways_only(hero_dt_sec, target_hero_s)
        hero_weights = [0.0] * nh
        for k in range(1, nh):
            hero_weights[k] = hero_weights[k - 1] + hero_dt_sec[k]

        # Pass 2b: Final polish for ending 2.4s (2x closing zoom-in): gently decelerate to calm stop (~90 px/s)
        n_est2 = max(60, int(round(hero_weights[-1] * fps_est)))
        est_cam2 = precompute_drone_camera(
            hero_pts, hero_weights, hubs, z_off_nom, 0.0, n_est2, n_est2, 1, 0.0, 0.0, 7.0, fps_est, 1080, 1920
        )
        seg_w_mids2 = np.array([0.5 * (hero_weights[k - 1] + hero_weights[k]) for k in range(1, nh)], dtype=np.float64)
        cam_z2 = np.interp(seg_w_mids2, est_cam2["h_w"], est_cam2["cam_zoom"])
        tot_now = hero_weights[-1]
        for k in range(1, nh):
            rem_s = tot_now - seg_w_mids2[k - 1]
            if rem_s <= 2.4:
                u_e = 1.0 - max(0.0, rem_s) / 2.4
                max_end_spd = min(float(spd_smooth[k]), 190.0 - 95.0 * (u_e * u_e))
                wx1, wy1 = latlon_to_world(hero_pts[k - 1]["lat"], hero_pts[k - 1]["lon"], float(cam_z2[k - 1]))
                wx2, wy2 = latlon_to_world(hero_pts[k]["lat"], hero_pts[k]["lon"], float(cam_z2[k - 1]))
                px2 = math.hypot(wx2 - wx1, wy2 - wy1)
                if px2 > 0.25:
                    hero_dt_sec[k] = max(hero_dt_sec[k], px2 / max(78.0, max_end_spd))
        hero_weights = [0.0] * nh
        for k in range(1, nh):
            hero_weights[k] = hero_weights[k - 1] + hero_dt_sec[k]
    elif nh >= 2 and hero_weights[-1] <= 0.0:
        hero_weights = [float(k) for k in range(nh)]
    total_w = max(hero_weights[-1], 1e-6)

    # Assign each bg_loop to nearest Hero anchor by timestamp; delay start so first 1-2 city routes run cleanly first!
    hero_ts_arr = np.array([p["ts"] for p in hero_pts], dtype=np.float64)
    for lp in bg_loops:
        mid_ts = 0.5 * (lp["t0"] + lp["t1"])
        hi = int(np.searchsorted(hero_ts_arr, mid_ts, side="left"))
        hi = max(0, min(nh - 1, hi))
        lp["anchor_w"] = hero_weights[hi]

    min_auto_start_w = min(5.5, total_w * 0.14) if total_w > 6.0 else 0.0
    bg_loops.sort(key=lambda lp: (lp["anchor_w"], lp["t0"]))
    last_w = min_auto_start_w - 0.14
    for lp in bg_loops:
        dur = max(0.65, min(1.15, 0.55 + 0.08 * math.sqrt(lp["km"])))
        max_rw = max(0.0, total_w - dur)
        rw = max(min_auto_start_w, lp["anchor_w"] - dur * 0.25)
        if rw - last_w < 0.14:
            rw = min(max_rw, last_w + 0.14)
        rw = max(0.0, min(max_rw, rw))
        lp["reveal_w"] = rw
        lp["reveal_dur"] = dur
        last_w = rw
    bg_loops.sort(key=lambda lp: lp["reveal_w"])

    # Resolve pin trigger weights across BOTH Hero Track and Background Loops
    pin_hit_w = {}
    for pl_key, info in pins.items():
        oi = info["hit_idx"]
        # First check if a bg_loop contains oi
        matched_lp = next((lp for lp in bg_loops if lp["orig_i0"] <= oi <= lp["orig_i1"]), None)
        if matched_lp is not None:
            span = max(1, matched_lp["orig_i1"] - matched_lp["orig_i0"])
            frac = (oi - matched_lp["orig_i0"]) / span
            pin_hit_w[pl_key] = matched_lp["reveal_w"] + frac * matched_lp["reveal_dur"]
        else:
            # Find nearest Hero point by spatial proximity after first occurrence ts
            pts_o = points[oi]
            best_k = min(
                range(nh),
                key=lambda k: haversine_km(hero_pts[k]["lat"], hero_pts[k]["lon"], pts_o["lat"], pts_o["lon"])
                + abs(hero_pts[k]["ts"] - pts_o["ts"]) * 1e-6,
            )
            pin_hit_w[pl_key] = hero_weights[best_k]

    return {
        "hero_pts": hero_pts,
        "hero_seg_dists": h_seg_dists,
        "hero_cum_km": h_cum_km,
        "hero_weights": hero_weights,
        "hero_hub_ids": h_hub_ids,
        "bg_loops": bg_loops,
        "pin_hit_w": pin_hit_w,
        "total_km": cum_km[-1],
    }


def compute_adaptive_weights(points, pin_hit_indices, montage_strength=1.0, hubs=None, hub_ids=None, hub_dists=None):
    """Compute AUTO-PLOT partition and corresponding Hero Track duration weights."""
    n = len(points)
    seg_dists = [0.0] * n
    cum_km = [0.0] * n
    for i in range(1, n):
        seg_dists[i] = haversine_km(points[i - 1]["lat"], points[i - 1]["lon"], points[i]["lat"], points[i]["lon"])
        cum_km[i] = cum_km[i - 1] + seg_dists[i]
    if hubs is None or hub_ids is None or hub_dists is None:
        hubs, hub_ids, hub_dists = detect_hubs(points, radius_km=9.0)

    auto_plot, follow_sec = _select_auto_plot_loops(
        points, seg_dists, cum_km, pin_hit_indices, hubs, hub_ids, hub_dists, montage_strength=montage_strength
    )
    weights = [0.0] * n
    for i in range(1, n):
        weights[i] = weights[i - 1] + (0.0 if auto_plot[i] else follow_sec[i])
    return seg_dists, cum_km, weights, auto_plot


def unique_output_path(path):
    """Avoid overwriting existing videos by appending (1), (2), ... when needed."""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    idx = 1
    while True:
        cand = f"{root} ({idx}){ext}"
        if not os.path.exists(cand):
            return cand
        idx += 1


def ask_render_preferences(default_year, prep):
    print("\n" + "-" * 60)
    print("VIDEO PREFERENCES (Press ENTER for Recommended)")
    print("-" * 60)

    total_km = prep["cum_km"][-1]
    w_reel = prep["weights_reel"][-1]
    w_bal = prep["weights_balanced"][-1]
    w_scenic = prep["weights_scenic"][-1]

    # 1. Pointer Speed & Smart Reel Mode (constant pointer speed across ALL timeline lengths!)
    presets = [
        ("1", "Smart_Reel",  w_reel,   BASE_POINTER_RATE, "key routes at steady speed, excess routes subtly auto-plot"),
        ("2", "Balanced",    w_bal,    BASE_POINTER_RATE, "more routes followed by pointer, fewer auto-plotted"),
        ("3", "Full_Scenic", w_scenic, BASE_POINTER_RATE, "every single route followed at constant 1x speed"),
    ]
    print(f"1. Video Pace & Route Mode (Timeline: {total_km:,.0f} km total):")
    for key, name, w_tot, rate, desc in presets:
        est_s = max(12, int(round(w_tot / rate)))
        print(f"   [{key}] {name.replace('_', ' '):<12} (~{fmt_eta(est_s)} - {desc})")
    print("   [4] Custom       (enter your own target main duration in seconds)")

    sp = input("   Choose [1-4] (default 1): ").strip()
    if sp == "4":
        custom_in = input("   Enter desired main duration in seconds (e.g. 60): ").strip()
        full_main_sec = max(12, int(custom_in)) if custom_in.isdigit() else max(12, int(round(w_reel / BASE_POINTER_RATE)))
        speed_label = f"Custom_{full_main_sec}s"
        weight_mode = "reel"
    else:
        chosen = next((p for p in presets if p[0] == sp), presets[0])
        speed_label = chosen[1]
        full_main_sec = max(12, int(round(chosen[2] / chosen[3])))
        weight_mode = "scenic" if chosen[0] == "3" else ("balanced" if chosen[0] == "2" else "reel")

    # 2. Camera Zoom Level
    print("\n2. Camera Zoom Level:")
    print("   [1] Close / Zoomed In (Recommended - closer street & city detail)")
    print("   [2] Balanced          (Standard city & highway framing)")
    print("   [3] Wide              (Broader regional map view)")
    zm = input("   Choose [1-3] (default 1): ").strip()
    zoom_map = {"1": 1.15, "2": 0.0, "3": -0.75}
    zoom_names = {"1": "Close", "2": "Balanced", "3": "Wide"}
    zoom_offset = zoom_map.get(zm, 1.15)
    zoom_label = zoom_names.get(zm, "Close")

    # 3. Render Mode
    print("\n3. Render Mode:")
    print("   [1] Full Video        (1080x1920 @ 30 fps - Recommended)")
    print("   [2] Full Quality Test (Best 20s highlight @ 1080x1920)")
    print("   [3] Quick Draft Test  (12s @ 540x960, fast encode - temporary)")
    mode = input("   Choose [1-3] (default 1): ").strip()
    test_mode = mode in ("2", "3")
    quick_draft = (mode == "3")

    # 4. Intro / Outro
    io_in = input("\n4. Add cinematic black-screen intro & fade-out outro? [Y/n] (default Y): ").strip().lower()
    use_intro_outro = io_in != "n"

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if quick_draft:
        intro_sec = 1.5 if use_intro_outro else 0.0
        render_main_sec = 8.5 if use_intro_outro else 10.0
        outro_sec = 2.0 if use_intro_outro else 2.0
        width, height = 540, 960
        raw_out = os.path.join(OUTPUT_DIR, f"{default_year}_travel_draft_12s_{speed_label.lower()}.mp4")
    elif test_mode:
        intro_sec = 2.8 if use_intro_outro else 0.0
        render_main_sec = 14 if use_intro_outro else 16
        outro_sec = 3.2 if use_intro_outro else 4.0
        width, height = 1080, 1920
        raw_out = os.path.join(OUTPUT_DIR, f"{default_year}_travel_test_20s_{speed_label.lower()}.mp4")
    else:
        intro_sec = 2.8 if use_intro_outro else 0.0
        render_main_sec = full_main_sec
        outro_sec = 7.0
        width, height = 1080, 1920
        raw_out = os.path.join(OUTPUT_DIR, f"{default_year}_travel.mp4")

    out_path = unique_output_path(raw_out)

    # 5. Tagline (no duplicate year!)
    default_tag = "A Year in Motion"
    tagline = input(f"\n5. Opening subtitle (default '{default_tag}'): ").strip() or default_tag

    # 6. Map labels
    lbl_in = input("\n6. Show city & landmark labels on map? [Y/n] (default Y): ").strip().lower()
    show_labels = lbl_in != "n"

    # 7. Subtle sound effects
    sfx_in = input("\n7. Add subtle sound effects (synced destination chimes & air whoosh)? [Y/n] (default Y): ").strip().lower()
    use_sfx = sfx_in != "n"

    # 8. Background music
    audio_files = []
    for ext in ("*.mp3", "*.m4a", "*.wav"):
        audio_files.extend(glob.glob(os.path.join(BASE_DIR, ext)))
    audio_files.sort()

    music_file = None
    if audio_files:
        print("\n8. Background Music found in folder:")
        print("   [0] No music")
        for idx, af in enumerate(audio_files, start=1):
            print(f"   [{idx}] {os.path.basename(af)}")
        m_choice = input("   Choose track number (default 0): ").strip()
        if m_choice.isdigit() and 1 <= int(m_choice) <= len(audio_files):
            music_file = audio_files[int(m_choice) - 1]
    else:
        print("\n8. Background Music: (No .mp3/.wav found in folder - skipping)")

    total_dur = int(round(intro_sec + render_main_sec + outro_sec))
    print("\n" + "-" * 60)
    print(f"  Output   : {os.path.basename(out_path)}")
    print(f"  Speed    : {speed_label} | Zoom: {zoom_label} | Duration: ~{total_dur}s {'(Test)' if test_mode else '(Full)'}")
    print(f"  Intro    : {'Cinematic Fade-In' if use_intro_outro else 'None'} | Quality: {width}x{height} @ 30 fps")
    print(f"  Subtitle : {tagline}")
    print(f"  Labels   : {'On' if show_labels else 'Off'} | SFX: {'On' if use_sfx else 'Off'} | Music: {os.path.basename(music_file) if music_file else 'None'}")
    print("-" * 60)

    return {
        "full_main_sec": full_main_sec,
        "weight_mode": weight_mode,
        "intro_sec": intro_sec,
        "main_sec": render_main_sec,
        "outro_sec": outro_sec,
        "use_intro_outro": use_intro_outro,
        "zoom_offset": zoom_offset,
        "test_mode": test_mode,
        "quick_draft": quick_draft,
        "tagline": tagline,
        "show_labels": show_labels,
        "width": width,
        "height": height,
        "fps": 30,
        "use_sfx": use_sfx,
        "music_file": music_file,
        "out_path": out_path,
    }


# --- Map & Visual Helpers ---
def latlon_to_world(lat, lon, zoom):
    lat = max(min(lat, 85.0511), -85.0511)
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n * 256.0
    lat_rad = math.radians(lat)
    y = (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n * 256.0
    return x, y


_TILE_RAM_CACHE = {}
_TILE_RAM_LOCK = threading.Lock()
_TILE_RAM_MAX = 2048
_CANVAS_CACHE = {"key": None, "arr": None}


def fetch_composite_tile(z, x, y, session, show_labels):
    n = 2 ** z
    x = x % n
    if y < 0 or y >= n:
        return np.full((256, 256, 3), (12, 16, 22), dtype=np.uint8)

    ckey = (z, x, y, bool(show_labels))
    with _TILE_RAM_LOCK:
        cached = _TILE_RAM_CACHE.get(ckey)
    if cached is not None:
        return cached

    os.makedirs(TILE_CACHE_DIR, exist_ok=True)
    sat_path = os.path.join(TILE_CACHE_DIR, f"{z}_{y}_{x}.jpg")
    if os.path.exists(sat_path):
        sat = Image.open(sat_path).convert("RGBA")
    else:
        try:
            r = session.get(EOX_TILE_URL.format(z=z, y=y, x=x), timeout=3.5)
            if r.status_code == 200:
                img = Image.open(BytesIO(r.content)).convert("RGB")
                img = ImageEnhance.Brightness(img).enhance(0.52)
                img = ImageEnhance.Contrast(img).enhance(1.18)
                img.save(sat_path, "JPEG", quality=90)
                sat = img.convert("RGBA")
            else:
                sat = Image.new("RGBA", (256, 256), (14, 18, 26, 255))
        except Exception:
            sat = Image.new("RGBA", (256, 256), (14, 18, 26, 255))

    if show_labels:
        lbl_path = os.path.join(TILE_CACHE_DIR, f"esri_lbl_{z}_{y}_{x}.png")
        lbl = None
        if os.path.exists(lbl_path):
            lbl = Image.open(lbl_path).convert("RGBA")
        else:
            try:
                r = session.get(LABEL_TILE_URL.format(z=z, y=y, x=x), timeout=3.5)
                if r.status_code == 200:
                    lbl = Image.open(BytesIO(r.content)).convert("RGBA").resize((256, 256), Image.Resampling.LANCZOS)
                    lbl.save(lbl_path, "PNG")
            except Exception:
                lbl = None
        if lbl is not None:
            sat = Image.alpha_composite(sat, lbl)

    out_arr = np.asarray(sat.convert("RGB"), dtype=np.uint8).copy()
    with _TILE_RAM_LOCK:
        if len(_TILE_RAM_CACHE) >= _TILE_RAM_MAX:
            for k_old in list(_TILE_RAM_CACHE.keys())[:_TILE_RAM_MAX // 4]:
                _TILE_RAM_CACHE.pop(k_old, None)
        _TILE_RAM_CACHE[ckey] = out_arr
    return out_arr


def render_map_bg(center_lat, center_lon, zoom_float, width, height, session, show_labels):
    z = max(3, min(14, int(round(zoom_float))))
    scale = 2.0 ** (zoom_float - z)
    cx, cy = latlon_to_world(center_lat, center_lon, z)

    half_w = (width / 2.0) / scale
    half_h = (height / 2.0) / scale
    x0, y0 = cx - half_w, cy - half_h
    x1, y1 = cx + half_w, cy + half_h

    tx0, ty0 = int(math.floor(x0 / 256)), int(math.floor(y0 / 256))
    tx1, ty1 = int(math.floor(x1 / 256)), int(math.floor(y1 / 256))

    ckey = (z, tx0, ty0, tx1, ty1, bool(show_labels))
    if _CANVAS_CACHE["key"] == ckey and _CANVAS_CACHE["arr"] is not None:
        canvas = _CANVAS_CACHE["arr"]
    else:
        n_tiles = 2 ** z
        with _TILE_RAM_LOCK:
            missing = [
                (tx, ty)
                for tx in range(tx0, tx1 + 1)
                for ty in range(ty0, ty1 + 1)
                if 0 <= ty < n_tiles and (z, tx % n_tiles, ty, bool(show_labels)) not in _TILE_RAM_CACHE
            ]
        if len(missing) > 1:
            def _warm_tile(coords):
                s_loc = requests.Session()
                s_loc.headers.update({"User-Agent": "TimelineVideoRenderer/6.0"})
                fetch_composite_tile(z, coords[0], coords[1], s_loc, show_labels)
            with ThreadPoolExecutor(max_workers=8) as ex:
                list(ex.map(_warm_tile, missing))

        ch = (ty1 - ty0 + 1) * 256
        cw = (tx1 - tx0 + 1) * 256
        canvas = np.full((ch, cw, 3), (12, 16, 22), dtype=np.uint8)
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                tile = fetch_composite_tile(z, tx, ty, session, show_labels)
                ox, oy = (tx - tx0) * 256, (ty - ty0) * 256
                canvas[oy:oy + 256, ox:ox + 256] = tile
        _CANVAS_CACHE["key"] = ckey
        _CANVAS_CACHE["arr"] = canvas

    rx0 = max(0, int(round(x0 - tx0 * 256)))
    ry0 = max(0, int(round(y0 - ty0 * 256)))
    rx1 = min(canvas.shape[1], max(rx0 + 2, int(round(x1 - tx0 * 256))))
    ry1 = min(canvas.shape[0], max(ry0 + 2, int(round(y1 - ty0 * 256))))
    crop = canvas[ry0:ry1, rx0:rx1]
    return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)


def alpha_blend_roi(dst_rgb, src_rgba, x, y):
    """In-place fast C++/NumPy ROI alpha blend onto RGB uint8 framebuffer."""
    H, W = dst_rgb.shape[:2]
    sh, sw = src_rgba.shape[:2]
    x0, y0 = int(round(x)), int(round(y))
    x1, y1 = x0 + sw, y0 + sh
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = min(W, x1)
    dy1 = min(H, y1)
    w_c = dx1 - dx0
    h_c = dy1 - dy0
    if w_c <= 0 or h_c <= 0:
        return
    src = src_rgba[sy0:sy0 + h_c, sx0:sx0 + w_c]
    a = src[:, :, 3:4].astype(np.uint16)
    roi = dst_rgb[dy0:dy1, dx0:dx1].astype(np.uint16)
    dst_rgb[dy0:dy1, dx0:dx1] = ((roi * (255 - a) + src[:, :, :3].astype(np.uint16) * a + 127) // 255).astype(np.uint8)


def render_text_sprite(text, font, fill=(255, 255, 255, 255), shadow_alpha=215, stroke=2, pad=12):
    """Pre-render crisp text + OpenCV-blurred drop shadow into a tight RGBA NumPy array."""
    if not text:
        return None
    dummy = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])
    cw = tw + pad * 2 + stroke * 2
    ch = th + pad * 2 + stroke * 2 + 4
    ox = pad + stroke - bbox[0]
    oy = pad + stroke - bbox[1]

    shad = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(shad).text((ox, oy + 3), text, font=font, fill=shadow_alpha)
    shad_arr = cv2.GaussianBlur(np.asarray(shad, dtype=np.uint8), (0, 0), 2.2)

    fg_img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(fg_img).text(
        (ox, oy), text, font=font, fill=fill,
        stroke_width=stroke, stroke_fill=(0, 0, 0, int(shadow_alpha * 0.65)),
    )
    fg_arr = np.asarray(fg_img, dtype=np.uint8)

    # Composite black shadow beneath foreground text
    out = np.zeros((ch, cw, 4), dtype=np.uint8)
    sa = shad_arr.astype(np.uint16)
    fa = fg_arr[:, :, 3].astype(np.uint16)
    out_a = fa + (sa * (255 - fa) + 127) // 255
    safe_a = np.maximum(out_a, 1)
    for c in range(3):
        out[:, :, c] = np.clip((fg_arr[:, :, c].astype(np.uint16) * fa) // safe_a, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(out_a, 0, 255).astype(np.uint8)
    return out


def rotate_rgba_cv(rgba_arr, angle_deg):
    """Fast OpenCV sprite rotation with expanded canvas so corners never clip."""
    h, w = rgba_arr.shape[:2]
    diag = int(math.ceil(math.hypot(w, h))) + 4
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    M[0, 2] += (diag - w) * 0.5
    M[1, 2] += (diag - h) * 0.5
    return cv2.warpAffine(rgba_arr, M, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def make_vignette(width, height):
    alpha = np.zeros((height, width), dtype=np.uint8)
    top_h = int(height * 0.24)
    bot_h = int(height * 0.24)
    alpha[:top_h, :] = np.clip(np.linspace(185, 0, top_h), 0, 255).astype(np.uint8)[:, None]
    alpha[height - bot_h:, :] = np.clip(np.linspace(0, 200, bot_h), 0, 255).astype(np.uint8)[:, None]
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha
    return Image.fromarray(rgba, mode="RGBA")


def load_font(size, bold=True):
    size = max(10, int(round(size)))
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_centered_shadow_text(base_img, y, text, font, fill=(255, 255, 255, 255), shadow_alpha=215, stroke=2):
    if not text:
        return base_img
    dummy = ImageDraw.Draw(base_img)
    bbox = dummy.textbbox((0, 0), text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])
    pad = 16
    crop_w = min(base_img.width, tw + pad * 2)
    crop_h = th + pad * 2
    x = (base_img.width - tw) // 2
    cx0 = max(0, x - pad)
    cy0 = max(0, int(y) - pad)

    # Render drop shadow only inside a tight strip instead of full 1080x1920 GaussianBlur
    shad = Image.new("RGBA", (crop_w, crop_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shad)
    rel_x = x - cx0
    rel_y = int(y) - cy0
    sdraw.text((rel_x, rel_y + 3), text, font=font, fill=(0, 0, 0, shadow_alpha))
    shad = shad.filter(ImageFilter.GaussianBlur(4))
    base_img.alpha_composite(shad, (cx0, cy0))

    draw = ImageDraw.Draw(base_img)
    draw.text((x, int(y)), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0, int(shadow_alpha * 0.55)))
    return base_img


def boxes_overlap(b1, b2, pad=8):
    return not (b1[2] + pad < b2[0] or b1[0] - pad > b2[2] or b1[3] + pad < b2[1] or b1[1] - pad > b2[3])


def make_car_sprite(size_px):
    """Crisp top-down car icon facing UP (0 deg = North), 4x supersampled for smooth rotation."""
    ss = 4
    w = max(24, int(round(size_px))) * ss
    img = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = w / 2.0, w / 2.0
    bw, bh = w * 0.23, w * 0.36  # half-width, half-height

    # Soft outer glow shadow
    glow = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.rounded_rectangle((cx - bw * 1.35, cy - bh * 1.2, cx + bw * 1.35, cy + bh * 1.2), radius=int(bw * 0.8), fill=(0, 225, 255, 130))
    glow = glow.filter(ImageFilter.GaussianBlur(max(2, int(2.5 * ss))))
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)

    # Car body
    d.rounded_rectangle(
        (cx - bw, cy - bh, cx + bw, cy + bh),
        radius=int(bw * 0.55),
        fill=(255, 255, 255, 255),
        outline=(18, 28, 42, 240),
        width=max(2, int(1.6 * ss)),
    )
    # Windshield (front = top)
    d.polygon([
        (cx - bw * 0.72, cy - bh * 0.12),
        (cx + bw * 0.72, cy - bh * 0.12),
        (cx + bw * 0.56, cy - bh * 0.54),
        (cx - bw * 0.56, cy - bh * 0.54),
    ], fill=(22, 48, 76, 245))
    # Rear window
    d.polygon([
        (cx - bw * 0.62, cy + bh * 0.24),
        (cx + bw * 0.62, cy + bh * 0.24),
        (cx + bw * 0.52, cy + bh * 0.56),
        (cx - bw * 0.52, cy + bh * 0.56),
    ], fill=(32, 60, 90, 235))
    # Subtle headlights
    hr = max(2, int(bw * 0.2))
    d.ellipse((cx - bw * 0.72 - hr, cy - bh * 0.92 - hr, cx - bw * 0.72 + hr, cy - bh * 0.92 + hr), fill=(180, 245, 255, 255))
    d.ellipse((cx + bw * 0.72 - hr, cy - bh * 0.92 - hr, cx + bw * 0.72 + hr, cy - bh * 0.92 + hr), fill=(180, 245, 255, 255))

    return img.resize((w // ss, w // ss), Image.LANCZOS)


def make_airplane_sprite(size_px):
    """Crisp top-down airplane icon facing UP (0 deg = North), 4x supersampled for smooth rotation."""
    ss = 4
    w = max(32, int(round(size_px))) * ss
    img = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    cx, cy = w / 2.0, w / 2.0
    r = w * 0.40

    # Fuselage + swept wings + tailplane
    pts = [
        (cx, cy - r * 1.02),                 # nose
        (cx + r * 0.11, cy - r * 0.55),
        (cx + r * 0.13, cy - r * 0.18),
        (cx + r * 0.95, cy + r * 0.20),      # right wingtip
        (cx + r * 0.92, cy + r * 0.34),
        (cx + r * 0.13, cy + r * 0.16),
        (cx + r * 0.10, cy + r * 0.68),
        (cx + r * 0.40, cy + r * 0.90),      # right tailplane
        (cx + r * 0.38, cy + r * 1.00),
        (cx + r * 0.06, cy + r * 0.88),
        (cx, cy + r * 0.96),                 # tail tip
        (cx - r * 0.06, cy + r * 0.88),
        (cx - r * 0.38, cy + r * 1.00),      # left tailplane
        (cx - r * 0.40, cy + r * 0.90),
        (cx - r * 0.10, cy + r * 0.68),
        (cx - r * 0.13, cy + r * 0.16),
        (cx - r * 0.92, cy + r * 0.34),
        (cx - r * 0.95, cy + r * 0.20),      # left wingtip
        (cx - r * 0.13, cy - r * 0.18),
        (cx - r * 0.11, cy - r * 0.55),
    ]

    glow = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    ImageDraw.Draw(glow).polygon(pts, fill=(130, 235, 255, 160))
    glow = glow.filter(ImageFilter.GaussianBlur(max(2, int(3.0 * ss))))
    img = Image.alpha_composite(img, glow)

    ImageDraw.Draw(img).polygon(pts, fill=(255, 255, 255, 255), outline=(15, 30, 48, 220))
    return img.resize((w // ss, w // ss), Image.LANCZOS)


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    local_app = os.environ.get("LOCALAPPDATA", "")
    search_patterns = [
        os.path.join(local_app, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "**", "ffmpeg.exe"),
        os.path.join(local_app, "Microsoft", "WinGet", "Links", "ffmpeg.exe"),
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
    ]
    for pat in search_patterns:
        matches = glob.glob(pat, recursive=True)
        if matches:
            return matches[0]
    raise FileNotFoundError(
        "FFmpeg was not found. Run 'pip install imageio-ffmpeg' in PowerShell (fastest fix), "
        "or install FFmpeg and add it to your Windows PATH."
    )


def find_best_window(hero_pts, weights, cum_km, pin_hit_w, full_main_frames, clip_frames, bg_loops=None):
    total_w = weights[-1]
    clip_w = total_w * min(1.0, clip_frames / max(full_main_frames, 1))
    if clip_w >= total_w * 0.98:
        return 0.0, 0

    best_score = -1.0
    best_start_w = 0.0
    best_start_idx = 0

    steps = 64
    max_start_w = max(0.0, total_w - clip_w)
    for s in range(steps + 1):
        sw = (s / steps) * max_start_w
        ew = sw + clip_w

        i0 = int(np.searchsorted(weights, sw, side="left"))
        i1 = int(np.searchsorted(weights, ew, side="right"))
        i0 = min(i0, len(hero_pts) - 1)
        i1 = min(max(i1, i0 + 1), len(hero_pts) - 1)

        places = {
            hero_pts[j]["place"] for j in range(i0, i1 + 1)
            if hero_pts[j].get("place") and not any(rw in hero_pts[j]["place"].lower() for rw in ROAD_KEYWORDS)
        }
        pin_hits = sum(1 for pw in pin_hit_w.values() if sw <= pw <= ew)
        km_span = cum_km[i1] - cum_km[i0]
        bg_hits = sum(1 for lp in (bg_loops or []) if sw <= lp["reveal_w"] <= ew)
        # Prefer rich scenic journeys (90..450 km) with pins, distinct cities, and live background blooms
        km_score = min(km_span, 420.0) * 0.25 if km_span >= 40.0 else km_span * 0.05
        score = len(places) * 18.0 + pin_hits * 28.0 + km_score + min(bg_hits, 8) * 10.0
        if score > best_score:
            best_score = score
            best_start_w = sw
            best_start_idx = i0

    return best_start_w, best_start_idx


def precompute_exact_pin_arrival_times(pin_hit_w, total_w, start_w, intro_frames, main_frames, full_main_frames, fps):
    """Exact arrival SFX timestamps across Hero + AUTO-PLOT pin hits."""
    arrived = []
    span_w = (main_frames / max(full_main_frames - 1, 1)) * total_w
    end_w = min(total_w, start_w + span_w)
    for pw in pin_hit_w.values():
        if start_w < pw <= end_w:
            frac = (pw - start_w) / max(span_w, 1e-6)
            f = frac * main_frames
            if f > 2.0:
                arrived.append((intro_frames + f) / fps)

    times = sorted(arrived)
    spaced = []
    for t in times:
        if not spaced or (t - spaced[-1]) >= 1.8:
            spaced.append(t)
    return spaced


def synthesize_sfx_wav(wav_path, total_sec, intro_sec, outro_start_sec, ping_times):
    """
    Subtle, warm, cinematic SFX:
    - Soft low-pass air swell on intro reveal & outro zoom-out.
    - Warm, muted marimba/kalimba-style wooden chime synced exactly to destination ripple arrivals.
    """
    sr = 44100
    n_samples = int(math.ceil(total_sec * sr))
    buf = np.zeros(n_samples, dtype=np.float32)

    def add_soft_swell(center_sec, dur_sec, amp=0.055):
        n = int(dur_sec * sr)
        start = int((center_sec - dur_sec * 0.5) * sr)
        if n <= 20 or start >= n_samples or start + n <= 0:
            return
        rng = np.random.default_rng(108)
        noise = rng.standard_normal(n).astype(np.float32)
        # 3-pass smoothing for deep, silky air swell (no harsh hiss)
        k = 45
        ker = np.ones(k, dtype=np.float32) / k
        s = np.convolve(noise, ker, mode="same")
        s = np.convolve(s, ker, mode="same")
        s = np.convolve(s, ker, mode="same")
        t = np.linspace(0.0, 1.0, n, dtype=np.float32)
        env = (np.maximum(0.0, np.sin(math.pi * t)) ** 2.2)
        sig = s * env * amp * 5.0
        s0 = max(0, start)
        e0 = min(n_samples, start + n)
        buf[s0:e0] += sig[s0 - start:e0 - start]

    if intro_sec > 0.5:
        add_soft_swell(intro_sec * 0.85, 1.2, amp=0.115)
    add_soft_swell(outro_start_sec + 0.45, 1.5, amp=0.095)

    # Pentatonic warm notes (C4, D4, E4, G4, A4) cycling gently so chimes feel musical, never repetitive
    notes = [261.63, 293.66, 329.63, 392.00, 440.00]
    for ci, pt_sec in enumerate(ping_times):
        start = int(pt_sec * sr)
        dur = 0.65
        n = int(dur * sr)
        if start < 0 or start >= n_samples:
            continue
        freq = notes[ci % len(notes)]
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        attack = np.minimum(1.0, t / 0.012)
        decay_f = np.exp(-t * 7.5)
        decay_h = np.exp(-t * 14.0)
        # Warm marimba-like fundamental + gentle octave shimmer
        tone = (
            0.78 * np.sin(2.0 * math.pi * freq * t) * decay_f
            + 0.22 * np.sin(2.0 * math.pi * (freq * 2.0) * t) * decay_h
        )
        sig = tone * attack * 0.18
        e0 = min(n_samples, start + n)
        buf[start:e0] += sig[:e0 - start]

    buf = np.nan_to_num(buf, nan=0.0, posinf=0.95, neginf=-0.95)
    buf = np.clip(buf, -0.95, 0.95)
    pcm = (buf * 32767.0).astype(np.int16)
    stereo = np.column_stack((pcm, pcm)).ravel()
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())


def render_intro_frame(f, intro_frames, W, H, S, year, tagline, first_map_rgb, font_year, font_title, font_eyebrow):
    """Cinematic black-screen intro with smart de-duplication if the tagline already contains the year."""
    t = f / max(intro_frames - 1, 1)
    bg = Image.new("RGBA", (W, H), (6, 8, 13, 255))

    if t > 0.68:
        map_a = (t - 0.68) / 0.32
        ease = map_a * map_a * (3 - 2 * map_a)
        bg = Image.blend(bg.convert("RGB"), first_map_rgb, ease).convert("RGBA")

    if t < 0.28:
        ta = t / 0.28
    elif t < 0.72:
        ta = 1.0
    else:
        ta = max(0.0, 1.0 - (t - 0.72) / 0.28)

    alpha = int(255 * ta)
    if alpha > 2:
        yr_str = str(year)
        if yr_str in tagline:
            # Tagline already mentions the year -> show sleek eyebrow + tagline (no duplicate year!)
            bg = draw_centered_shadow_text(bg, int(H * 0.425), "TRAVEL RECAP", font_eyebrow, fill=(110, 215, 255, alpha), shadow_alpha=int(alpha * 0.8), stroke=2)
            bg = draw_centered_shadow_text(bg, int(H * 0.465), tagline.upper(), font_title, fill=(255, 255, 255, alpha), shadow_alpha=int(alpha * 0.85), stroke=2)
        else:
            bg = draw_centered_shadow_text(bg, int(H * 0.405), yr_str, font_year, fill=(110, 215, 255, alpha), shadow_alpha=int(alpha * 0.8), stroke=2)
            bg = draw_centered_shadow_text(bg, int(H * 0.475), tagline.upper(), font_title, fill=(255, 255, 255, alpha), shadow_alpha=int(alpha * 0.85), stroke=2)

        line_frac = min(1.0, t / 0.45)
        ease_line = 1 - (1 - line_frac) ** 3
        half_len = int(190 * S * ease_line)
        ly = int(H * 0.535)
        bar_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bdraw = ImageDraw.Draw(bar_layer)
        bdraw.line([(W // 2 - half_len, ly), (W // 2 + half_len, ly)], fill=(0, 225, 255, int(alpha * 0.85)), width=max(2, int(4 * S)))
        bg = Image.alpha_composite(bg, bar_layer.filter(ImageFilter.GaussianBlur(max(1, int(3 * S)))))
        ImageDraw.Draw(bg).line([(W // 2 - half_len, ly), (W // 2 + half_len, ly)], fill=(230, 250, 255, alpha), width=max(1, int(2 * S)))

    return bg.convert("RGB")


def probe_h264_encoder(ffmpeg_exe, quick_draft=False):
    """Detect fastest working H.264 encoder (Intel QSV / NVIDIA NVENC / AMD AMF -> libx264 fallback)."""
    for enc in ("h264_nvenc", "h264_qsv", "h264_amf"):
        try:
            r = subprocess.run(
                [ffmpeg_exe, "-y", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1", "-c:v", enc, "-f", "null", "-"],
                capture_output=True, text=True, timeout=6,
            )
            if r.returncode == 0:
                if enc == "h264_nvenc":
                    cq = "27" if quick_draft else "23"
                    return enc, ["-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-preset", "p4", "-cq", cq]
                if enc == "h264_qsv":
                    q = "29" if quick_draft else "26"
                    return enc, ["-c:v", "h264_qsv", "-pix_fmt", "nv12", "-preset", "faster", "-global_quality", q]
                if enc == "h264_amf":
                    return enc, ["-c:v", "h264_amf", "-pix_fmt", "yuv420p", "-quality", "speed"]
        except Exception:
            pass
    crf = "25" if quick_draft else "21"
    preset = "ultrafast" if quick_draft else "faster"
    return "libx264", ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", crf, "-preset", preset]


def prepare_timeline_render_data(points):
    session = requests.Session()
    session.headers.update({"User-Agent": "TimelineVideoRenderer/6.0"})
    osm_landmarks = fetch_osm_map_landmarks(points, session)
    points = verify_and_curve_flights(points, osm_landmarks)
    points = subdivide_long_ground_segments(points, max_step_km=4.0)
    points = enrich_places_if_missing(points, osm_landmarks, session)
    pins = auto_detect_pins(points, osm_landmarks=osm_landmarks, max_pins=34)
    pin_hit_indices = {info["hit_idx"] for info in pins.values()}
    hubs, hub_ids, hub_dists = detect_hubs(points, radius_km=9.0)

    seg_dists = [0.0] * len(points)
    cum_km = [0.0] * len(points)
    for i in range(1, len(points)):
        seg_dists[i] = haversine_km(points[i - 1]["lat"], points[i - 1]["lon"], points[i]["lat"], points[i]["lon"])
        cum_km[i] = cum_km[i - 1] + seg_dists[i]

    auto_reel, _ = _select_auto_plot_loops(points, seg_dists, cum_km, pin_hit_indices, hubs, hub_ids, hub_dists, montage_strength=1.0)
    auto_bal, _ = _select_auto_plot_loops(points, seg_dists, cum_km, pin_hit_indices, hubs, hub_ids, hub_dists, montage_strength=0.55)
    auto_scenic, _ = _select_auto_plot_loops(points, seg_dists, cum_km, pin_hit_indices, hubs, hub_ids, hub_dists, montage_strength=0.0)

    track_reel = build_dual_track(points, seg_dists, cum_km, auto_reel, pins, hubs, target_hero_s=60.0)
    track_bal = build_dual_track(points, seg_dists, cum_km, auto_bal, pins, hubs, target_hero_s=100.0)
    track_scenic = build_dual_track(points, seg_dists, cum_km, auto_scenic, pins, hubs, target_hero_s=None)

    return {
        "points": points,
        "osm_landmarks": osm_landmarks,
        "pins": pins,
        "hubs": hubs,
        "hub_ids": hub_ids,
        "hub_dists": hub_dists,
        "seg_dists": seg_dists,
        "cum_km": cum_km,
        "weights_reel": track_reel["hero_weights"],
        "weights_balanced": track_bal["hero_weights"],
        "weights_scenic": track_scenic["hero_weights"],
        "auto_reel": auto_reel,
        "auto_balanced": auto_bal,
        "auto_scenic": auto_scenic,
        "track_reel": track_reel,
        "track_balanced": track_bal,
        "track_scenic": track_scenic,
    }


def _build_trip_blocks(points, seg_dists, auto_flags, hub_ids=None, hubs=None):
    """Group thousands of GPS points into ~12-35 important Cities / Hubs & Inter-City Trips (hiding tiny local hops)."""
    blocks = []
    if not points:
        return blocks

    hubs = hubs or []

    def _anchor_key(idx):
        if points[idx].get("mode") == "flight":
            return ("FLIGHT", -1)
        if hubs:
            best_d = 999.0
            best_h = -1
            for h in hubs:
                d = haversine_km(points[idx]["lat"], points[idx]["lon"], h["lat"], h["lon"])
                if d < best_d:
                    best_d = d
                    best_h = h["id"]
            # Group metro vicinity (<= 18 km around a Hub) as one city anchor
            if best_d <= 18.0:
                return ("HUB", best_h)
        if points[idx].get("is_visit") or points[idx].get("dwell_min", 0.0) >= 60.0:
            lbl = simplify_place_for_ticker(points[idx].get("place", ""))
            city = lbl.split(",")[-1].strip().lower() if lbl else ""
            if city:
                return ("STOP", city)
        return ("TRAVEL", "corridor")

    def _best_block_label(i0, i1, anc):
        if anc[0] == "FLIGHT":
            p0 = simplify_place_for_ticker(points[i0].get("place", "")).split(",")[-1].strip()
            p1 = simplify_place_for_ticker(points[i1].get("place", "")).split(",")[-1].strip()
            if p0 and p1 and p0.lower() != p1.lower():
                return f"Flight: {p0} -> {p1}"
            return "Flight"
        counts = defaultdict(int)
        for k in range(i0, i1 + 1):
            lbl = simplify_place_for_ticker(points[k].get("place", ""))
            if lbl:
                part = lbl.split(",")[-1].strip() if "," in lbl else lbl
                counts[part] += 1
        top_name = max(counts.items(), key=lambda kv: kv[1])[0] if counts else "<MISSING>"
        if anc[0] == "TRAVEL":
            p0 = simplify_place_for_ticker(points[max(0, i0 - 1)].get("place", "")).split(",")[-1].strip()
            p1 = simplify_place_for_ticker(points[min(len(points) - 1, i1 + 1)].get("place", "")).split(",")[-1].strip()
            if p0 and p1 and p0.lower() != p1.lower():
                return f"Trip: {p0} -> {p1}"
            return f"Travel ({top_name})"
        return top_name

    # Smooth out tiny < 6 pt anchor glitches so transit corridors don't fragment
    anchors = [_anchor_key(i) for i in range(len(points))]
    for i in range(1, len(anchors) - 1):
        if anchors[i][0] == "TRAVEL" and anchors[i - 1][0] == "HUB" and anchors[i - 1] == anchors[i + 1]:
            anchors[i] = anchors[i - 1]

    raw_runs = []
    cur_start = 0
    cur_anc = anchors[0]
    cur_km = 0.0
    for i in range(1, len(points)):
        anc = anchors[i]
        d = seg_dists[i]
        split_needed = (anc != cur_anc)
        # Never split a HUB just by distance; only split long distant TRAVEL if moving to a genuinely far non-hub area
        if not split_needed and anc[0] == "STOP" and haversine_km(points[cur_start]["lat"], points[cur_start]["lon"], points[i]["lat"], points[i]["lon"]) >= 50.0:
            split_needed = True
        if split_needed:
            raw_runs.append((cur_start, i - 1, cur_anc, cur_km))
            cur_start = i
            cur_anc = anc
            cur_km = d
        else:
            cur_km += d
    raw_runs.append((cur_start, len(points) - 1, cur_anc, cur_km))

    # Merge short non-flight hops/corridors (< 35 km) and fold consecutive identical Hubs together
    coalesced = []
    for i0, i1, anc, km in raw_runs:
        if coalesced and anc[0] != "FLIGHT" and coalesced[-1][2][0] != "FLIGHT":
            prev_0, prev_1, prev_anc, prev_km = coalesced[-1]
            # Merge short pass-through corridor into the preceding or following Hub
            if anc[0] == "TRAVEL" and km < 35.0:
                coalesced[-1] = (prev_0, i1, prev_anc, prev_km + km)
                continue
            if anc == prev_anc:
                coalesced[-1] = (prev_0, i1, prev_anc, prev_km + km)
                continue
        coalesced.append((i0, i1, anc, km))

    # Second pass: absorb transit TRAVEL corridors < 130 km & fold adjacent fragments
    final_runs = []
    for i0, i1, anc, km in coalesced:
        if final_runs and anc[0] != "FLIGHT" and final_runs[-1][2][0] != "FLIGHT":
            prev_0, prev_1, prev_anc, prev_km = final_runs[-1]
            if (anc[0] == "TRAVEL" and km < 130.0) or km < 35.0 or anc == prev_anc:
                keep_anc = prev_anc if prev_anc[0] == "HUB" or anc[0] == "TRAVEL" else anc
                final_runs[-1] = (prev_0, i1, keep_anc, prev_km + km)
                continue
        final_runs.append((i0, i1, anc, km))

    # Merge consecutive blocks resolving to the same city label (e.g. Doha / Islamabad across sub-hubs)
    dedup_runs = []
    for i0, i1, anc, km in final_runs:
        lbl = _best_block_label(i0, i1, anc).lower()
        if dedup_runs and anc[0] != "FLIGHT" and dedup_runs[-1][2][0] != "FLIGHT":
            p0, p1, panc, pkm, plbl = dedup_runs[-1]
            if lbl == plbl and anc[0] != "TRAVEL" and panc[0] != "TRAVEL":
                dedup_runs[-1] = (p0, i1, panc if pkm >= km else anc, pkm + km, plbl)
                continue
        dedup_runs.append((i0, i1, anc, km, lbl))
    final_runs = [(a, b, c, d) for a, b, c, d, _ in dedup_runs]

    # Third pass: compact repeating/small non-flight chapters until <= 20 important blocks fit cleanly on screen
    while len(final_runs) > 20:
        best_idx = -1
        best_km = 1e18
        for idx_r in range(len(final_runs) - 1):
            a_anc = final_runs[idx_r][2]
            b_anc = final_runs[idx_r + 1][2]
            if a_anc[0] == "FLIGHT" or b_anc[0] == "FLIGHT":
                continue
            pair_km = min(final_runs[idx_r][3], final_runs[idx_r + 1][3])
            if pair_km < best_km:
                best_km = pair_km
                best_idx = idx_r
        if best_idx < 0:
            break
        a0, a1, a_anc, a_km = final_runs[best_idx]
        b0, b1, b_anc, b_km = final_runs[best_idx + 1]
        keep_anc = a_anc if a_km >= b_km else b_anc
        final_runs[best_idx:best_idx + 2] = [(a0, b1, keep_anc, a_km + b_km)]

    for i0, i1, anc, km in final_runs:
        auto_km = sum(seg_dists[k] for k in range(max(1, i0), i1 + 1) if auto_flags[k])
        if anc[0] == "FLIGHT":
            mode = "FLIGHT"
        elif auto_km > km * 0.70:
            mode = "AUTO-PLOT"
        elif auto_km > km * 0.25:
            mode = "MIXED"
        else:
            mode = "FOLLOW"
        blocks.append({
            "i0": i0,
            "i1": i1,
            "label": _best_block_label(i0, i1, anc),
            "mode": mode,
            "km": km,
        })
    return blocks


def _parse_block_selection(expr, max_n):
    """Parse '1-5', '1,2,3', '1,3-5', or 'all' into 0-based sorted valid block indices."""
    s = (expr or "").strip().lower()
    if not s or max_n <= 0:
        return []
    if s in ("all", "*"):
        return list(range(max_n))
    selected = set()
    for part in s.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            if bounds[0].isdigit() and bounds[1].isdigit():
                a, b = int(bounds[0]), int(bounds[1])
                if a > b:
                    a, b = b, a
                for v in range(max(1, a), min(max_n, b) + 1):
                    selected.add(v - 1)
        elif part.isdigit():
            v = int(part)
            if 1 <= v <= max_n:
                selected.add(v - 1)
    return sorted(selected)


def _block_override_state(points, blk):
    """Return 'AUTO-PLOT', 'FOLLOW', or 'AUTO' based on manual auto_plot_override flags in blk."""
    vals = {points[j].get("auto_plot_override") for j in range(blk["i0"], blk["i1"] + 1) if points[j].get("mode") != "flight"}
    if vals == {True}:
        return "AUTO-PLOT"
    if vals == {False}:
        return "FOLLOW"
    if True in vals or False in vals:
        return "MANUAL"
    return "AUTO"


def maybe_review_and_edit_trips(prep, year):
    ans = input("\n[Optional] Review & edit trips / missing place names / auto-plot blocks? [y/N] (default N): ").strip().lower()
    if ans != "y":
        return prep

    points = [dict(p) for p in prep["points"]]
    while True:
        blocks = _build_trip_blocks(points, prep["seg_dists"], prep["auto_reel"], prep.get("hub_ids"), prep.get("hubs"))
        tr_r = prep.get("track_reel", {})
        follow_km = tr_r.get("hero_cum_km", [0.0])[-1] if tr_r else 0.0
        total_km = prep["cum_km"][-1]
        auto_km = max(0.0, total_km - follow_km)
        est_s = max(12, int(round((tr_r.get("hero_weights", [0.0])[-1] if tr_r else 0.0) / BASE_POINTER_RATE)))

        print("\n" + "-" * 78)
        print(f"  TRIP SUMMARY ({len(blocks)} blocks from {len(points):,} GPS points)")
        print("-" * 78)
        for bi, b in enumerate(blocks, start=1):
            d0 = points[b["i0"]]["dt"].strftime("%b %d")
            d1 = points[b["i1"]]["dt"].strftime("%b %d")
            dates = d0 if d0 == d1 else f"{d0}-{d1}"
            ov = _block_override_state(points, b)
            tag = f"{b['mode']}" if ov == "AUTO" or b["mode"] == "FLIGHT" else f"{b['mode']} *"
            print(f"  [{bi:>2}] {dates:<13} | {b['label']:<26} | {b['km']:>7,.0f} km | {tag}")
        print("-" * 78)
        print(f"  Smart Reel: FOLLOW = {follow_km:,.0f} km (~{fmt_eta(est_s)})  |  AUTO-PLOT = {auto_km:,.0f} km  |  Total = {total_km:,.0f} km")
        print("  (* = manually set; without * = AUTO-decided / Mixed)")
        print("  Commands:  t <list/range>  cycle FOLLOW -> AUTO-PLOT -> MIXED(Auto)  (e.g. t1-5, t 1,2,3, t all)")
        print("             f <list/range>  force FOLLOW   |  a <list/range>  force AUTO-PLOT  |  m <list/range>  reset to MIXED(Auto)")
        print("             r <#> <Name>    rename block   |  s  save cleaned JSON         |  Enter  done, continue")
        cmd = input("  > ").strip()
        if not cmd:
            break
        if cmd.lower() == "s":
            save_dir = DATA_DIR if os.path.isdir(DATA_DIR) else BASE_DIR
            out_json = os.path.join(save_dir, "merged_timeline_clean.json")
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump({
                    "year": year,
                    "total_km": round(total_km, 2),
                    "point_count": len(points),
                    "points": [
                        {
                            "time": p["dt"].isoformat(),
                            "lat": round(p["lat"], 6),
                            "lon": round(p["lon"], 6),
                            "place": p["place"],
                            **({"mode": p["mode"]} if p.get("mode") == "flight" else {}),
                            **({"is_visit": True, "dwell_min": round(p.get("dwell_min", 0.0), 1)} if p.get("is_visit") else {}),
                            **({"auto_plot_override": p["auto_plot_override"]} if "auto_plot_override" in p else {}),
                        }
                        for p in points
                    ],
                }, f, indent=2)
            print(f"  Saved edits to: {os.path.relpath(out_json, BASE_DIR)}")
            continue

        # Parse both spaced ('t 1-5') and attached ('t1-5', 't1,2,3') single-letter commands
        cmd_ch = cmd[0].lower()
        if cmd_ch in ("t", "f", "a", "m"):
            sel_str = cmd[1:].strip()
            idxs = _parse_block_selection(sel_str, len(blocks))
            if not idxs:
                print("  No valid block numbers matched. Example: t 1-5  or  t 1,2,3  or  t all")
                continue
            editable = [i for i in idxs if blocks[i]["mode"] != "FLIGHT"]
            if not editable:
                print("  Flight blocks always use Airplane mode.")
                continue
            if cmd_ch == "f":
                target_state = "FOLLOW"
            elif cmd_ch == "a":
                target_state = "AUTO-PLOT"
            elif cmd_ch == "m":
                target_state = "AUTO"
            else:
                # 3-way cycle based on first selected block: AUTO(Mixed) -> FOLLOW -> AUTO-PLOT -> AUTO(Mixed)
                first_ov = _block_override_state(points, blocks[editable[0]])
                if first_ov == "AUTO":
                    target_state = "FOLLOW"
                elif first_ov == "FOLLOW":
                    target_state = "AUTO-PLOT"
                else:
                    target_state = "AUTO"

            for idx_b in editable:
                blk = blocks[idx_b]
                for j in range(blk["i0"], blk["i1"] + 1):
                    if target_state == "FOLLOW":
                        points[j]["auto_plot_override"] = False
                    elif target_state == "AUTO-PLOT":
                        points[j]["auto_plot_override"] = True
                    else:
                        points[j].pop("auto_plot_override", None)
            prep = prepare_timeline_render_data(points)
            points = [dict(p) for p in prep["points"]]
            label_s = "MIXED (Auto)" if target_state == "AUTO" else target_state
            print(f"  Updated {len(editable)} block(s) -> {label_s}")
            continue

        parts = cmd.split(None, 2)
        if parts[0].lower() == "r" and len(parts) == 3:
            idxs = _parse_block_selection(parts[1], len(blocks))
            if idxs:
                new_name = parts[2].strip()
                for idx_b in idxs:
                    blk = blocks[idx_b]
                    for j in range(blk["i0"], blk["i1"] + 1):
                        points[j]["place"] = new_name
                prep = prepare_timeline_render_data(points)
                points = [dict(p) for p in prep["points"]]
                print(f"  Renamed {len(idxs)} block(s) -> '{new_name}'")
            else:
                print("  Usage: r <#> <New Name> (or r 1-3 New Name)")
    return prep


def precompute_drone_camera(hero_pts, weights, hubs, z_off, start_w, main_frames, full_main_frames, outro_frames, all_clat, all_clon, outro_zoom, fps, width, height):
    """
    Precompute a zero-phase Gaussian-smoothed drone camera trajectory + screen-safe framing check
    for ALL main and outro frames BEFORE rendering Frame 0 (zero lag, zero shakiness, zero offscreen drops!).
    """
    nh = len(hero_pts)
    total_w = max(weights[-1], 1e-6)
    h_lats = np.zeros(main_frames, dtype=np.float64)
    h_lons = np.zeros(main_frames, dtype=np.float64)
    h_fly = np.zeros(main_frames, dtype=bool)
    h_hid = np.full(main_frames, -1, dtype=np.int32)
    h_idx = np.zeros(main_frames, dtype=np.int32)
    h_t = np.zeros(main_frames, dtype=np.float64)
    h_w = np.zeros(main_frames, dtype=np.float64)

    idx = 0
    for f in range(main_frames):
        tw = min(total_w, start_w + (f / max(full_main_frames - 1, 1)) * total_w)
        while idx < nh - 2 and weights[idx + 1] < tw:
            idx += 1
        sw = max(weights[idx + 1] - weights[idx], 1e-6)
        t = max(0.0, min(1.0, (tw - weights[idx]) / sw))
        dlat = hero_pts[idx]["lat"] + t * (hero_pts[idx + 1]["lat"] - hero_pts[idx]["lat"])
        dlon = hero_pts[idx]["lon"] + t * (hero_pts[idx + 1]["lon"] - hero_pts[idx]["lon"])
        fly = (hero_pts[idx].get("mode") == "flight") or (hero_pts[min(idx + 1, nh - 1)].get("mode") == "flight")
        h_lats[f] = dlat
        h_lons[f] = dlon
        h_fly[f] = fly
        h_idx[f] = idx
        h_t[f] = t
        h_w[f] = tw
        if not fly and hubs:
            bd, bh = 999.0, -1
            for h in hubs:
                dh = haversine_km(dlat, dlon, h["lat"], h["lon"])
                if dh < bd:
                    bd, bh = dh, h["id"]
            if bd <= 8.5:
                h_hid[f] = bh

    # Fill tiny < 10-frame edge blips out of a Hub lock so zoom/pan never stutters at borders
    f = 0
    while f < main_frames:
        j = f
        while j < main_frames and h_hid[j] == h_hid[f]:
            j += 1
        if h_hid[f] == -1 and f > 0 and j < main_frames and h_hid[f - 1] >= 0 and h_hid[f - 1] == h_hid[j] and (j - f) < 10:
            h_hid[f:j] = h_hid[f - 1]
        elif h_hid[f] >= 0 and (j - f) < max(12, int(0.45 * fps)):
            # Brief drive-through across a Hub (<0.45s): stay in road camera mode smoothly
            h_hid[f:j] = -1
        f = j

    tgt_lat = h_lats.copy()
    tgt_lon = h_lons.copy()
    tgt_zoom = np.full(main_frames, 9.2, dtype=np.float64)

    win_half = max(10, int(0.85 * fps))
    f = 0
    while f < main_frames:
        j = f
        hid = int(h_hid[f])
        fly = bool(h_fly[f])
        while j < main_frames and int(h_hid[j]) == hid and bool(h_fly[j]) == fly:
            j += 1
        if fly:
            sp_lat = max(float(h_lats[f:j].max() - h_lats[f:j].min()), 0.8)
            sp_lon = max(float(h_lons[f:j].max() - h_lons[f:j].min()), 0.8)
            fz = min(7.8, max(5.6, math.log2((1080.0 / 256.0) * 360.0 / (sp_lon * 2.2)), math.log2((1920.0 / 256.0) * 180.0 / (sp_lat * 2.4))))
            tgt_zoom[f:j] = min(8.2, fz + min(0.25, z_off * 0.20))
        elif hid >= 0 and hid < len(hubs):
            h = hubs[hid]
            hz = min(13.6, h["zoom"] + z_off * 0.45)
            for m in range(f, j):
                dh = haversine_km(h_lats[m], h_lons[m], h["lat"], h["lon"])
                if dh <= 1.8:
                    follow = 0.0
                else:
                    u = min(1.0, (dh - 1.8) / 4.8)
                    follow = (u * u * (3.0 - 2.0 * u)) * 0.94
                tgt_lat[m] = h["lat"] + follow * (h_lats[m] - h["lat"])
                tgt_lon[m] = h["lon"] + follow * (h_lons[m] - h["lon"])
                tgt_zoom[m] = hz
        else:
            for m in range(f, j):
                m0 = max(f, m - win_half)
                m1 = min(j, m + win_half + 1)
                sp_lat = max(float(h_lats[m0:m1].max() - h_lats[m0:m1].min()), 0.22)
                sp_lon = max(float(h_lons[m0:m1].max() - h_lons[m0:m1].min()), 0.22)
                fit_z = min(
                    10.1,
                    max(
                        8.3,
                        math.log2((1080.0 / 256.0) * 360.0 / (sp_lon * 2.35)),
                        math.log2((1920.0 / 256.0) * 180.0 / (sp_lat * 2.55)),
                    ),
                )
                tgt_zoom[m] = fit_z + z_off * 0.28
        f = j

    # Zero-phase Gaussian drone camera smoothing (0.50s pan follows short excursions like Askari 11 / Airport!)
    cam_zoom = _gaussian_smooth_1d(tgt_zoom, 1.15 * fps)
    cam_lat = _gaussian_smooth_1d(tgt_lat, 0.50 * fps)
    cam_lon = _gaussian_smooth_1d(tgt_lon, 0.50 * fps)

    # Opening crisp zoomed-in reveal (capped at 14.1 so Sentinel-2 tiles stay sharp) & Ending arrival
    in_dur = min(main_frames // 3, int(2.6 * fps))
    if in_dur >= 6:
        for m in range(in_dur):
            u = m / max(in_dur - 1, 1)
            w_in = 1.0 - (u * u * (3.0 - 2.0 * u))
            cam_zoom[m] = min(14.1, cam_zoom[m] + 0.95 * w_in)
            cam_lat[m] = cam_lat[m] + (h_lats[0] - cam_lat[m]) * (0.95 * w_in)
            cam_lon[m] = cam_lon[m] + (h_lons[0] - cam_lon[m]) * (0.95 * w_in)

    out_dur = min(main_frames // 3, int(2.2 * fps))
    if out_dur >= 6:
        start_end = main_frames - out_dur
        for k_e in range(out_dur):
            m = start_end + k_e
            u = k_e / max(out_dur - 1, 1)
            w_out = u * u * (3.0 - 2.0 * u)
            cam_zoom[m] = min(13.9, cam_zoom[m] + 0.75 * w_out)
            cam_lat[m] = cam_lat[m] + (h_lats[-1] - cam_lat[m]) * (0.88 * w_out)
            cam_lon[m] = cam_lon[m] + (h_lons[-1] - cam_lon[m]) * (0.88 * w_out)

    # Guarantee 0 offscreen frames: gently pull camera if hero drifts near safe HUD margin, then polish
    nudged = False
    for m in range(main_frames):
        z = cam_zoom[m]
        cx, cy = latlon_to_world(cam_lat[m], cam_lon[m], z)
        dx, dy = latlon_to_world(h_lats[m], h_lons[m], z)
        ox = dx - cx + width * 0.5
        oy = dy - cy + height * 0.5
        x_lim = width * 0.34
        y_top, y_bot = height * 0.27, height * 0.76
        err_x = 0.0
        err_y = 0.0
        if ox < width * 0.5 - x_lim:
            err_x = ox - (width * 0.5 - x_lim)
        elif ox > width * 0.5 + x_lim:
            err_x = ox - (width * 0.5 + x_lim)
        if oy < y_top:
            err_y = oy - y_top
        elif oy > y_bot:
            err_y = oy - y_bot
        if err_x != 0.0 or err_y != 0.0:
            nudged = True
            # Convert world pixel error back into deg pull cleanly
            n_w = 256.0 * (2.0 ** z)
            cam_lon[m] += (err_x / n_w) * 360.0
            lat_rad = math.radians(max(-85.0, min(85.0, cam_lat[m])))
            deg_per_px_lat = (360.0 / n_w) * math.cos(lat_rad)
            cam_lat[m] -= err_y * deg_per_px_lat
    if nudged:
        cam_lat = _gaussian_smooth_1d(cam_lat, 0.35 * fps)
        cam_lon = _gaussian_smooth_1d(cam_lon, 0.35 * fps)

    # Smooth smoothed heading from symmetric multi-frame tangent (eliminates jittery car wobble!)
    s_lat = _gaussian_smooth_1d(h_lats, 0.22 * fps)
    s_lon = _gaussian_smooth_1d(h_lons, 0.22 * fps)
    headings = np.zeros(main_frames, dtype=np.float64)
    last_h = 0.0
    if nh > 1:
        last_h = bearing_deg(hero_pts[0]["lat"], hero_pts[0]["lon"], hero_pts[1]["lat"], hero_pts[1]["lon"])
    for m in range(main_frames):
        m0 = max(0, m - 2)
        m1 = min(main_frames - 1, m + 2)
        if haversine_km(s_lat[m0], s_lon[m0], s_lat[m1], s_lon[m1]) > 0.004:
            last_h = bearing_deg(s_lat[m0], s_lon[m0], s_lat[m1], s_lon[m1])
        headings[m] = last_h

    # Append smooth Outro camera sequence seamlessly from main_frames[-1]
    out_lats = np.zeros(outro_frames, dtype=np.float64)
    out_lons = np.zeros(outro_frames, dtype=np.float64)
    out_zoom = np.zeros(outro_frames, dtype=np.float64)
    c0_lat, c0_lon, c0_z = cam_lat[-1], cam_lon[-1], cam_zoom[-1]
    for k in range(outro_frames):
        ot = k / max(outro_frames - 1, 1)
        ease_z = 1.0 - (1.0 - ot) ** 3
        ease_p = ot * ot * (3.0 - 2.0 * ot)
        out_zoom[k] = c0_z + (outro_zoom - c0_z) * ease_z
        out_lats[k] = c0_lat + (all_clat - c0_lat) * ease_p
        out_lons[k] = c0_lon + (all_clon - c0_lon) * ease_p

    return {
        "cam_lat": cam_lat,
        "cam_lon": cam_lon,
        "cam_zoom": cam_zoom,
        "out_lat": out_lats,
        "out_lon": out_lons,
        "out_zoom": out_zoom,
        "dot_lat": h_lats,
        "dot_lon": h_lons,
        "is_fly": h_fly,
        "h_idx": h_idx,
        "h_t": h_t,
        "h_w": h_w,
        "headings": headings,
    }


def render_video(points, year, cfg, prep=None, progress_cb=None):
    W, H, FPS = cfg["width"], cfg["height"], cfg["fps"]
    S = W / 1080.0
    intro_frames = int(round(cfg.get("intro_sec", 0.0) * FPS))
    full_main_frames = int(round(cfg.get("full_main_sec", cfg["main_sec"]) * FPS))
    main_frames = int(round(cfg["main_sec"] * FPS))
    outro_frames = int(round(cfg["outro_sec"] * FPS))
    total_frames = intro_frames + main_frames + outro_frames

    session = requests.Session()
    session.headers.update({"User-Agent": "TimelineVideoRenderer/6.0"})

    if prep is None:
        prep = prepare_timeline_render_data(points)
    all_points = prep["points"]
    pins = prep["pins"]
    osm_landmarks = prep["osm_landmarks"] if cfg["show_labels"] else []
    hubs = prep.get("hubs", [])
    wm = cfg.get("weight_mode", "reel")
    track = prep.get("track_scenic") if wm == "scenic" else (prep.get("track_balanced") if wm == "balanced" else prep.get("track_reel"))
    if track is None:
        prep = prepare_timeline_render_data(all_points)
        all_points = prep["points"]
        track = prep.get("track_scenic") if wm == "scenic" else (prep.get("track_balanced") if wm == "balanced" else prep.get("track_reel"))

    hero_pts = track["hero_pts"]
    h_cum_km = track["hero_cum_km"]
    weights = track["hero_weights"]
    bg_loops = track["bg_loops"]
    pin_hit_w = track["pin_hit_w"]
    total_km = track["total_km"]
    total_w = max(weights[-1], 1e-6)
    z_off = cfg.get("zoom_offset", 1.15)

    # Precompute Web Mercator world coords at zoom 0 for Hero points
    lats_arr = np.clip(np.array([p["lat"] for p in hero_pts], dtype=np.float64), -85.0511, 85.0511)
    lons_arr = np.array([p["lon"] for p in hero_pts], dtype=np.float64)
    wx0_arr = (lons_arr + 180.0) / 360.0 * 256.0
    lat_r = np.radians(lats_arr)
    wy0_arr = (1.0 - np.log(np.tan(lat_r) + 1.0 / np.cos(lat_r)) / math.pi) / 2.0 * 256.0
    months_arr = np.array([p["dt"].month - 1 for p in hero_pts], dtype=np.int32)
    is_flight_arr = np.array([p.get("mode") == "flight" for p in hero_pts], dtype=bool)

    active_months = sorted({p["dt"].month for p in all_points})
    unique_places = sorted({
        p["place"] for p in all_points
        if p.get("place") and not any(rw in p["place"].lower() for rw in ROAD_KEYWORDS)
    })

    start_p = all_points[0]
    farthest_p = max(all_points, key=lambda p: haversine_km(start_p["lat"], start_p["lon"], p["lat"], p["lon"]))
    max_reach_km = haversine_km(start_p["lat"], start_p["lon"], farthest_p["lat"], farthest_p["lon"])
    farthest_raw_name = simplify_place_for_ticker(farthest_p.get("place", ""))
    if not farthest_raw_name:
        near_named = [p for p in all_points if p.get("place") and not any(rw in p["place"].lower() for rw in ROAD_KEYWORDS)]
        if near_named:
            best_np = min(near_named, key=lambda p: haversine_km(farthest_p["lat"], farthest_p["lon"], p["lat"], p["lon"]))
            if haversine_km(farthest_p["lat"], farthest_p["lon"], best_np["lat"], best_np["lon"]) <= 35.0:
                farthest_raw_name = simplify_place_for_ticker(best_np["place"])
        if not farthest_raw_name and osm_landmarks:
            best_lm = min(osm_landmarks, key=lambda lm: haversine_km(farthest_p["lat"], farthest_p["lon"], lm["lat"], lm["lon"]))
            if haversine_km(farthest_p["lat"], farthest_p["lon"], best_lm["lat"], best_lm["lon"]) <= 50.0:
                farthest_raw_name = best_lm["name"]
    farthest_label = farthest_raw_name or f"{int(round(max_reach_km)):,} KM AWAY"

    lats = [p["lat"] for p in all_points]
    lons = [p["lon"] for p in all_points]
    all_clat = (min(lats) + max(lats)) / 2.0
    all_clon = (min(lons) + max(lons)) / 2.0
    outro_zoom = min(
        12.0,
        max(
            4.5,
            math.log2(360.0 / (max(max(lons) - min(lons), 0.05) * 1.55)),
            math.log2(180.0 / (max(max(lats) - min(lats), 0.05) * 1.55)) - 0.3,
        ),
    )

    start_w = 0.0
    start_idx = 0
    if cfg.get("test_mode"):
        start_w, start_idx = find_best_window(hero_pts, weights, h_cum_km, pin_hit_w, full_main_frames, main_frames, bg_loops=bg_loops)
        end_w = min(total_w, start_w + (main_frames / max(full_main_frames, 1)) * total_w)
        end_idx = min(int(np.searchsorted(weights, end_w, side="right")), len(hero_pts) - 1)
        bg_in_win_km = sum(lp["km"] for lp in bg_loops if start_w <= lp["reveal_w"] <= end_w)
        span_km = (h_cum_km[end_idx] - h_cum_km[start_idx]) + bg_in_win_km
        print(
            f"\n  Selected best 20s highlight: "
            f"{hero_pts[start_idx]['dt'].strftime('%b %d')} - {hero_pts[end_idx]['dt'].strftime('%b %d')} "
            f"({int(round(span_km)):,} km at exact full-video speed)"
        )

    cam_track = precompute_drone_camera(
        hero_pts, weights, hubs, z_off, start_w, main_frames, full_main_frames, outro_frames,
        all_clat, all_clon, outro_zoom, FPS, W, H
    )

    total_sec = total_frames / FPS
    print(f"\n[Step 3/4] Rendering {total_frames:,} frames ({total_sec:.1f}s @ {W}x{H})...")

    font_km = load_font(86 * S, bold=True)
    font_date = load_font(33 * S, bold=True)
    font_month = load_font(23 * S, bold=True)
    font_place = load_font(42 * S, bold=True)
    font_pin = load_font(24 * S, bold=True)
    font_osm_city = load_font(32 * S, bold=True)
    font_osm_sub = load_font(19 * S, bold=False)
    font_tag = load_font(34 * S, bold=True)
    font_intro_yr = load_font(96 * S, bold=True)
    font_intro_title = load_font(44 * S, bold=True)
    font_eyebrow = load_font(28 * S, bold=True)
    font_stat_lbl = load_font(24 * S, bold=False)
    font_stat_val = load_font(42 * S, bold=True)
    font_credit = load_font(17 * S, bold=False)

    sfx_wav_path = None
    if cfg.get("use_sfx"):
        ping_times = precompute_exact_pin_arrival_times(
            pin_hit_w, total_w, start_w, intro_frames, main_frames, full_main_frames, FPS
        )
        sfx_wav_path = os.path.join(BASE_DIR, "_temp_sfx.wav")
        synthesize_sfx_wav(
            sfx_wav_path,
            total_sec=total_sec,
            intro_sec=intro_frames / FPS,
            outro_start_sec=(intro_frames + main_frames) / FPS,
            ping_times=ping_times,
        )

    ffmpeg_exe = find_ffmpeg()
    enc_name, v_args = probe_h264_encoder(ffmpeg_exe, quick_draft=cfg.get("quick_draft"))
    print(f"  Video Encoder: {enc_name}")
    ffmpeg_cmd = [
        ffmpeg_exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
    ]
    fade_out = max(0.5, total_sec - 2.5)
    if cfg["music_file"] and sfx_wav_path:
        ffmpeg_cmd += [
            "-stream_loop", "-1", "-i", cfg["music_file"],
            "-i", sfx_wav_path,
            "-filter_complex",
            f"[1:a]volume=0.72,afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out:.2f}:d=2.5[m];"
            f"[2:a]volume=1.35[s];[m][s]amix=inputs=2:duration=shortest:normalize=0[aout]",
            "-map", "0:v", "-map", "[aout]",
            *v_args,
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", cfg["out_path"],
        ]
    elif cfg["music_file"]:
        ffmpeg_cmd += [
            "-stream_loop", "-1", "-i", cfg["music_file"],
            *v_args,
            "-c:a", "aac", "-b:a", "192k",
            "-af", f"afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out:.2f}:d=2.5",
            "-shortest", cfg["out_path"],
        ]
    elif sfx_wav_path:
        ffmpeg_cmd += [
            "-i", sfx_wav_path,
            *v_args,
            "-c:a", "aac", "-b:a", "192k",
            "-af", "volume=1.35",
            "-shortest", cfg["out_path"],
        ]
    else:
        ffmpeg_cmd += [
            *v_args,
            cfg["out_path"],
        ]

    ffmpeg_log_path = os.path.join(BASE_DIR, "_temp_ffmpeg.log")
    ffmpeg_log_f = open(ffmpeg_log_path, "wb")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=ffmpeg_log_f)

    cached_bg_key = None
    cached_bg_arr = None
    car_sprite_np = np.asarray(make_car_sprite(int(round(44 * S))), dtype=np.uint8)
    plane_sprite_np = np.asarray(make_airplane_sprite(int(round(58 * S))), dtype=np.uint8)

    top_h = int(H * 0.24)
    bot_h = int(H * 0.24)
    top_vig_mul = np.clip(1.0 - np.linspace(185.0 / 255.0, 0.0, top_h, dtype=np.float32), 0.0, 1.0)[:, None, None]
    bot_vig_mul = np.clip(1.0 - np.linspace(0.0, 200.0 / 255.0, bot_h, dtype=np.float32), 0.0, 1.0)[:, None, None]
    top_vig_q = (top_vig_mul * 256.0).astype(np.uint16)
    bot_vig_q = (bot_vig_mul * 256.0).astype(np.uint16)

    credit_sprite = render_text_sprite(EOX_CREDIT, font_credit, fill=(205, 205, 205, 175), shadow_alpha=150, stroke=1, pad=4)

    month_strips = {}
    m_spacing = int(78 * S)
    m_strip_h = int(48 * S)
    m_start_x = (W - (len(active_months) - 1) * m_spacing) // 2
    for active_m in list(active_months) + [None]:
        ms_img = Image.new("RGBA", (W, m_strip_h), (0, 0, 0, 0))
        mdraw = ImageDraw.Draw(ms_img)
        for mi, m_num in enumerate(active_months):
            mx = m_start_x + mi * m_spacing
            is_cur = (m_num == active_m)
            col = (*MONTH_COLORS[m_num - 1], 255) if is_cur else (180, 190, 205, 125)
            txt = MONTH_ABBR[m_num - 1]
            tb = mdraw.textbbox((0, 0), txt, font=font_month)
            tw = tb[2] - tb[0]
            mdraw.text((mx - tw // 2, 2), txt, font=font_month, fill=col, stroke_width=1, stroke_fill=(0, 0, 0, 145))
            if is_cur:
                mdraw.rounded_rectangle((mx - tw // 2, int(30 * S), mx + tw // 2, int(34 * S)), radius=2, fill=col)
        month_strips[active_m] = np.asarray(ms_img, dtype=np.uint8)

    pin_sprites = {}
    for pl_key, info in pins.items():
        spr = render_text_sprite(info["label"], font_pin, fill=(255, 255, 255, 250), shadow_alpha=215, stroke=max(2, int(2.5 * S)), pad=6)
        if spr is not None:
            pin_sprites[pl_key] = spr

    osm_sprites = []
    for lm in osm_landmarks:
        tier = lm["tier"]
        fnt = font_osm_city if tier == 1 else font_osm_sub
        lbl = lm["name"].upper() if tier == 1 else lm["name"]
        col = (245, 250, 255, 245) if tier == 1 else (200, 215, 230, 180)
        st = max(2, int(3.0 * S)) if tier == 1 else max(1, int(2 * S))
        spr = render_text_sprite(lbl, fnt, fill=col, shadow_alpha=215 if tier == 1 else 175, stroke=st, pad=6)
        if spr is not None:
            osm_sprites.append((lm, spr))

    date_cache = {}
    place_cache = {}
    km_cache = {}

    # Precompute contiguous Hero polyline style runs cycling smoothly along route distance (not months!)
    hero_total_km_span = max(h_cum_km[-1], 1.0)
    color_buckets = np.array([int((h_cum_km[k] / max(60.0, hero_total_km_span / 16.0)) * 2.0) for k in range(len(hero_pts))], dtype=np.int32)
    hero_runs = []
    ri = 1
    while ri < len(hero_pts):
        cb_i = int(color_buckets[ri])
        fl_i = bool(is_flight_arr[ri])
        rj = ri
        while rj < len(hero_pts) and int(color_buckets[rj]) == cb_i and bool(is_flight_arr[rj]) == fl_i:
            rj += 1
        col_i = neon_color_at(h_cum_km[ri] / max(360.0, hero_total_km_span * 0.85))
        hero_runs.append((ri - 1, rj, col_i, fl_i))
        ri = rj

    # Pre-warm initial & Hub tiles cleanly in parallel
    init_clat = float(cam_track["cam_lat"][0])
    init_clon = float(cam_track["cam_lon"][0])
    init_czoom = float(cam_track["cam_zoom"][0])
    try:
        warm_coords = [(init_clat, init_clon, init_czoom)] + [(h["lat"], h["lon"], h["zoom"]) for h in hubs[:4]]
        warm_tasks = set()
        for wlat, wlon, wz in warm_coords:
            zi = max(3, min(14, int(round(wz))))
            wcx, wcy = latlon_to_world(wlat, wlon, zi)
            tx0, tx1 = int(math.floor((wcx - W * 0.6) / 256)), int(math.floor((wcx + W * 0.6) / 256))
            ty0, ty1 = int(math.floor((wcy - H * 0.6) / 256)), int(math.floor((wcy + H * 0.6) / 256))
            for tx in range(tx0, tx1 + 1):
                for ty in range(ty0, ty1 + 1):
                    warm_tasks.add((zi, tx, ty))
        def _warm_hub_tile(zxy):
            s_loc = requests.Session()
            s_loc.headers.update({"User-Agent": "TimelineVideoRenderer/6.0"})
            fetch_composite_tile(zxy[0], zxy[1], zxy[2], s_loc, cfg["show_labels"])
        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(_warm_hub_tile, warm_tasks))
    except Exception:
        pass

    trail = []
    pin_arrival_frame = {}
    disp_place = simplify_place_for_ticker(hero_pts[start_idx].get("place", ""))
    next_place = ""
    place_last_change_f = -999
    place_trans_prog = 1.0
    place_trans_step = 1.0 / max(1, int(0.45 * FPS))
    min_place_hold_frames = int(0.85 * FPS)

    t0 = time.time()
    first_map_rgb = Image.fromarray(render_map_bg(init_clat, init_clon, init_czoom, W, H, session, cfg["show_labels"])) if intro_frames > 0 else None

    for g_f in range(total_frames):
        if g_f < intro_frames:
            intro_rgb = render_intro_frame(
                g_f, intro_frames, W, H, S, year, cfg["tagline"], first_map_rgb, font_intro_yr, font_intro_title, font_eyebrow
            )
            proc.stdin.write(intro_rgb.tobytes())
            if g_f % 5 == 0 or g_f == total_frames - 1:
                print_progress(g_f + 1, total_frames, t0, prefix="Rendering ")
                if progress_cb is not None:
                    progress_cb(g_f + 1, total_frames, t0)
            continue

        f = g_f - intro_frames

        if f < main_frames:
            cam_lat = float(cam_track["cam_lat"][f])
            cam_lon = float(cam_track["cam_lon"][f])
            cam_zoom = float(cam_track["cam_zoom"][f])
            dot_lat = float(cam_track["dot_lat"][f])
            dot_lon = float(cam_track["dot_lon"][f])
            heading_deg = float(cam_track["headings"][f])
            is_flying_now = bool(cam_track["is_fly"][f])
            idx = int(cam_track["h_idx"][f])
            t = float(cam_track["h_t"][f])
            cur_w = float(cam_track["h_w"][f])
            drawn_upto = idx

            cur_ts = hero_pts[idx]["ts"] + t * (hero_pts[idx + 1]["ts"] - hero_pts[idx]["ts"])
            cur_dt = datetime.fromtimestamp(cur_ts, tz=hero_pts[idx]["dt"].tzinfo)
            cur_place = simplify_place_for_ticker(hero_pts[idx].get("place", ""))

            hero_km_now = h_cum_km[idx] + t * (h_cum_km[idx + 1] - h_cum_km[idx])
            bg_km_now = 0.0
            for lp in bg_loops:
                if cur_w > lp["reveal_w"]:
                    lp_p = min(1.0, (cur_w - lp["reveal_w"]) / lp["reveal_dur"])
                    bg_km_now += lp["km"] * lp_p
            cur_km = hero_km_now + bg_km_now

            # Debounced place transition
            if cur_place and cur_place != disp_place and place_trans_prog >= 1.0 and (f - place_last_change_f) >= min_place_hold_frames:
                next_place = cur_place
                place_trans_prog = 0.0
                place_last_change_f = f
            if place_trans_prog < 1.0:
                place_trans_prog = min(1.0, place_trans_prog + place_trans_step)
                if place_trans_prog >= 0.45 and next_place:
                    disp_place = next_place
                    next_place = ""
        else:
            of = f - main_frames
            cam_lat = float(cam_track["out_lat"][of])
            cam_lon = float(cam_track["out_lon"][of])
            cam_zoom = float(cam_track["out_zoom"][of])
            dot_lat, dot_lon = hero_pts[-1]["lat"], hero_pts[-1]["lon"]
            heading_deg = float(cam_track["headings"][-1]) if main_frames > 0 else 0.0
            is_flying_now = False
            cur_w = total_w + 999.0
            cur_km = total_km
            cur_dt = all_points[-1]["dt"]
            drawn_upto = len(hero_pts) - 1

        trail.append((dot_lat, dot_lon))
        if len(trail) > 18:
            trail.pop(0)

        bg_key = (round(cam_lat, 5), round(cam_lon, 5), round(cam_zoom, 4))
        if bg_key != cached_bg_key or cached_bg_arr is None:
            cached_bg_arr = render_map_bg(cam_lat, cam_lon, cam_zoom, W, H, session, cfg["show_labels"])
            cached_bg_key = bg_key
        frame = cached_bg_arr.copy()

        cx, cy = latlon_to_world(cam_lat, cam_lon, cam_zoom)
        z_scale = 2.0 ** cam_zoom

        def to_px(lat, lon):
            wx, wy = latlon_to_world(lat, lon, cam_zoom)
            return (wx - cx + W * 0.5, wy - cy + H * 0.5)

        w_halo_q = max(2, int(round(4.4 * S)))
        w_mid = max(2, int(round(3.0 * S)))
        w_hot = max(1, int(round(1.4 * S)))
        w_auto = max(1, int(round(1.4 * S)))

        W_q, H_q = max(64, W // 4), max(64, H // 4)
        halo_q = np.zeros((H_q, W_q, 3), dtype=np.uint8)

        # --- PASS 1: VERY SUBTLE BACKGROUND AUTO-PLOT BLOOMS (never moves car or camera!) ---
        auto_buf = None
        bloom_tips = []
        for lp in bg_loops:
            if cur_w < lp["reveal_w"]:
                break
            prog = min(1.0, (cur_w - lp["reveal_w"]) / lp["reveal_dur"])
            ease_p = prog if prog >= 1.0 else (prog * prog * (3.0 - 2.0 * prog))
            px_l = lp["wx0"] * z_scale - cx + W * 0.5
            py_l = lp["wy0"] * z_scale - cy + H * 0.5
            k_end = len(px_l) if prog >= 1.0 else max(2, int(round(2 + (len(px_l) - 2) * ease_p)))
            pts_l = np.column_stack((np.rint(px_l[:k_end]), np.rint(py_l[:k_end]))).astype(np.int32)
            if pts_l[:, 0].max() < -60 or pts_l[:, 0].min() > W + 60 or pts_l[:, 1].max() < -60 or pts_l[:, 1].min() > H + 60:
                continue
            if auto_buf is None:
                auto_buf = frame.copy()
            col = neon_color_at((lp["reveal_w"] / max(total_w, 1e-6)) * 1.15)
            is_blooming = (prog < 1.0) and (f < main_frames)
            h_gain = 0.14 if is_blooming else 0.07
            h_col = (int(col[0] * h_gain), int(col[1] * h_gain), int(col[2] * h_gain))
            pts_lq = np.column_stack((np.rint(px_l[:k_end] * 0.25), np.rint(py_l[:k_end] * 0.25))).astype(np.int32)
            cv2.polylines(halo_q, [pts_lq], False, h_col, max(1, w_halo_q - 1), cv2.LINE_AA)
            muted = (int(col[0] * 0.80), int(col[1] * 0.80), int(col[2] * 0.80))
            b_col = (min(255, muted[0] + 45), min(255, muted[1] + 45), min(255, muted[2] + 45)) if is_blooming else muted
            cv2.polylines(auto_buf, [pts_l], False, b_col, w_auto, cv2.LINE_AA)
            if is_blooming:
                bloom_tips.append((int(pts_l[-1, 0]), int(pts_l[-1, 1]), b_col))

        if auto_buf is not None:
            cv2.addWeighted(frame, 0.70, auto_buf, 0.30, 0, dst=frame)
        for tx_b, ty_b, tip_col in bloom_tips:
            if 0 <= tx_b < W and 0 <= ty_b < H:
                cv2.circle(frame, (tx_b, ty_b), max(2, int(round(2.4 * S))), tip_col, -1, cv2.LINE_AA)

        # --- PASS 2: HERO TRACK (sleek thin neon Car & Airplane routes) ---
        n_drawn = drawn_upto + 1
        px_arr = wx0_arr[:n_drawn] * z_scale - cx + W * 0.5
        py_arr = wy0_arr[:n_drawn] * z_scale - cy + H * 0.5
        pts_int = np.column_stack((np.rint(px_arr), np.rint(py_arr))).astype(np.int32)
        pts_q = np.column_stack((np.rint(px_arr * 0.25), np.rint(py_arr * 0.25))).astype(np.int32)

        for r0, r1, run_col, fl_i in hero_runs:
            if r0 >= n_drawn - 1:
                break
            e_idx = min(r1 + 1, n_drawn)
            if e_idx - r0 < 2:
                continue
            seg_pts = pts_int[r0:e_idx]
            if seg_pts[:, 0].max() < -60 or seg_pts[:, 0].min() > W + 60 or seg_pts[:, 1].max() < -60 or seg_pts[:, 1].min() > H + 60:
                continue
            col = (140, 235, 255) if fl_i else run_col
            recent = (f >= main_frames) or ((drawn_upto - e_idx) < 160)
            if fl_i:
                h_gain = 0.62 if recent else 0.28
                h_col = (int(col[0] * h_gain), int(col[1] * h_gain), int(col[2] * h_gain))
                cv2.polylines(halo_q, [pts_q[r0:e_idx]], False, h_col, w_halo_q, cv2.LINE_AA)
                f_col = (220, 248, 255) if recent else (130, 185, 205)
                fw = max(2, int(round(3.2 * S)))
                for k_f in range(0, len(seg_pts) - 1, 2):
                    cv2.line(frame, tuple(seg_pts[k_f]), tuple(seg_pts[k_f + 1]), f_col, fw, cv2.LINE_AA)
            else:
                h_gain = 0.72 if recent else 0.32
                h_col = (int(col[0] * h_gain), int(col[1] * h_gain), int(col[2] * h_gain))
                cv2.polylines(halo_q, [pts_q[r0:e_idx]], False, h_col, w_halo_q, cv2.LINE_AA)
                b_col = col if recent else (int(col[0] * 0.72), int(col[1] * 0.72), int(col[2] * 0.72))
                cv2.polylines(frame, [seg_pts], False, b_col, w_mid, cv2.LINE_AA)
                if recent and (f >= main_frames or (drawn_upto - e_idx) < 90):
                    hot_col = (min(255, col[0] + 135), min(255, col[1] + 135), min(255, col[2] + 135))
                    cv2.polylines(frame, [seg_pts[-min(len(seg_pts), 90):]], False, hot_col, w_hot, cv2.LINE_AA)

        if f < main_frames:
            sx, sy = int(round(px_arr[drawn_upto])), int(round(py_arr[drawn_upto]))
            dx, dy = to_px(dot_lat, dot_lon)
            dx_i, dy_i = int(round(dx)), int(round(dy))
            col = neon_color_at(hero_km_now / max(360.0, hero_total_km_span * 0.85))
            cv2.line(halo_q, (int(round(sx * 0.25)), int(round(sy * 0.25))), (int(round(dx * 0.25)), int(round(dy * 0.25))), (int(col[0] * 0.80), int(col[1] * 0.80), int(col[2] * 0.80)), w_halo_q + 1, cv2.LINE_AA)
            cv2.line(frame, (sx, sy), (dx_i, dy_i), col, w_mid + 1, cv2.LINE_AA)
            cv2.line(frame, (sx, sy), (dx_i, dy_i), (255, 255, 255), w_hot, cv2.LINE_AA)
        else:
            dx, dy = to_px(dot_lat, dot_lon)

        halo_q = cv2.GaussianBlur(halo_q, (0, 0), max(1.2, 2.5 * S))
        halo_up = cv2.resize(halo_q, (W, H), interpolation=cv2.INTER_LINEAR)
        cv2.add(frame, halo_up, dst=frame)

        # --- LAYER: VISITED PINS + NEARBY OSM CITIES/LANDMARKS ---
        placed_boxes = []
        drawn_pin_names = set()
        drawn_pin_pts = []
        is_outro = (f >= main_frames)
        min_outro_pin_sep = 46.0 * S
        bot_lbl_limit = H - (375.0 if is_outro else 255.0) * S

        for pl_key, info in pins.items():
            pw_hit = pin_hit_w.get(pl_key, 1e18)
            if cur_w >= pw_hit:
                if pl_key not in pin_arrival_frame:
                    pin_arrival_frame[pl_key] = f
                px, py = to_px(info["lat"], info["lon"])
                if 35 * S < px < W - 35 * S and 255 * S < py < H - 255 * S:
                    px_i, py_i = int(round(px)), int(round(py))
                    elapsed_f = f - pin_arrival_frame[pl_key]

                    burst_len = int(1.5 * FPS)
                    if elapsed_f < burst_len:
                        prog = elapsed_f / burst_len
                        ease_r = 1 - (1 - prog) ** 2.4
                        rr = max(2, int(round((8 + 74 * ease_r) * S)))
                        w_r = max(2, int(round(3 * S)))
                        ra = (1.0 - prog) ** 1.4
                        rc = (int(255 * ra + frame[min(H-1,max(0,py_i)), min(W-1,max(0,px_i)), 0] * (1-ra)),
                              int(232 * ra + frame[min(H-1,max(0,py_i)), min(W-1,max(0,px_i)), 1] * (1-ra)),
                              int(130 * ra + frame[min(H-1,max(0,py_i)), min(W-1,max(0,px_i)), 2] * (1-ra)))
                        cv2.circle(frame, (px_i, py_i), rr, rc, w_r, cv2.LINE_AA)

                    cycle_len = int(3.6 * FPS)
                    c_prog = (elapsed_f % cycle_len) / int(1.6 * FPS)
                    if c_prog < 1.0:
                        rr2 = max(2, int(round((8 + 44 * (1 - (1 - c_prog) ** 2)) * S)))
                        ra2 = 0.55 * ((1.0 - c_prog) ** 1.5)
                        rc2 = (int(255 * ra2 + frame[min(H-1,max(0,py_i)), min(W-1,max(0,px_i)), 0] * (1-ra2)),
                               int(255 * ra2 + frame[min(H-1,max(0,py_i)), min(W-1,max(0,px_i)), 1] * (1-ra2)),
                               int(255 * ra2 + frame[min(H-1,max(0,py_i)), min(W-1,max(0,px_i)), 2] * (1-ra2)))
                        cv2.circle(frame, (px_i, py_i), rr2, rc2, max(1, int(round(2 * S))), cv2.LINE_AA)

                    cr = max(3, int(round(6 * S)))
                    cv2.circle(frame, (px_i, py_i), cr + max(1, int(round(1.5 * S))), (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (px_i, py_i), cr, (255, 224, 102), -1, cv2.LINE_AA)

                    if py > bot_lbl_limit:
                        continue
                    if is_outro and any(math.hypot(px - op[0], py - op[1]) < min_outro_pin_sep for op in drawn_pin_pts):
                        continue
                    drawn_pin_pts.append((px, py))

                    spr = pin_sprites.get(pl_key)
                    if spr is not None:
                        sh, sw = spr.shape[:2]
                        for tx, ty in [
                            (px + 10 * S, py - sh * 0.5),
                            (px - 10 * S - sw, py - sh * 0.5),
                            (px - sw * 0.5, py - 10 * S - sh),
                            (px - sw * 0.5, py + 8 * S),
                        ]:
                            if tx < 14 * S or tx + sw > W - 14 * S or ty + sh > bot_lbl_limit:
                                continue
                            tb = (tx, ty, tx + sw, ty + sh)
                            if not any(boxes_overlap(tb, b, pad=int(4 * S)) for b in placed_boxes):
                                alpha_blend_roi(frame, spr, tx, ty)
                                placed_boxes.append(tb)
                                drawn_pin_names.add(info["label"].strip().lower())
                                break

        if osm_sprites:
            osm_drawn = 0
            for lm, spr in osm_sprites:
                if lm["name"].strip().lower() in drawn_pin_names:
                    continue
                tier = lm["tier"]
                if tier == 2 and cam_zoom < 7.8:
                    continue
                if tier == 3 and cam_zoom < 11.2:
                    continue
                px, py = to_px(lm["lat"], lm["lon"])
                if not (40 * S < px < W - 40 * S and 255 * S < py < bot_lbl_limit):
                    continue
                sh, sw = spr.shape[:2]
                placed_lm = False
                for ox, oy in [
                    (px - sw * 0.5, py - 6 * S - sh),
                    (px - sw * 0.5, py + 6 * S),
                    (px + 8 * S, py - sh * 0.5),
                ]:
                    if ox < 14 * S or ox + sw > W - 14 * S or oy + sh > bot_lbl_limit:
                        continue
                    tb = (ox, oy, ox + sw, oy + sh)
                    if not any(boxes_overlap(tb, b, pad=int(4 * S)) for b in placed_boxes):
                        dot_r = max(2, int(round((3.5 if tier == 1 else 2.5) * S)))
                        cv2.circle(frame, (int(round(px)), int(round(py))), dot_r + 1, (20, 24, 30), -1, cv2.LINE_AA)
                        cv2.circle(frame, (int(round(px)), int(round(py))), dot_r, (215, 232, 250), -1, cv2.LINE_AA)
                        alpha_blend_roi(frame, spr, ox, oy)
                        placed_boxes.append(tb)
                        placed_lm = True
                        break
                if placed_lm:
                    osm_drawn += 1
                    if osm_drawn >= 16:
                        break

        # Hero comet trail + Car / Airplane sprite (always smooth, never enters AUTO-PLOT loops!)
        if f < main_frames and len(trail) > 1:
            for ti, (tlat, tlon) in enumerate(trail[:-1]):
                tx, ty = to_px(tlat, tlon)
                frac = (ti + 1) / len(trail)
                rad = max(2, int(round((1.5 + 4.5 * frac) * S)))
                w_val = int(150 + 105 * (frac ** 2))
                cv2.circle(frame, (int(round(tx)), int(round(ty))), rad, (w_val, w_val, w_val), -1, cv2.LINE_AA)

        icon_base = plane_sprite_np if is_flying_now else car_sprite_np
        rot_icon = rotate_rgba_cv(icon_base, -heading_deg)
        alpha_blend_roi(frame, rot_icon, dx - rot_icon.shape[1] * 0.5, dy - rot_icon.shape[0] * 0.5)

        # Fast top/bottom vignette attenuation (< 0.4 ms)
        frame[:top_h] = ((frame[:top_h].astype(np.uint16) * top_vig_q) >> 8).astype(np.uint8)
        frame[H - bot_h:] = ((frame[H - bot_h:].astype(np.uint16) * bot_vig_q) >> 8).astype(np.uint8)

        # Cached Date + KM + Month Strip HUD
        date_str = cur_dt.strftime("%B %d, %Y").upper()
        dspr = date_cache.get(date_str)
        if dspr is None:
            dspr = render_text_sprite(date_str, font_date, fill=(205, 230, 255, 255), shadow_alpha=215, stroke=max(1, int(2 * S)))
            date_cache[date_str] = dspr
        if dspr is not None:
            alpha_blend_roi(frame, dspr, (W - dspr.shape[1]) // 2, int(76 * S) - 12)

        km_str = f"{int(round(cur_km)):,} KM"
        kspr = km_cache.get(km_str)
        if kspr is None:
            kspr = render_text_sprite(km_str, font_km, fill=(255, 255, 255, 255), shadow_alpha=215, stroke=max(1, int(2 * S)))
            if len(km_cache) < 2000:
                km_cache[km_str] = kspr
        if kspr is not None:
            alpha_blend_roi(frame, kspr, (W - kspr.shape[1]) // 2, int(116 * S) - 12)

        ms_key = cur_dt.month if (f < main_frames) else None
        alpha_blend_roi(frame, month_strips[ms_key], 0, int(216 * S))

        if not cfg.get("use_intro_outro") and f < int(3.8 * FPS):
            a_tag = int(255 * min(1.0, (3.8 * FPS - f) / (0.9 * FPS)))
            tspr = render_text_sprite(cfg["tagline"].upper(), font_tag, fill=(225, 240, 255, a_tag), shadow_alpha=int(a_tag * 0.85), stroke=max(1, int(2 * S)))
            if tspr is not None:
                alpha_blend_roi(frame, tspr, (W - tspr.shape[1]) // 2, int(272 * S) - 12)

        if f < main_frames:
            if disp_place:
                if place_trans_prog < 0.45:
                    a_p = int(255 * (1.0 - place_trans_prog / 0.45))
                    y_p = H - int((205 + 10 * (place_trans_prog / 0.45)) * S)
                elif place_trans_prog < 1.0:
                    p_in = (place_trans_prog - 0.45) / 0.55
                    a_p = int(255 * (p_in * p_in * (3 - 2 * p_in)))
                    y_p = H - int((195 + 10 * p_in) * S)
                else:
                    a_p = 255
                    y_p = H - int(205 * S)
                if a_p > 6:
                    a_q = (a_p // 8) * 8
                    pkey = (disp_place.upper(), a_q)
                    pspr = place_cache.get(pkey)
                    if pspr is None:
                        pspr = render_text_sprite(disp_place.upper(), font_place, fill=(255, 255, 255, a_p), shadow_alpha=int(a_p * 0.85), stroke=max(1, int(2 * S)))
                        if len(place_cache) < 256:
                            place_cache[pkey] = pspr
                    if pspr is not None:
                        alpha_blend_roi(frame, pspr, (W - pspr.shape[1]) // 2, y_p - 12)
        else:
            fade_in = min(1.0, (f - main_frames) / max(1.1 * FPS, 1))
            a = int(255 * fade_in)
            if a > 4:
                s1 = render_text_sprite(f"{year} TRAVEL RECAP", font_date, fill=(200, 230, 255, a), shadow_alpha=int(a * 0.85))
                summary = f"{int(round(total_km)):,} KM  •  {len(unique_places)} AREAS VISITED" if unique_places else f"{int(round(total_km)):,} KM TRAVELED"
                s2 = render_text_sprite(summary, font_stat_val, fill=(255, 255, 255, a), shadow_alpha=int(a * 0.85))
                s3 = render_text_sprite(f"FARTHEST DESTINATION: {farthest_label.upper()}", font_stat_lbl, fill=(225, 235, 245, a), shadow_alpha=int(a * 0.85))
                if s1 is not None:
                    alpha_blend_roi(frame, s1, (W - s1.shape[1]) // 2, H - int(320 * S) - 12)
                if s2 is not None:
                    alpha_blend_roi(frame, s2, (W - s2.shape[1]) // 2, H - int(265 * S) - 12)
                if s3 is not None:
                    alpha_blend_roi(frame, s3, (W - s3.shape[1]) // 2, H - int(195 * S) - 12)

        if credit_sprite is not None:
            alpha_blend_roi(frame, credit_sprite, int(24 * S) - 4, H - int(36 * S) - 4)

        if cfg.get("use_intro_outro") and f >= main_frames:
            fade_frames = min(int(1.2 * FPS), max(1, int(outro_frames * 0.35)))
            rem = (main_frames + outro_frames - 1) - f
            if rem < fade_frames:
                blk_amt = 1.0 - (rem / max(fade_frames, 1))
                keep_f = max(0.0, 1.0 - blk_amt * blk_amt)
                frame = (frame.astype(np.float32) * keep_f).astype(np.uint8)

        try:
            proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            print(f"\n  FFmpeg exited early at frame {g_f + 1}/{total_frames}.")
            break
        if g_f % 5 == 0 or g_f == total_frames - 1:
            print_progress(g_f + 1, total_frames, t0, prefix="Rendering ")
            if progress_cb is not None:
                progress_cb(g_f + 1, total_frames, t0)

    print("\n\n[Step 4/4] Finalizing MP4 encoding...")
    try:
        proc.stdin.close()
    except Exception:
        pass
    proc.wait()
    try:
        ffmpeg_log_f.close()
    except Exception:
        pass
    if sfx_wav_path and os.path.exists(sfx_wav_path):
        try:
            os.remove(sfx_wav_path)
        except Exception:
            pass

    if proc.returncode == 0:
        if os.path.exists(ffmpeg_log_path):
            try:
                os.remove(ffmpeg_log_path)
            except Exception:
                pass
        size_mb = os.path.getsize(cfg["out_path"]) / (1024 * 1024)
        print(f"  Done! Saved: {cfg['out_path']} ({size_mb:.1f} MB)")
        print(f"  Total time : {fmt_eta(time.time() - t0)}\n")
    else:
        print("  FFmpeg encountered an error while finalizing the video.")
        if os.path.exists(ffmpeg_log_path):
            try:
                with open(ffmpeg_log_path, "r", encoding="utf-8", errors="replace") as lf:
                    err_txt = lf.read().strip()
                if err_txt:
                    print("  FFmpeg stderr:\n" + err_txt[-1500:])
            except Exception:
                pass


def run_cli():
    os.system("cls" if os.name == "nt" else "clear")
    print("=" * 60)
    print("          TRAVEL TIMELINE VIDEO GENERATOR")
    print("=" * 60 + "\n")

    all_jsons = find_json_files()
    chosen_jsons, merged_flag = select_json_files(all_jsons)
    pts, yr = load_timeline_points(chosen_jsons)
    sess_pre = requests.Session()
    sess_pre.headers.update({"User-Agent": "TimelineVideoRenderer/6.0"})
    osm_pre = fetch_osm_map_landmarks(pts, sess_pre)
    pts = verify_and_curve_flights(pts, osm_pre, curve_unrouted_ground=False)
    pts = maybe_interpolate_straight_lines(pts, merged_flag, yr)
    prep = prepare_timeline_render_data(pts)
    prep = maybe_review_and_edit_trips(prep, yr)

    while True:
        prefs = ask_render_preferences(yr, prep)
        render_video(prep["points"], yr, prefs, prep=prep)

        if not prefs.get("test_mode"):
            break

        print("=" * 60)
        print("  TEST VIDEO COMPLETE! Open and review it now:")
        print(f"  {prefs['out_path']}")
        print("=" * 60)
        print("What would you like to do next?")
        print("  [1] Approved! Render the FULL HD video with these exact settings")
        print("  [2] Change speed / preferences and run another test")
        print("  [3] Exit")
        nxt = input("  Choose [1-3] (default 1): ").strip()

        if nxt == "" or nxt == "1":
            prefs["test_mode"] = False
            prefs["quick_draft"] = False
            prefs["width"] = 1080
            prefs["height"] = 1920
            prefs["intro_sec"] = 2.8 if prefs.get("use_intro_outro") else 0.0
            prefs["main_sec"] = prefs["full_main_sec"]
            prefs["outro_sec"] = 7.0
            prefs["out_path"] = unique_output_path(os.path.join(OUTPUT_DIR, f"{yr}_travel.mp4"))
            print("\nStarting FULL video render with your approved settings...")
            render_video(prep["points"], yr, prefs, prep=prep)
            break
        elif nxt == "2":
            continue
        else:
            break


def _snap_gaps_non_interactive(points, progress_cb=None):
    """Snap ground gaps > GAP_THRESHOLD_KM along OSRM roads without terminal prompts (for GUI)."""
    points = _collapse_collinear_straight_chains(points)
    gaps = []
    for i in range(1, len(points)):
        if points[i].get("mode") in ("flight", "flight_candidate") or points[i - 1].get("mode") in ("flight", "flight_candidate"):
            continue
        d = haversine_km(points[i - 1]["lat"], points[i - 1]["lon"], points[i]["lat"], points[i]["lon"])
        if d > GAP_THRESHOLD_KM:
            gaps.append((i, d))
    if not gaps:
        return points
    session = requests.Session()
    session.headers.update({"User-Agent": "TimelineRoadRouter/6.0"})
    gap_set = {idx for idx, _ in gaps}
    routed = [points[0]]
    done = 0
    for i in range(1, len(points)):
        prev, curr = routed[-1], points[i]
        if i in gap_set:
            done += 1
            if progress_cb:
                progress_cb(done, len(gaps))
            straight_d = haversine_km(prev["lat"], prev["lon"], curr["lat"], curr["lon"])
            poly = fetch_osrm_road_route(prev, curr, session) if straight_d < 500.0 else None
            time.sleep(0.20)
            if poly and len(poly) > 2:
                sampled = [poly[0]]
                for lat, lon in poly[1:-1]:
                    if haversine_km(sampled[-1][0], sampled[-1][1], lat, lon) >= 0.8:
                        sampled.append((lat, lon))
                n_s = len(sampled)
                for k, (lat, lon) in enumerate(sampled[1:], start=1):
                    frac = k / (n_s + 1)
                    ts = prev["ts"] + frac * (curr["ts"] - prev["ts"])
                    dt = datetime.fromtimestamp(ts, tz=prev["dt"].tzinfo)
                    routed.append({
                        "ts": ts, "dt": dt, "lat": lat, "lon": lon,
                        "place": prev["place"] if frac < 0.5 else curr["place"],
                        "mode": "ground", "is_visit": False, "dwell_min": 0.0,
                    })
        routed.append(curr)
    return routed


def launch_gui():
    """Clean dark-mode Desktop GUI (Tkinter) for JSON selection, visual trip editing, and rendering."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk

    BG = "#0d1117"
    CARD = "#161b22"
    FG = "#e6edf3"
    MUTED = "#8b949e"
    ACCENT = "#00e5ff"
    BTN_BG = "#21262d"

    root = tk.Tk()
    root.title("MapTimeline Studio")
    root.geometry("1040x760")
    root.minsize(900, 660)
    root.configure(bg=BG)

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=CARD)
    style.configure("TLabel", background=BG, foreground=FG, font=("Segoe UI", 10))
    style.configure("Card.TLabel", background=CARD, foreground=FG, font=("Segoe UI", 10))
    style.configure("Title.TLabel", background=BG, foreground=ACCENT, font=("Segoe UI", 16, "bold"))
    style.configure("Sub.TLabel", background=CARD, foreground=MUTED, font=("Segoe UI", 9))
    style.configure("Treeview", background="#0f141b", fieldbackground="#0f141b", foreground=FG, rowheight=25, font=("Segoe UI", 9))
    style.configure("Treeview.Heading", background="#21262d", foreground=ACCENT, font=("Segoe UI", 9, "bold"))
    style.map("Treeview", background=[("selected", "#1f4f66")], foreground=[("selected", "#ffffff")])
    style.configure("TProgressbar", troughcolor="#21262d", background=ACCENT, thickness=14)

    state = {"prep": None, "year": datetime.now().year, "blocks": [], "busy": False, "last_out": None}

    # --- Header ---
    hdr = ttk.Frame(root, padding=(14, 10, 14, 4))
    hdr.pack(fill="x")
    ttk.Label(hdr, text="MAPTIMELINE STUDIO", style="Title.TLabel").pack(side="left")
    ttk.Label(hdr, text="Neon Travel Recap Generator", foreground=MUTED, font=("Segoe UI", 10)).pack(side="left", padx=12)

    # --- Step 1: Files & Load ---
    top_card = ttk.Frame(root, style="Card.TFrame", padding=10)
    top_card.pack(fill="x", padx=14, pady=6)
    ttk.Label(top_card, text="1. Timeline JSON Files (multi-select or click Select All):", style="Card.TLabel", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 4))

    file_list = tk.Listbox(top_card, selectmode="extended", height=4, bg="#0f141b", fg=FG, selectbackground="#1f4f66", bd=0, highlightthickness=1, highlightbackground="#30363d", font=("Segoe UI", 9))
    file_list.grid(row=1, column=0, columnspan=3, sticky="ew", padx=(0, 8))
    top_card.columnconfigure(0, weight=1)

    all_json_paths = []

    def refresh_json_list(select_all=False):
        nonlocal all_json_paths
        file_list.delete(0, tk.END)
        all_json_paths = []
        cands = sorted(glob.glob(os.path.join(BASE_DIR, "*.json")))
        if os.path.isdir(DATA_DIR):
            cands.extend(sorted(glob.glob(os.path.join(DATA_DIR, "*.json"))))
        for p in cands:
            all_json_paths.append(p)
            sz_kb = os.path.getsize(p) / 1024.0
            file_list.insert(tk.END, f"{os.path.relpath(p, BASE_DIR)}  ({sz_kb:,.1f} KB)")
        if select_all and all_json_paths:
            file_list.selection_set(0, tk.END)
        elif len(all_json_paths) == 1:
            file_list.selection_set(0)

    def browse_json():
        picked = filedialog.askopenfilenames(title="Select Timeline JSON", filetypes=[("JSON files", "*.json")])
        for p in picked:
            if p not in all_json_paths:
                all_json_paths.append(p)
                sz_kb = os.path.getsize(p) / 1024.0
                file_list.insert(tk.END, f"{os.path.basename(p)}  ({sz_kb:,.1f} KB)")
                file_list.selection_set(tk.END)

    f_btns = ttk.Frame(top_card, style="Card.TFrame")
    f_btns.grid(row=1, column=3, sticky="ns")
    tk.Button(f_btns, text="Select All", command=lambda: file_list.selection_set(0, tk.END), bg=BTN_BG, fg=FG, relief="flat", padx=10, pady=3).pack(fill="x", pady=2)
    tk.Button(f_btns, text="Browse JSON...", command=browse_json, bg=BTN_BG, fg=FG, relief="flat", padx=10, pady=3).pack(fill="x", pady=2)

    snap_var = tk.BooleanVar(value=True)
    tk.Checkbutton(top_card, text="Snap straight-line road gaps via OpenStreetMap (OSRM)", variable=snap_var, bg=CARD, fg=FG, selectcolor="#0f141b", activebackground=CARD, activeforeground=FG, font=("Segoe UI", 9)).grid(row=2, column=0, sticky="w", pady=(6, 0))
    load_btn = tk.Button(top_card, text="Load & Analyze Trips", bg=ACCENT, fg="#001219", font=("Segoe UI", 10, "bold"), relief="flat", padx=14, pady=5)
    load_btn.grid(row=2, column=3, sticky="e", pady=(6, 0))

    # --- Step 2: Visual Trip Editor ---
    mid_card = ttk.Frame(root, style="Card.TFrame", padding=10)
    mid_card.pack(fill="both", expand=True, padx=14, pady=6)
    mid_hdr = ttk.Frame(mid_card, style="Card.TFrame")
    mid_hdr.pack(fill="x", pady=(0, 4))
    ttk.Label(mid_hdr, text="2. Trip Blocks (Ctrl/Shift-click multiple rows to edit together):", style="Card.TLabel", font=("Segoe UI", 10, "bold")).pack(side="left")
    summary_lbl = ttk.Label(mid_hdr, text="Load a timeline JSON to inspect FOLLOW vs AUTO-PLOT KMs.", style="Sub.TLabel")
    summary_lbl.pack(side="right")

    tree_frame = ttk.Frame(mid_card, style="Card.TFrame")
    tree_frame.pack(fill="both", expand=True)
    cols = ("idx", "dates", "label", "km", "mode")
    tree = ttk.Treeview(tree_frame, columns=cols, show="headings", selectmode="extended")
    tree.heading("idx", text="#")
    tree.heading("dates", text="Dates")
    tree.heading("label", text="City / Trip Block")
    tree.heading("km", text="Distance")
    tree.heading("mode", text="Mode (* = manual)")
    tree.column("idx", width=44, anchor="center", stretch=False)
    tree.column("dates", width=130, anchor="w", stretch=False)
    tree.column("label", width=430, anchor="w")
    tree.column("km", width=105, anchor="e", stretch=False)
    tree.column("mode", width=140, anchor="center", stretch=False)
    vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=vsb.set)
    tree.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")

    ed_btns = ttk.Frame(mid_card, style="Card.TFrame")
    ed_btns.pack(fill="x", pady=(6, 0))

    def refresh_table():
        tree.delete(*tree.get_children())
        prep = state["prep"]
        if not prep:
            return
        pts = prep["points"]
        blocks = _build_trip_blocks(pts, prep["seg_dists"], prep["auto_reel"], prep.get("hub_ids"), prep.get("hubs"))
        state["blocks"] = blocks
        for bi, b in enumerate(blocks, start=1):
            d0 = pts[b["i0"]]["dt"].strftime("%b %d")
            d1 = pts[b["i1"]]["dt"].strftime("%b %d")
            dates = d0 if d0 == d1 else f"{d0} - {d1}"
            ov = _block_override_state(pts, b)
            tag = b["mode"] if (ov == "AUTO" or b["mode"] == "FLIGHT") else f"{b['mode']} *"
            tree.insert("", "end", iid=str(bi - 1), values=(bi, dates, b["label"], f"{b['km']:,.0f} km", tag))
        tr_r = prep.get("track_reel", {})
        f_km = tr_r.get("hero_cum_km", [0.0])[-1] if tr_r else 0.0
        t_km = prep["cum_km"][-1]
        a_km = max(0.0, t_km - f_km)
        est_s = max(12, int(round((tr_r.get("hero_weights", [0.0])[-1] if tr_r else 0.0) / BASE_POINTER_RATE)))
        summary_lbl.configure(text=f"Smart Reel: FOLLOW = {f_km:,.0f} km (~{fmt_eta(est_s)})  |  AUTO-PLOT = {a_km:,.0f} km  |  Total = {t_km:,.0f} km", foreground=ACCENT)
        pace_labels_update()

    def apply_mode_to_selected(target_state):
        if state["busy"] or not state["prep"]:
            return
        sel = [int(i) for i in tree.selection()]
        if not sel:
            messagebox.showinfo("Select Rows", "Click or Ctrl/Shift-select one or more trip rows first.")
            return
        pts = [dict(p) for p in state["prep"]["points"]]
        blocks = state["blocks"]
        changed = 0
        for idx_b in sel:
            blk = blocks[idx_b]
            if blk["mode"] == "FLIGHT":
                continue
            changed += 1
            for j in range(blk["i0"], blk["i1"] + 1):
                if target_state == "FOLLOW":
                    pts[j]["auto_plot_override"] = False
                elif target_state == "AUTO-PLOT":
                    pts[j]["auto_plot_override"] = True
                else:
                    pts[j].pop("auto_plot_override", None)
        if changed:
            state["prep"] = prepare_timeline_render_data(pts)
            refresh_table()

    def rename_selected():
        if state["busy"] or not state["prep"]:
            return
        sel = [int(i) for i in tree.selection()]
        if not sel:
            messagebox.showinfo("Select Rows", "Select a trip row to rename first.")
            return
        new_name = simpledialog.askstring("Rename Trip Block", "Enter new city / place name:", parent=root)
        if not new_name or not new_name.strip():
            return
        pts = [dict(p) for p in state["prep"]["points"]]
        blocks = state["blocks"]
        for idx_b in sel:
            blk = blocks[idx_b]
            for j in range(blk["i0"], blk["i1"] + 1):
                pts[j]["place"] = new_name.strip()
        state["prep"] = prepare_timeline_render_data(pts)
        refresh_table()

    def save_clean_json():
        if not state["prep"]:
            return
        save_dir = DATA_DIR if os.path.isdir(DATA_DIR) else BASE_DIR
        out_json = filedialog.asksaveasfilename(initialdir=save_dir, initialfile="merged_timeline_clean.json", defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if not out_json:
            return
        pts = state["prep"]["points"]
        t_km = state["prep"]["cum_km"][-1]
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({
                "year": state["year"], "total_km": round(t_km, 2), "point_count": len(pts),
                "points": [{
                    "time": p["dt"].isoformat(), "lat": round(p["lat"], 6), "lon": round(p["lon"], 6), "place": p["place"],
                    **({"mode": p["mode"]} if p.get("mode") == "flight" else {}),
                    **({"is_visit": True, "dwell_min": round(p.get("dwell_min", 0.0), 1)} if p.get("is_visit") else {}),
                    **({"auto_plot_override": p["auto_plot_override"]} if "auto_plot_override" in p else {}),
                } for p in pts],
            }, f, indent=2)
        messagebox.showinfo("Saved", f"Saved cleaned timeline to:\n{out_json}")

    tk.Button(ed_btns, text="Select All", command=lambda: tree.selection_set(tree.get_children()), bg=BTN_BG, fg=FG, relief="flat", padx=8, pady=4).pack(side="left", padx=(0, 6))
    tk.Button(ed_btns, text="Force FOLLOW", command=lambda: apply_mode_to_selected("FOLLOW"), bg="#164e3f", fg="#ffffff", relief="flat", padx=10, pady=4).pack(side="left", padx=3)
    tk.Button(ed_btns, text="Force AUTO-PLOT", command=lambda: apply_mode_to_selected("AUTO-PLOT"), bg="#3b2f63", fg="#ffffff", relief="flat", padx=10, pady=4).pack(side="left", padx=3)
    tk.Button(ed_btns, text="Reset MIXED (Auto)", command=lambda: apply_mode_to_selected("AUTO"), bg=BTN_BG, fg=FG, relief="flat", padx=10, pady=4).pack(side="left", padx=3)
    tk.Button(ed_btns, text="Rename...", command=rename_selected, bg=BTN_BG, fg=FG, relief="flat", padx=10, pady=4).pack(side="left", padx=6)
    tk.Button(ed_btns, text="Save Clean JSON...", command=save_clean_json, bg=BTN_BG, fg=ACCENT, relief="flat", padx=10, pady=4).pack(side="right")

    # --- Step 3: Video Settings & Render ---
    bot_card = ttk.Frame(root, style="Card.TFrame", padding=10)
    bot_card.pack(fill="x", padx=14, pady=(0, 10))

    pace_var = tk.StringVar(value="Smart_Reel")
    zoom_var = tk.StringVar(value="Close")
    mode_var = tk.StringVar(value="Full")
    io_var = tk.BooleanVar(value=True)
    lbl_var = tk.BooleanVar(value=True)
    sfx_var = tk.BooleanVar(value=True)
    tag_var = tk.StringVar(value="A Year in Motion")
    custom_sec_var = tk.StringVar(value="60")
    music_var = tk.StringVar(value="None")

    audio_map = {"None": None}
    for ext in ("*.mp3", "*.m4a", "*.wav"):
        for af in sorted(glob.glob(os.path.join(BASE_DIR, ext))):
            audio_map[os.path.basename(af)] = af

    r0 = ttk.Frame(bot_card, style="Card.TFrame")
    r0.pack(fill="x", pady=2)
    ttk.Label(r0, text="Pace:", style="Card.TLabel", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))
    rb_reel = tk.Radiobutton(r0, text="Smart Reel (Recommended)", variable=pace_var, value="Smart_Reel", bg=CARD, fg=FG, selectcolor="#0f141b", activebackground=CARD, activeforeground=FG)
    rb_bal = tk.Radiobutton(r0, text="Balanced", variable=pace_var, value="Balanced", bg=CARD, fg=FG, selectcolor="#0f141b", activebackground=CARD, activeforeground=FG)
    rb_scn = tk.Radiobutton(r0, text="Full Scenic", variable=pace_var, value="Full_Scenic", bg=CARD, fg=FG, selectcolor="#0f141b", activebackground=CARD, activeforeground=FG)
    rb_cus = tk.Radiobutton(r0, text="Custom (sec):", variable=pace_var, value="Custom", bg=CARD, fg=FG, selectcolor="#0f141b", activebackground=CARD, activeforeground=FG)
    for rb in (rb_reel, rb_bal, rb_scn, rb_cus):
        rb.pack(side="left", padx=4)
    tk.Entry(r0, textvariable=custom_sec_var, width=5, bg="#0f141b", fg=FG, insertbackground=FG, relief="flat").pack(side="left", padx=2)

    def pace_labels_update():
        prep = state["prep"]
        if not prep:
            return
        sr = max(12, int(round(prep["weights_reel"][-1] / BASE_POINTER_RATE)))
        sb = max(12, int(round(prep["weights_balanced"][-1] / BASE_POINTER_RATE)))
        ss = max(12, int(round(prep["weights_scenic"][-1] / BASE_POINTER_RATE)))
        rb_reel.configure(text=f"Smart Reel (~{fmt_eta(sr)})")
        rb_bal.configure(text=f"Balanced (~{fmt_eta(sb)})")
        rb_scn.configure(text=f"Full Scenic (~{fmt_eta(ss)})")

    r1 = ttk.Frame(bot_card, style="Card.TFrame")
    r1.pack(fill="x", pady=4)
    ttk.Label(r1, text="Zoom:", style="Card.TLabel", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))
    for zv in ("Close", "Balanced", "Wide"):
        tk.Radiobutton(r1, text=zv, variable=zoom_var, value=zv, bg=CARD, fg=FG, selectcolor="#0f141b", activebackground=CARD, activeforeground=FG).pack(side="left", padx=4)
    ttk.Label(r1, text="  Quality:", style="Card.TLabel", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(12, 6))
    for mv, ml in (("Full", "Full 1080p"), ("Test20", "20s Test 1080p"), ("Draft12", "12s Draft 540p")):
        tk.Radiobutton(r1, text=ml, variable=mode_var, value=mv, bg=CARD, fg=FG, selectcolor="#0f141b", activebackground=CARD, activeforeground=FG).pack(side="left", padx=4)

    r2 = ttk.Frame(bot_card, style="Card.TFrame")
    r2.pack(fill="x", pady=4)
    for txt, var in (("Intro & Outro", io_var), ("City & Map Labels", lbl_var), ("Sound Effects", sfx_var)):
        tk.Checkbutton(r2, text=txt, variable=var, bg=CARD, fg=FG, selectcolor="#0f141b", activebackground=CARD, activeforeground=FG).pack(side="left", padx=6)
    ttk.Label(r2, text="  Subtitle:", style="Card.TLabel").pack(side="left", padx=(10, 4))
    tk.Entry(r2, textvariable=tag_var, width=20, bg="#0f141b", fg=FG, insertbackground=FG, relief="flat").pack(side="left", padx=4)
    ttk.Label(r2, text="  Music:", style="Card.TLabel").pack(side="left", padx=(10, 4))
    ttk.Combobox(r2, textvariable=music_var, values=list(audio_map.keys()), state="readonly", width=18).pack(side="left")

    r3 = ttk.Frame(bot_card, style="Card.TFrame")
    r3.pack(fill="x", pady=(6, 0))
    pbar = ttk.Progressbar(r3, mode="determinate", maximum=100)
    pbar.pack(side="left", fill="x", expand=True, padx=(0, 10))
    status_lbl = ttk.Label(r3, text="Ready.", style="Sub.TLabel", width=34)
    status_lbl.pack(side="left", padx=(0, 8))
    open_out_btn = tk.Button(r3, text="Open Outputs", command=lambda: os.startfile(OUTPUT_DIR) if os.path.isdir(OUTPUT_DIR) else None, bg=BTN_BG, fg=FG, relief="flat", padx=10, pady=5)
    open_out_btn.pack(side="right", padx=(6, 0))
    render_btn = tk.Button(r3, text="Render Video", bg=ACCENT, fg="#001219", font=("Segoe UI", 10, "bold"), relief="flat", padx=16, pady=5)
    render_btn.pack(side="right")

    def on_load():
        if state["busy"]:
            return
        sel = file_list.curselection()
        if not sel:
            messagebox.showwarning("No File", "Select at least one timeline .json file.")
            return
        chosen = [all_json_paths[i] for i in sel]
        state["busy"] = True
        load_btn.configure(state="disabled")
        render_btn.configure(state="disabled")
        status_lbl.configure(text="Loading & analyzing GPS timeline...")
        pbar["value"] = 0

        def worker():
            try:
                pts, yr = load_timeline_points(chosen)
                sess_loc = requests.Session()
                sess_loc.headers.update({"User-Agent": "TimelineVideoRenderer/6.0"})
                osm_loc = fetch_osm_map_landmarks(pts, sess_loc)
                pts = verify_and_curve_flights(pts, osm_loc, curve_unrouted_ground=False)
                if snap_var.get():
                    def snap_cb(done_n, tot_n):
                        root.after(0, lambda d=done_n, t=tot_n: (pbar.configure(value=int(100 * d / max(t, 1))), status_lbl.configure(text=f"Snapping roads {d}/{t}...")))
                    pts = _snap_gaps_non_interactive(pts, progress_cb=snap_cb)
                root.after(0, lambda: status_lbl.configure(text="Preparing Dual-Track & Hubs..."))
                prep_res = prepare_timeline_render_data(pts)
                def done_ui():
                    state["prep"] = prep_res
                    state["year"] = yr
                    state["busy"] = False
                    load_btn.configure(state="normal")
                    render_btn.configure(state="normal")
                    pbar["value"] = 100
                    status_lbl.configure(text="Trips loaded! Review or click Render.")
                    refresh_table()
                root.after(0, done_ui)
            except Exception as ex:
                root.after(0, lambda e=ex: (setattr(state, "busy", False), state.update({"busy": False}), load_btn.configure(state="normal"), render_btn.configure(state="normal"), status_lbl.configure(text="Load failed."), messagebox.showerror("Error", str(e))))

        threading.Thread(target=worker, daemon=True).start()

    def on_render():
        if state["busy"] or not state["prep"]:
            if not state["prep"]:
                messagebox.showinfo("Load First", "Click 'Load & Analyze Trips' first.")
            return
        prep = state["prep"]
        yr = state["year"]
        pm = pace_var.get()
        if pm == "Full_Scenic":
            wm = "scenic"
            full_s = max(12, int(round(prep["weights_scenic"][-1] / BASE_POINTER_RATE)))
            slbl = "Full_Scenic"
        elif pm == "Balanced":
            wm = "balanced"
            full_s = max(12, int(round(prep["weights_balanced"][-1] / BASE_POINTER_RATE)))
            slbl = "Balanced"
        elif pm == "Custom":
            wm = "reel"
            cs = custom_sec_var.get().strip()
            full_s = max(12, int(cs)) if cs.isdigit() else max(12, int(round(prep["weights_reel"][-1] / BASE_POINTER_RATE)))
            slbl = f"Custom_{full_s}s"
        else:
            wm = "reel"
            full_s = max(12, int(round(prep["weights_reel"][-1] / BASE_POINTER_RATE)))
            slbl = "Smart_Reel"

        z_map = {"Close": 1.15, "Balanced": 0.0, "Wide": -0.75}
        z_off = z_map.get(zoom_var.get(), 1.15)
        use_io = io_var.get()
        qm = mode_var.get()
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        if qm == "Draft12":
            intro_s = 1.5 if use_io else 0.0
            main_s = 8.5 if use_io else 10.0
            outro_s = 2.0
            w, h = 540, 960
            test_m, qd = True, True
            raw_out = os.path.join(OUTPUT_DIR, f"{yr}_travel_draft_12s_{slbl.lower()}.mp4")
        elif qm == "Test20":
            intro_s = 2.8 if use_io else 0.0
            main_s = 14.0 if use_io else 16.0
            outro_s = 3.2 if use_io else 4.0
            w, h = 1080, 1920
            test_m, qd = True, False
            raw_out = os.path.join(OUTPUT_DIR, f"{yr}_travel_test_20s_{slbl.lower()}.mp4")
        else:
            intro_s = 2.8 if use_io else 0.0
            main_s = full_s
            outro_s = 7.0
            w, h = 1080, 1920
            test_m, qd = False, False
            raw_out = os.path.join(OUTPUT_DIR, f"{yr}_travel.mp4")

        out_p = unique_output_path(raw_out)
        cfg = {
            "full_main_sec": full_s, "weight_mode": wm, "intro_sec": intro_s, "main_sec": main_s,
            "outro_sec": outro_s, "use_intro_outro": use_io, "zoom_offset": z_off,
            "test_mode": test_m, "quick_draft": qd, "tagline": tag_var.get().strip() or "A Year in Motion",
            "show_labels": lbl_var.get(), "width": w, "height": h, "fps": 30,
            "use_sfx": sfx_var.get(), "music_file": audio_map.get(music_var.get()), "out_path": out_p,
        }

        state["busy"] = True
        load_btn.configure(state="disabled")
        render_btn.configure(state="disabled")
        pbar["value"] = 0
        status_lbl.configure(text="Starting render...")

        def r_cb(cur_f, tot_f, t_start):
            pct = 100.0 * cur_f / max(tot_f, 1)
            el = max(time.time() - t_start, 0.01)
            eta_s = (el / (cur_f / max(tot_f, 1)) - el) if cur_f > 5 else 0
            txt = f"Rendering {pct:4.1f}% ({cur_f}/{tot_f}) ETA {fmt_eta(eta_s)}"
            root.after(0, lambda p=pct, s=txt: (pbar.configure(value=p), status_lbl.configure(text=s)))

        def worker():
            try:
                render_video(prep["points"], yr, cfg, prep=prep, progress_cb=r_cb)
                def ok_ui():
                    state["busy"] = False
                    state["last_out"] = out_p
                    load_btn.configure(state="normal")
                    render_btn.configure(state="normal")
                    pbar["value"] = 100
                    status_lbl.configure(text=f"Saved: {os.path.basename(out_p)}")
                    messagebox.showinfo("Render Complete", f"Video saved to:\n{out_p}")
                root.after(0, ok_ui)
            except Exception as ex:
                root.after(0, lambda e=ex: (state.update({"busy": False}), load_btn.configure(state="normal"), render_btn.configure(state="normal"), status_lbl.configure(text="Render failed."), messagebox.showerror("Render Error", str(e))))

        threading.Thread(target=worker, daemon=True).start()

    load_btn.configure(command=on_load)
    render_btn.configure(command=on_render)
    refresh_json_list(select_all=False)
    root.mainloop()


if __name__ == "__main__":
    if "--cli" in sys.argv:
        run_cli()
    else:
        try:
            launch_gui()
        except Exception as gui_err:
            print(f"GUI unavailable ({gui_err}), switching to CLI mode...")
            run_cli()
