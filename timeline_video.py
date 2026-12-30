import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import wave
from collections import defaultdict
from datetime import datetime
from io import BytesIO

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

GAP_THRESHOLD_KM = 2.5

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

ROAD_KEYWORDS = ("motorway", "highway", "road", "expressway", "punjab", "pakistan", "(m-2)")
NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"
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
    s = place_str.strip()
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
                    })
        if isinstance(data, list) or "semanticSegments" in data:
            segs = data if isinstance(data, list) else data.get("semanticSegments", [])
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
                            if haversine_km(p_start[0], p_start[1], p_end[0], p_end[1]) > 25.0:
                                s_pt = {
                                    "ts": dt_s.timestamp(),
                                    "dt": dt_s,
                                    "lat": p_start[0],
                                    "lon": p_start[1],
                                    "place": "",
                                    "mode": "flight",
                                    "is_visit": True,
                                    "dwell_min": 30.0,
                                }
                                e_pt = {
                                    "ts": dt_e.timestamp(),
                                    "dt": dt_e,
                                    "lat": p_end[0],
                                    "lon": p_end[1],
                                    "place": "",
                                    "mode": "flight",
                                    "is_visit": True,
                                    "dwell_min": 30.0,
                                }
                                all_pts.append(s_pt)
                                all_pts.extend(build_flight_arc(s_pt, e_pt))
                                all_pts.append(e_pt)
                                flight_windows.append((dt_s.timestamp(), dt_e.timestamp()))
                    elif p_start and p_end and dt_s and dt_e:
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

    # Drop raw GPS pings that fall inside an explicit FLYING window so they don't overwrite the curved flight arc
    if flight_windows:
        filtered_pts = []
        for p in all_pts:
            if p.get("mode") != "flight" and any(s + 5.0 < p["ts"] < e - 5.0 for s, e in flight_windows):
                continue
            filtered_pts.append(p)
        all_pts = filtered_pts

    deduped = [all_pts[0]]
    for p in all_pts[1:]:
        prev = deduped[-1]
        if p.get("mode") == "flight" or p.get("is_visit"):
            deduped.append(p)
            continue
        dist = haversine_km(prev["lat"], prev["lon"], p["lat"], p["lon"])
        dt_hr = max((p["ts"] - prev["ts"]) / 3600.0, 1e-4)
        if abs(p["ts"] - prev["ts"]) < 2.0 and dist < 0.05:
            continue
        if dist < 0.03:
            continue
        if dist / dt_hr > 300 and dist < 250:
            continue
        deduped.append(p)

    # Curve any remaining long straight-line air/sea jumps (> 180 km at > 220 km/h) into flight arcs
    with_flights = [deduped[0]]
    for p in deduped[1:]:
        prev = with_flights[-1]
        d = haversine_km(prev["lat"], prev["lon"], p["lat"], p["lon"])
        dt_hr = max((p["ts"] - prev["ts"]) / 3600.0, 1e-4)
        if d > 180.0 and (d / dt_hr > 220.0 or d > 350.0) and p.get("mode") != "flight":
            with_flights.extend(build_flight_arc(prev, p))
            p = dict(p)
            p["mode"] = "flight"
        with_flights.append(p)

    if year_detected is None:
        year_detected = with_flights[-1]["dt"].year

    print(f"  Loaded {len(with_flights):,} points ({with_flights[0]['dt'].strftime('%b %d')} - {with_flights[-1]['dt'].strftime('%b %d, %Y')}).")
    return with_flights, year_detected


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


def maybe_interpolate_straight_lines(points, was_merged, year):
    gaps = []
    for i in range(1, len(points)):
        if points[i].get("mode") == "flight" or points[i - 1].get("mode") == "flight":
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
            poly = fetch_osrm_road_route(prev, curr, session) if straight_d < 350.0 else None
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
            elif straight_d > 100.0:
                routed.extend(build_flight_arc(prev, curr))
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

    key = hashlib.md5(f"v2_{s_lat}_{w_lon}_{n_lat}_{e_lon}".encode()).hexdigest()[:10]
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
      node["aeroway"="aerodrome"]["iata"]["name"]({s_lat},{w_lon},{n_lat},{e_lon});
    );
    out body;
    """
    landmarks = []
    try:
        r = session.post(OVERPASS_URL, data={"data": query}, timeout=32)
        if r.status_code == 200:
            els = r.json().get("elements", [])
            seen_names = set()
            for el in els:
                tags = el.get("tags", {})
                name = (tags.get("name:en") or tags.get("name") or "").strip()
                if not name or len(name) > 28:
                    continue
                low = name.lower()
                if low in seen_names:
                    continue
                seen_names.add(low)
                is_airport = bool(tags.get("aeroway") == "aerodrome")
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
                    "lat": float(el["lat"]),
                    "lon": float(el["lon"]),
                    "tier": tier,
                    "pop": pop,
                    "is_airport": is_airport,
                })
            # Sort by tier then population descending so major cities win label space
            landmarks.sort(key=lambda x: (x["tier"], -x["pop"], x["name"]))
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(landmarks, f)
            print(f"  Cached {len(landmarks)} map cities & landmarks.")
    except Exception:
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


def enrich_places_if_missing(points, osm_landmarks, session):
    """
    If the loaded JSON has few/no text place names (e.g. raw Android semanticSegments),
    cluster top visited stops + flight endpoints, reverse-geocode via Nominatim (cached),
    and label points using nearby geocoded stops or OSM landmarks.
    """
    named_count = sum(1 for p in points if p.get("place"))
    if named_count >= max(10, int(len(points) * 0.05)):
        return points

    os.makedirs(TILE_CACHE_DIR, exist_ok=True)
    geo_cache_path = os.path.join(TILE_CACHE_DIR, "geocode_cache.json")
    geo_cache = {}
    if os.path.exists(geo_cache_path):
        try:
            with open(geo_cache_path, "r", encoding="utf-8") as f:
                geo_cache = json.load(f)
        except Exception:
            geo_cache = {}

    # Collect candidate visited stops (explicit visits, flight endpoints, or dwell clusters)
    clusters = []
    for i, p in enumerate(points):
        is_important = p.get("is_visit") or p.get("mode") == "flight"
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
    top_clusters = clusters[:24]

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
    major_osm = [lm for lm in (osm_landmarks or []) if lm.get("tier", 3) <= 2]

    for p in points:
        if p.get("place"):
            continue
        best_name = ""
        best_d = 3.0
        for c in named_clusters:
            d = haversine_km(p["lat"], p["lon"], c["lat"], c["lon"])
            if d < best_d:
                best_d = d
                best_name = c["name"]
        if not best_name and major_osm:
            best_d = 12.0
            for lm in major_osm:
                d = haversine_km(p["lat"], p["lon"], lm["lat"], lm["lon"])
                if d < best_d:
                    best_d = d
                    best_name = lm["name"]
        if best_name:
            p["place"] = best_name

    return points


def auto_detect_pins(points, max_pins=30):
    """
    Improved destination detector:
    - Picks ALL meaningful visited places from the JSON (including single-visit stops & airports).
    - Scores by dwell time + visit frequency + distance, and uses a 2.5 km cluster radius.
    """
    place_coords = defaultdict(list)
    place_dwell_min = defaultdict(float)
    place_has_visit = defaultdict(bool)
    first_seen = {}

    suffix_cities = set()
    for p in points:
        pl = p.get("place", "").strip()
        if "," in pl:
            suffix_cities.add(pl.split(",")[-1].strip().lower())

    for i, p in enumerate(points):
        pl = p.get("place", "").strip()
        if not pl:
            continue
        low = pl.lower()
        if any(k in low for k in ROAD_KEYWORDS):
            continue
        if "," not in pl and low in suffix_cities:
            continue
        place_coords[pl].append((p["lat"], p["lon"]))
        if p.get("is_visit") or p.get("mode") == "flight":
            place_has_visit[pl] = True
            place_dwell_min[pl] += max(p.get("dwell_min", 0.0), 15.0)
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
        if len(coords) < 2 and not place_has_visit[pl]:
            continue
        avg_lat = float(np.mean([c[0] for c in coords]))
        avg_lon = float(np.mean([c[1] for c in coords]))
        dist_from_origin = haversine_km(origin_lat, origin_lon, avg_lat, avg_lon)
        is_airport = "airport" in pl.lower()
        if dist_from_origin < 1.0 and not is_airport:
            continue
        dwell_score = min(place_dwell_min[pl], 360.0) * 0.9
        dist_score = min(dist_from_origin, 400.0) * 0.45
        freq_score = min(len(coords), 40) * 2.0
        visit_bonus = 40.0 if place_has_visit[pl] else 0.0
        score = dwell_score + dist_score + freq_score + visit_bonus
        scored.append((score, pl, avg_lat, avg_lon, first_seen[pl]))

    scored.sort(reverse=True)
    pins = {}
    selected_coords = []
    for _, pl, lat, lon, hit_idx in scored:
        if any(haversine_km(lat, lon, clat, clon) < 2.5 for clat, clon in selected_coords):
            continue
        short_label = simplify_place_for_ticker(pl).split(",")[0].strip()
        if short_label and short_label.islower():
            short_label = short_label.title()
        pins[pl] = {"label": short_label, "lat": lat, "lon": lon, "hit_idx": hit_idx}
        selected_coords.append((lat, lon))
        if len(pins) >= max_pins:
            break
    return pins


BASE_POINTER_RATE = 34.0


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


def compute_adaptive_weights(points, pin_hit_indices, montage_strength=1.0):
    """
    Constant-pointer-speed pacing across ANY timeline length (1,000 km to 50,000+ km):
    - Key routes (FOLLOW): pointer moves at the exact same calm, readable speed regardless of total length.
    - When total 1x duration exceeds ~90s and montage_strength > 0:
      Selects key representative routes (flights, major trips, first visits to distinct regions, pin arrivals)
      to stay FOLLOW, while redundant/repeated/dense local routes become subtle background AUTO-PLOT batches
      with a gentle, steady reveal budget over a locked city camera.
    """
    n = len(points)
    seg_dists = [0.0] * n
    bearings = [0.0] * n
    turns = [0.0] * n
    cum_km = [0.0] * n

    for i in range(1, n):
        seg_dists[i] = haversine_km(
            points[i - 1]["lat"], points[i - 1]["lon"],
            points[i]["lat"], points[i]["lon"],
        )
        cum_km[i] = cum_km[i - 1] + seg_dists[i]
        bearings[i] = bearing_deg(
            points[i - 1]["lat"], points[i - 1]["lon"],
            points[i]["lat"], points[i]["lon"],
        )
    for i in range(2, n):
        turns[i] = turn_angle_deg(bearings[i - 1], bearings[i])

    # 1. Pure 1x pointer speed profile (identical for 1,000 km and 50,000 km)
    raw_speed = [1.0] * n
    local_spans = [0.0] * n
    for i in range(1, n):
        if points[i].get("mode") == "flight" or points[i - 1].get("mode") == "flight":
            raw_speed[i] = 6.0
            continue
        lo, hi = max(1, i - 5), min(n, i + 6)
        local_span_km = sum(seg_dists[lo:hi])
        local_spans[i] = local_span_km
        avg_turn = sum(turns[lo:hi]) / max(hi - lo, 1)
        sharp_turn = turns[i]

        turn_brake = 1.0 + 1.25 * min(1.0, sharp_turn / 50.0) + 0.55 * min(1.0, avg_turn / 35.0)
        straightness = max(0.0, 1.0 - (avg_turn / 22.0))
        stretch_factor = min(1.0, max(0.0, (local_span_km - 8.0) / 22.0))
        highway_boost = 1.0 + 2.4 * ((straightness * stretch_factor) ** 1.7)
        raw_speed[i] = highway_boost / turn_brake

    k = 10
    padded = [raw_speed[0]] * k + raw_speed + [raw_speed[-1]] * k
    smooth_speed = [sum(padded[i:i + 2 * k + 1]) / (2 * k + 1) for i in range(n)]

    follow_seg_w = [0.0] * n
    for i in range(1, n):
        d = seg_dists[i]
        base_w = (d ** 0.65) + min(0.05, 0.015 + d * 0.4)
        seg_w = base_w / max(0.38, smooth_speed[i])
        beat_bonus = 1.8 if i in pin_hit_indices else 0.0
        follow_seg_w[i] = seg_w + beat_bonus

    total_scenic_w = sum(follow_seg_w)
    auto_plot = [False] * n

    # 2. If short/medium timeline (<= ~92s at 1x) or Full Scenic mode: FOLLOW 100% of routes
    if montage_strength <= 0.0 or (total_scenic_w / BASE_POINTER_RATE) <= 92.0:
        # Honor any explicit user AUTO-PLOT overrides if present
        for i in range(1, n):
            if points[i].get("auto_plot_override") is True:
                auto_plot[i] = True
    else:
        # Large timeline: keep key representative routes at true 1x pointer pace,
        # and convert excess/repeated routes into subtle background AUTO-PLOT batches.
        target_follow_w = 2250.0 if montage_strength >= 0.9 else 3600.0
        near_pin = set()
        for pi in pin_hit_indices:
            for off in range(-8, 9):
                if 0 <= pi + off < n:
                    near_pin.add(pi + off)

        best_auto = None
        for cell_deg in (0.025, 0.045, 0.08, 0.14, 0.22, 0.35, 0.55):
            seen_cells = set()
            is_follow = [False] * n
            for i in range(1, n):
                override = points[i].get("auto_plot_override")
                if override is True:
                    is_follow[i] = False
                    continue
                if override is False or points[i].get("mode") == "flight" or points[i - 1].get("mode") == "flight":
                    is_follow[i] = True
                    continue
                if i in near_pin or seg_dists[i] > 45.0 or local_spans[i] > 65.0:
                    is_follow[i] = True
                    continue
                cell = (round(points[i]["lat"] / cell_deg), round(points[i]["lon"] / cell_deg))
                if cell not in seen_cells:
                    seen_cells.add(cell)
                    for off in range(-6, 7):
                        if 1 <= i + off < n:
                            is_follow[i + off] = True

            is_follow = _smooth_bool_runs(is_follow, min_run=10)
            fw = sum(follow_seg_w[i] for i in range(1, n) if is_follow[i])
            best_auto = [not f for f in is_follow]
            if fw <= target_follow_w:
                break

        # Safety cap if even 0.55 deg grid exceeds target_follow_w:
        # trim longest local follow stretches while ALWAYS preserving flights, highways (>3.5km), & pin hits.
        fw = sum(follow_seg_w[i] for i in range(1, n) if not best_auto[i])
        if fw > target_follow_w * 1.25:
            keep_prob = (target_follow_w * 1.1) / max(fw, 1.0)
            budget_acc = 0.0
            for i in range(1, n):
                if best_auto[i]:
                    continue
                if (
                    points[i].get("mode") == "flight"
                    or i in near_pin
                    or seg_dists[i] > 45.0
                    or local_spans[i] > 65.0
                    or points[i].get("auto_plot_override") is False
                ):
                    continue
                budget_acc += keep_prob
                if budget_acc >= 1.0:
                    budget_acc -= 1.0
                else:
                    best_auto[i] = True
            best_auto = [not f for f in _smooth_bool_runs([not a for a in best_auto], min_run=8)]

        # Ensure no AUTO-PLOT batch spans > ~0.40 deg (~45 km) across multiple cities;
        # keep inter-city transit legs as FOLLOW so the camera glides smoothly between cities.
        i = 1
        while i < n:
            if best_auto[i]:
                j = i
                min_la = max_la = points[i]["lat"]
                min_lo = max_lo = points[i]["lon"]
                while j < n and best_auto[j]:
                    min_la = min(min_la, points[j]["lat"])
                    max_la = max(max_la, points[j]["lat"])
                    min_lo = min(min_lo, points[j]["lon"])
                    max_lo = max(max_lo, points[j]["lon"])
                    if (max_la - min_la) > 0.40 or (max_lo - min_lo) > 0.40:
                        # Mark the transit exit from the city as FOLLOW so camera moves with it
                        for k_t in range(max(i, j - 6), min(n, j + 6)):
                            best_auto[k_t] = False
                        break
                    j += 1
                i = max(i + 1, j)
            else:
                i += 1

        auto_plot = best_auto

    # 3. Assign gentle, uniform reveal weights to AUTO-PLOT batches so they never blast or stall
    batches = []
    i = 1
    while i < n:
        if auto_plot[i]:
            j = i
            b_km = 0.0
            while j < n and auto_plot[j]:
                b_km += seg_dists[j]
                j += 1
            batches.append((i, j, b_km))
            i = j
        else:
            i += 1

    batch_weights = {}
    if batches:
        target_total_auto_w = 720.0 if montage_strength >= 0.9 else 950.0  # ~21s / ~28s total auto-plot
        raw_scores = [math.sqrt(max(1.0, b_km + (j - i) * 0.25)) for i, j, b_km in batches]
        sum_scores = max(sum(raw_scores), 1e-6)
        scale = min(1.0, target_total_auto_w / sum_scores) if sum_scores > target_total_auto_w else 1.0
        # Ensure each batch gets at least ~0.55s (18w) and at most ~2.6s (90w)
        for (bi, bj, _), rscore in zip(batches, raw_scores):
            bw = max(18.0, min(90.0, rscore * scale * (target_total_auto_w / max(sum_scores * scale, 1e-6) if sum_scores > target_total_auto_w else 1.0)))
            cnt = max(1, bj - bi)
            per_pt = bw / cnt
            for k_idx in range(bi, bj):
                batch_weights[k_idx] = per_pt

    weights = [0.0] * n
    for i in range(1, n):
        seg_w = batch_weights[i] if auto_plot[i] else follow_seg_w[i]
        weights[i] = weights[i - 1] + seg_w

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


def fetch_composite_tile(z, x, y, session, show_labels):
    os.makedirs(TILE_CACHE_DIR, exist_ok=True)
    n = 2 ** z
    x = x % n
    if y < 0 or y >= n:
        return Image.new("RGB", (256, 256), (12, 16, 22))

    sat_path = os.path.join(TILE_CACHE_DIR, f"{z}_{y}_{x}.jpg")
    if os.path.exists(sat_path):
        sat = Image.open(sat_path).convert("RGBA")
    else:
        try:
            r = session.get(EOX_TILE_URL.format(z=z, y=y, x=x), timeout=10)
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
                r = session.get(LABEL_TILE_URL.format(z=z, y=y, x=x), timeout=10)
                if r.status_code == 200:
                    lbl = Image.open(BytesIO(r.content)).convert("RGBA").resize((256, 256), Image.Resampling.LANCZOS)
                    lbl.save(lbl_path, "PNG")
            except Exception:
                lbl = None
        if lbl is not None:
            sat = Image.alpha_composite(sat, lbl)

    return sat.convert("RGB")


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

    canvas = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (12, 16, 22))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            tile = fetch_composite_tile(z, tx, ty, session, show_labels)
            canvas.paste(tile, ((tx - tx0) * 256, (ty - ty0) * 256))

    crop_box = (x0 - tx0 * 256, y0 - ty0 * 256, x1 - tx0 * 256, y1 - ty0 * 256)
    return canvas.crop(crop_box).resize((width, height), Image.Resampling.BILINEAR)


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
    tmp = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(tmp)
    bbox = tdraw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    x = (base_img.width - tw) // 2

    tdraw.text((x, y + 3), text, font=font, fill=(0, 0, 0, shadow_alpha))
    out = Image.alpha_composite(base_img, tmp.filter(ImageFilter.GaussianBlur(5)))
    draw = ImageDraw.Draw(out)
    draw.text((x, y), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0, int(shadow_alpha * 0.55)))
    return out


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


def find_best_window(points, weights, cum_km, pins, full_main_frames, clip_frames, auto_flags=None):
    total_w = weights[-1]
    clip_w = total_w * min(1.0, clip_frames / max(full_main_frames, 1))
    if clip_w >= total_w * 0.98:
        return 0.0, 0

    pin_indices = {info["hit_idx"] for info in pins.values()}
    best_score = -1.0
    best_start_w = 0.0
    best_start_idx = 0

    steps = 60
    max_start_w = max(0.0, total_w - clip_w)
    for s in range(steps + 1):
        sw = (s / steps) * max_start_w
        ew = sw + clip_w

        i0 = int(np.searchsorted(weights, sw, side="left"))
        i1 = int(np.searchsorted(weights, ew, side="right"))
        i0 = min(i0, len(points) - 1)
        i1 = min(max(i1, i0 + 1), len(points) - 1)

        places = {
            points[j]["place"] for j in range(i0, i1 + 1)
            if points[j]["place"] and not any(rw in points[j]["place"].lower() for rw in ROAD_KEYWORDS)
        }
        pin_hits = sum(1 for j in range(i0, i1 + 1) if j in pin_indices)
        km_span = cum_km[i1] - cum_km[i0]
        follow_frac = 1.0
        if auto_flags is not None and i1 > i0:
            follow_frac = sum(1 for j in range(i0, i1 + 1) if not auto_flags[j]) / (i1 - i0 + 1)

        score = (len(places) * 18.0 + pin_hits * 28.0 + min(km_span, 350.0) * 0.25) * (0.45 + 0.55 * follow_frac)
        if score > best_score:
            best_score = score
            best_start_w = sw
            best_start_idx = i0

    return best_start_w, best_start_idx


def precompute_exact_pin_arrival_times(points, weights, pins, start_w, start_idx, intro_frames, main_frames, full_main_frames, fps):
    """Simulate the exact frame loop to get frame-accurate arrival timestamps for SFX sync."""
    total_w = max(weights[-1], 1e-6)
    idx = start_idx
    arrived = {}
    for f in range(main_frames):
        target_w = min(total_w, start_w + (f / max(full_main_frames - 1, 1)) * total_w)
        while idx < len(points) - 2 and weights[idx + 1] < target_w:
            idx += 1
        for pl_key, info in pins.items():
            if pl_key not in arrived and idx >= info["hit_idx"]:
                # Only trigger chime if this pin is genuinely arrived at during the clip (not already passed at frame 0)
                if f > 2:
                    arrived[pl_key] = (intro_frames + f) / fps
                else:
                    arrived[pl_key] = None

    # Space chimes by at least 1.8s so back-to-back pins never sound cluttered
    times = sorted(t for t in arrived.values() if t is not None)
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
        add_soft_swell(intro_sec * 0.85, 1.2, amp=0.055)
    add_soft_swell(outro_start_sec + 0.45, 1.5, amp=0.045)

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
        sig = tone * attack * 0.075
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


def prepare_timeline_render_data(points):
    session = requests.Session()
    session.headers.update({"User-Agent": "TimelineVideoRenderer/6.0"})
    osm_landmarks = fetch_osm_map_landmarks(points, session)
    points = enrich_places_if_missing(points, osm_landmarks, session)
    pins = auto_detect_pins(points, max_pins=30)
    pin_hit_indices = {info["hit_idx"] for info in pins.values()}
    seg_dists, cum_km, weights_reel, auto_reel = compute_adaptive_weights(points, pin_hit_indices, montage_strength=1.0)
    _, _, weights_balanced, auto_bal = compute_adaptive_weights(points, pin_hit_indices, montage_strength=0.55)
    _, _, weights_scenic, auto_scenic = compute_adaptive_weights(points, pin_hit_indices, montage_strength=0.0)
    return {
        "points": points,
        "osm_landmarks": osm_landmarks,
        "pins": pins,
        "seg_dists": seg_dists,
        "cum_km": cum_km,
        "weights_reel": weights_reel,
        "weights_balanced": weights_balanced,
        "weights_scenic": weights_scenic,
        "auto_reel": auto_reel,
        "auto_balanced": auto_bal,
        "auto_scenic": auto_scenic,
    }


def _build_trip_blocks(points, seg_dists, auto_flags):
    """Group thousands of raw GPS points into ~10-35 high-level trips/city blocks for clean review."""
    blocks = []
    if not points:
        return blocks
    cur_start = 0
    cur_label = simplify_place_for_ticker(points[0].get("place", "")) or "<MISSING>"
    cur_mode = "FLIGHT" if points[0].get("mode") == "flight" else ("AUTO-PLOT" if auto_flags[0] else "FOLLOW")
    cur_km = 0.0

    for i in range(1, len(points)):
        lbl = simplify_place_for_ticker(points[i].get("place", "")) or "<MISSING>"
        mode = "FLIGHT" if points[i].get("mode") == "flight" else ("AUTO-PLOT" if auto_flags[i] else "FOLLOW")
        d = seg_dists[i]
        same_city = (
            lbl == cur_label
            or lbl == "<MISSING>"
            or cur_label == "<MISSING>"
            or lbl.split(",")[-1].strip() == cur_label.split(",")[-1].strip()
        )
        # Only split on FLIGHT transitions, or on a real city/place change after >= 5 km
        flight_change = (mode == "FLIGHT") != (cur_mode == "FLIGHT")
        if flight_change or (not same_city and cur_km >= 5.0):
            blocks.append({
                "i0": cur_start,
                "i1": i - 1,
                "label": cur_label,
                "mode": cur_mode,
                "km": cur_km,
                "auto_pts": sum(1 for k in range(cur_start, i) if auto_flags[k]),
            })
            cur_start = i
            cur_label = lbl
            cur_mode = mode
            cur_km = d
        else:
            cur_km += d
            if cur_label == "<MISSING>" and lbl != "<MISSING>":
                cur_label = lbl
    blocks.append({
        "i0": cur_start,
        "i1": len(points) - 1,
        "label": cur_label,
        "mode": cur_mode,
        "km": cur_km,
        "auto_pts": sum(1 for k in range(cur_start, len(points)) if auto_flags[k]),
    })
    for b in blocks:
        if b["mode"] != "FLIGHT":
            b["mode"] = "AUTO-PLOT" if b["auto_pts"] > (b["i1"] - b["i0"] + 1) * 0.4 else "FOLLOW"
    return blocks


def maybe_review_and_edit_trips(prep, year):
    ans = input("\n[Optional] Review & edit trips / missing place names / auto-plot blocks? [y/N] (default N): ").strip().lower()
    if ans != "y":
        return prep

    points = prep["points"]
    while True:
        blocks = _build_trip_blocks(points, prep["seg_dists"], prep["auto_reel"])
        print("\n" + "-" * 72)
        print(f"  TRIP SUMMARY ({len(blocks)} blocks from {len(points):,} GPS points)")
        print("-" * 72)
        for bi, b in enumerate(blocks, start=1):
            d0 = points[b["i0"]]["dt"].strftime("%b %d")
            d1 = points[b["i1"]]["dt"].strftime("%b %d")
            dates = d0 if d0 == d1 else f"{d0}-{d1}"
            print(f"  [{bi:>2}] {dates:<13} | {b['label']:<26} | {b['km']:>7,.0f} km | {b['mode']}")
        print("-" * 72)
        print("  Commands:  r <#> <New Name>  (rename)  |  t <#>  (toggle AUTO-PLOT/FOLLOW)")
        print("             s  (save cleaned JSON)       |  Enter  (done, continue)")
        cmd = input("  > ").strip()
        if not cmd:
            break
        if cmd.lower() == "s":
            save_dir = DATA_DIR if os.path.isdir(DATA_DIR) else BASE_DIR
            out_json = os.path.join(save_dir, "merged_timeline_clean.json")
            total_km = prep["cum_km"][-1]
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
        parts = cmd.split(None, 2)
        if len(parts) >= 2 and parts[1].isdigit():
            idx_b = int(parts[1]) - 1
            if 0 <= idx_b < len(blocks):
                blk = blocks[idx_b]
                if parts[0].lower() == "r" and len(parts) == 3:
                    new_name = parts[2].strip()
                    for j in range(blk["i0"], blk["i1"] + 1):
                        points[j]["place"] = new_name
                    prep = prepare_timeline_render_data(points)
                    points = prep["points"]
                    print(f"  Renamed block {idx_b + 1} -> '{new_name}'")
                elif parts[0].lower() == "t":
                    if blk["mode"] == "FLIGHT":
                        print("  Flight blocks always use Airplane mode.")
                    else:
                        new_val = (blk["mode"] != "AUTO-PLOT")
                        for j in range(blk["i0"], blk["i1"] + 1):
                            points[j]["auto_plot_override"] = new_val
                        prep = prepare_timeline_render_data(points)
                        points = prep["points"]
                        print(f"  Toggled block {idx_b + 1} -> {'AUTO-PLOT' if new_val else 'FOLLOW'}")
    return prep


def render_video(points, year, cfg, prep=None):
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
    points = prep["points"]
    pins = prep["pins"]
    osm_landmarks = prep["osm_landmarks"] if cfg["show_labels"] else []
    seg_dists = prep["seg_dists"]
    cum_km = prep["cum_km"]
    wm = cfg.get("weight_mode", "reel")
    weights = prep["weights_scenic"] if wm == "scenic" else (prep["weights_balanced"] if wm == "balanced" else prep["weights_reel"])
    auto_flags = prep["auto_scenic"] if wm == "scenic" else (prep["auto_balanced"] if wm == "balanced" else prep["auto_reel"])

    z_off = cfg.get("zoom_offset", 1.15)
    raw_zooms = []
    n_pts = len(points)
    for i in range(n_pts):
        lo_w = max(0, i - 12)
        hi_w = min(n_pts, i + 48)
        has_flight = any(points[j].get("mode") == "flight" for j in range(lo_w, hi_w))
        if has_flight:
            z = 6.7 + min(0.3, z_off * 0.25)
        else:
            win_lats = [points[j]["lat"] for j in range(lo_w, hi_w)]
            win_lons = [points[j]["lon"] for j in range(lo_w, hi_w)]
            span_deg = max(max(win_lats) - min(win_lats), max(win_lons) - min(win_lons))
            local_km = sum(seg_dists[lo_w:hi_w])
            if span_deg > 1.8 or local_km > 180:
                z = 7.4 + min(0.4, z_off * 0.3)
            elif span_deg > 0.65 or local_km > 65:
                z = 8.9 + z_off * 0.6
            elif local_km > 24:
                z = 10.5 + z_off * 0.8
            elif local_km > 8:
                z = 11.7 + z_off
            else:
                z = 12.8 + z_off
        raw_zooms.append(max(5.5, min(14.3, z)))
    k = 48
    pad = [raw_zooms[0]] * k + raw_zooms + [raw_zooms[-1]] * k
    smooth_zooms = [sum(pad[i:i + 2 * k + 1]) / (2 * k + 1) for i in range(len(raw_zooms))]

    active_months = sorted({p["dt"].month for p in points})
    unique_places = sorted({
        p["place"] for p in points
        if p["place"] and not any(rw in p["place"].lower() for rw in ROAD_KEYWORDS)
    })

    start_p = points[0]
    farthest_p = max(points, key=lambda p: haversine_km(start_p["lat"], start_p["lon"], p["lat"], p["lon"]))
    max_reach_km = haversine_km(start_p["lat"], start_p["lon"], farthest_p["lat"], farthest_p["lon"])
    farthest_label = simplify_place_for_ticker(farthest_p["place"]) or f"{int(round(max_reach_km)):,} KM AWAY"

    total_w = max(weights[-1], 1e-6)
    total_km = cum_km[-1]

    lats = [p["lat"] for p in points]
    lons = [p["lon"] for p in points]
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

    # Precompute steady city framing (centroid & zoom) for each AUTO-PLOT batch
    auto_batch_cam = {}
    bi = 0
    while bi < len(points):
        if auto_flags[bi]:
            bj = bi
            while bj < len(points) and auto_flags[bj]:
                bj += 1
            b_lats = [points[k]["lat"] for k in range(bi, bj)]
            b_lons = [points[k]["lon"] for k in range(bi, bj)]
            b_clat = (min(b_lats) + max(b_lats)) / 2.0
            b_clon = (min(b_lons) + max(b_lons)) / 2.0
            lat_sp = max(max(b_lats) - min(b_lats), 0.04)
            lon_sp = max(max(b_lons) - min(b_lons), 0.04)
            fit_z = min(
                12.1 + 0.3 * z_off,
                max(8.5, math.log2(360.0 / (lon_sp * 2.2)), math.log2(180.0 / (lat_sp * 2.2)) - 0.2),
            )
            cam_info = (b_clat, b_clon, fit_z)
            for k_idx in range(bi, bj):
                auto_batch_cam[k_idx] = cam_info
            bi = bj
        else:
            bi += 1

    start_w = 0.0
    start_idx = 0
    if cfg.get("test_mode"):
        start_w, start_idx = find_best_window(points, weights, cum_km, pins, full_main_frames, main_frames, auto_flags=auto_flags)
        end_w = min(total_w, start_w + (main_frames / max(full_main_frames, 1)) * total_w)
        end_idx = min(int(np.searchsorted(weights, end_w, side="right")), len(points) - 1)
        print(
            f"\n  Selected best 20s highlight: "
            f"{points[start_idx]['dt'].strftime('%b %d')} - {points[end_idx]['dt'].strftime('%b %d')} "
            f"({int(round(cum_km[end_idx] - cum_km[start_idx])):,} km at exact full-video speed)"
        )

    total_sec = total_frames / FPS
    print(f"\n[Step 3/4] Rendering {total_frames:,} frames ({total_sec:.1f}s @ {W}x{H})...")

    vignette = make_vignette(W, H)
    black_img = Image.new("RGB", (W, H), (0, 0, 0))

    font_km = load_font(86 * S, bold=True)
    font_date = load_font(33 * S, bold=True)
    font_month = load_font(23 * S, bold=True)
    font_place = load_font(42 * S, bold=True)
    font_pin = load_font(22 * S, bold=True)
    font_osm_city = load_font(22 * S, bold=True)
    font_osm_sub = load_font(18 * S, bold=False)
    font_tag = load_font(34 * S, bold=True)
    font_intro_yr = load_font(96 * S, bold=True)
    font_intro_title = load_font(44 * S, bold=True)
    font_eyebrow = load_font(28 * S, bold=True)
    font_stat_lbl = load_font(24 * S, bold=False)
    font_stat_val = load_font(42 * S, bold=True)
    font_credit = load_font(17 * S, bold=False)

    # Frame-exact SFX synthesis
    sfx_wav_path = None
    if cfg.get("use_sfx"):
        ping_times = precompute_exact_pin_arrival_times(
            points, weights, pins, start_w, start_idx, intro_frames, main_frames, full_main_frames, FPS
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
    ffmpeg_cmd = [
        ffmpeg_exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
    ]
    fade_out = max(0.5, total_sec - 2.5)
    v_crf = "23" if cfg.get("quick_draft") else "17"
    v_preset = "ultrafast" if cfg.get("quick_draft") else "medium"
    if cfg["music_file"] and sfx_wav_path:
        ffmpeg_cmd += [
            "-stream_loop", "-1", "-i", cfg["music_file"],
            "-i", sfx_wav_path,
            "-filter_complex",
            f"[1:a]volume=0.82,afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out:.2f}:d=2.5[m];"
            f"[2:a]volume=0.85[s];[m][s]amix=inputs=2:duration=shortest:normalize=0[aout]",
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", v_crf, "-preset", v_preset,
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", cfg["out_path"],
        ]
    elif cfg["music_file"]:
        ffmpeg_cmd += [
            "-stream_loop", "-1", "-i", cfg["music_file"],
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", v_crf, "-preset", v_preset,
            "-c:a", "aac", "-b:a", "192k",
            "-af", f"afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out:.2f}:d=2.5",
            "-shortest", cfg["out_path"],
        ]
    elif sfx_wav_path:
        ffmpeg_cmd += [
            "-i", sfx_wav_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", v_crf, "-preset", v_preset,
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", cfg["out_path"],
        ]
    else:
        ffmpeg_cmd += [
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", v_crf, "-preset", v_preset,
            cfg["out_path"],
        ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    cam_lat, cam_lon, cam_zoom = points[start_idx]["lat"], points[start_idx]["lon"], smooth_zooms[start_idx]
    cam_tlat, cam_tlon, cam_tzoom = cam_lat, cam_lon, cam_zoom
    cam_vlat, cam_vlon, cam_vzoom = 0.0, 0.0, 0.0
    prev_dot_lat, prev_dot_lon = cam_lat, cam_lon
    heading_deg = 0.0
    if start_idx + 1 < len(points):
        heading_deg = bearing_deg(
            points[start_idx]["lat"], points[start_idx]["lon"],
            points[start_idx + 1]["lat"], points[start_idx + 1]["lon"],
        )
    car_sprite = make_car_sprite(int(round(44 * S)))
    plane_sprite = make_airplane_sprite(int(round(58 * S)))
    idx = start_idx
    trail = []
    pin_arrival_frame = {}

    # Debounced, non-overlapping bottom-middle place ticker state
    disp_place = simplify_place_for_ticker(points[start_idx]["place"])
    next_place = ""
    place_last_change_f = -999
    place_trans_prog = 1.0  # 0..0.45 fades out old, 0.45..1.0 fades in new (ZERO overlap!)
    place_trans_step = 1.0 / max(1, int(0.55 * FPS))
    min_place_hold_frames = int(1.35 * FPS)

    t0 = time.time()
    first_map_rgb = render_map_bg(cam_lat, cam_lon, cam_zoom, W, H, session, cfg["show_labels"]) if intro_frames > 0 else None

    for g_f in range(total_frames):
        if g_f < intro_frames:
            intro_rgb = render_intro_frame(
                g_f, intro_frames, W, H, S, year, cfg["tagline"], first_map_rgb, font_intro_yr, font_intro_title, font_eyebrow
            )
            proc.stdin.write(intro_rgb.tobytes())
            if g_f % 5 == 0 or g_f == total_frames - 1:
                print_progress(g_f + 1, total_frames, t0, prefix="Rendering ")
            continue

        f = g_f - intro_frames

        if f < main_frames:
            target_w = min(total_w, start_w + (f / max(full_main_frames - 1, 1)) * total_w)
            while idx < len(points) - 2 and weights[idx + 1] < target_w:
                idx += 1
            seg_w = max(weights[idx + 1] - weights[idx], 1e-6)
            t = max(0.0, min(1.0, (target_w - weights[idx]) / seg_w))

            dot_lat = points[idx]["lat"] + t * (points[idx + 1]["lat"] - points[idx]["lat"])
            dot_lon = points[idx]["lon"] + t * (points[idx + 1]["lon"] - points[idx]["lon"])
            cur_km = cum_km[idx] + t * (cum_km[idx + 1] - cum_km[idx])
            cur_dt = points[idx]["dt"]
            cur_place = simplify_place_for_ticker(points[idx]["place"])

            target_zoom = smooth_zooms[idx] + t * (smooth_zooms[idx + 1] - smooth_zooms[idx])

            v_lat = dot_lat - prev_dot_lat
            v_lon = dot_lon - prev_dot_lon
            step_km = haversine_km(prev_dot_lat, prev_dot_lon, dot_lat, dot_lon)
            prev_dot_lat, prev_dot_lon = dot_lat, dot_lon

            if step_km > 0.004:
                raw_h = bearing_deg(dot_lat - v_lat, dot_lon - v_lon, dot_lat, dot_lon)
                diff_h = ((raw_h - heading_deg + 180.0) % 360.0) - 180.0
                heading_deg = (heading_deg + diff_h * 0.25) % 360.0

            is_flying = (points[idx].get("mode") == "flight") or (points[min(idx + 1, len(points) - 1)].get("mode") == "flight")
            is_auto_now = bool(auto_flags[idx])

            if is_auto_now and idx in auto_batch_cam:
                # Hold steady city framing during background AUTO-PLOT,
                # gently nudging only if batch/pointer drifts toward viewport edge.
                b_clat, b_clon, b_zoom = auto_batch_cam[idx]
                cx_cur, cy_cur = latlon_to_world(cam_tlat, cam_tlon, cam_tzoom)
                wx_d, wy_d = latlon_to_world(dot_lat, dot_lon, cam_tzoom)
                off_x = abs(wx_d - cx_cur) / (W * 0.5)
                off_y = abs(wy_d - cy_cur) / (H * 0.5)
                if off_x > 0.72 or off_y > 0.72:
                    cam_tlat += (dot_lat - cam_tlat) * 0.08
                    cam_tlon += (dot_lon - cam_tlon) * 0.08
                elif abs(b_clat - cam_tlat) > 0.15 or abs(b_clon - cam_tlon) > 0.15:
                    cam_tlat += (b_clat - cam_tlat) * 0.03
                    cam_tlon += (b_clon - cam_tlon) * 0.03
                if b_zoom < cam_tzoom - 0.35:
                    cam_tzoom += (b_zoom - cam_tzoom) * 0.03
            else:
                # Smooth proportional deadzone + gradual highway/flight look-ahead (zero bang-bang jerks!)
                cx_cur, cy_cur = latlon_to_world(cam_tlat, cam_tlon, cam_zoom)
                wx_dot, wy_dot = latlon_to_world(dot_lat, dot_lon, cam_zoom)
                px_dot = wx_dot - cx_cur + W / 2.0
                py_dot = wy_dot - cy_cur + H / 2.0

                nx = (px_dot - W * 0.5) / (W * 0.5)
                ny = (py_dot - H * 0.5) / (H * 0.5)
                # Inner 44% of screen is 100% locked; smoothly ramps beyond 44%
                ex_x = max(0.0, (abs(nx) - 0.44) / 0.56)
                ex_y = max(0.0, (abs(ny) - 0.42) / 0.58)
                edge_pull = min(1.0, max(ex_x, ex_y) ** 1.6)

                # Smooth ramp for fast highway/flight movement (no binary step_km > 0.65 switch)
                speed_pull = 1.0 if is_flying else min(1.0, max(0.0, (step_km - 0.35) / 1.8))
                speed_pull = speed_pull * speed_pull * (3.0 - 2.0 * speed_pull)
                follow_pull = max(edge_pull, speed_pull)

                if follow_pull > 0.001:
                    lead_mult = 4.5 * speed_pull
                    max_lead_deg = 0.11 * (2.0 ** (10.5 - cam_zoom))
                    l_lat = max(-max_lead_deg, min(max_lead_deg, v_lat * lead_mult))
                    l_lon = max(-max_lead_deg, min(max_lead_deg, v_lon * lead_mult))
                    cam_tlat += ((dot_lat + l_lat) - cam_tlat) * (0.14 * follow_pull)
                    cam_tlon += ((dot_lon + l_lon) - cam_tlon) * (0.14 * follow_pull)

                if abs(target_zoom - cam_tzoom) > 0.32 or is_flying or step_km > 4.0:
                    cam_tzoom += (target_zoom - cam_tzoom) * (0.09 if (is_flying or step_km > 4.0) else 0.035)

            # 2nd-order critically-damped gimbal filter (vel starts at 0, glides, settles smoothly)
            cam_vlat = cam_vlat * 0.78 + (cam_tlat - cam_lat) * 0.055
            cam_vlon = cam_vlon * 0.78 + (cam_tlon - cam_lon) * 0.055
            cam_vzoom = cam_vzoom * 0.84 + (cam_tzoom - cam_zoom) * 0.025
            cam_lat += cam_vlat
            cam_lon += cam_vlon
            cam_zoom += cam_vzoom
            drawn_upto = idx

            # Debounced place transition (only switch after holding current main area >= 1.35s)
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
            ot = (f - main_frames) / max(outro_frames - 1, 1)
            ease = 1 - (1 - ot) ** 3
            # Zoom out first, then pan smoothly to full-route center (avoids flying across street zoom)
            zoom_pull = 0.08 + 0.14 * ease
            pan_pull = (0.02 + 0.12 * (ease ** 1.6))
            cam_tzoom += (outro_zoom - cam_tzoom) * zoom_pull
            cam_tlat += (all_clat - cam_tlat) * pan_pull
            cam_tlon += (all_clon - cam_tlon) * pan_pull
            cam_vlat = cam_vlat * 0.76 + (cam_tlat - cam_lat) * 0.07
            cam_vlon = cam_vlon * 0.76 + (cam_tlon - cam_lon) * 0.07
            cam_vzoom = cam_vzoom * 0.78 + (cam_tzoom - cam_zoom) * 0.06
            cam_lat += cam_vlat
            cam_lon += cam_vlon
            cam_zoom += cam_vzoom
            dot_lat, dot_lon = points[-1]["lat"], points[-1]["lon"]
            cur_km = total_km
            cur_dt = points[-1]["dt"]
            drawn_upto = len(points) - 1

        trail.append((dot_lat, dot_lon))
        if len(trail) > 20:
            trail.pop(0)

        frame = render_map_bg(cam_lat, cam_lon, cam_zoom, W, H, session, cfg["show_labels"]).convert("RGBA")
        route_halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        route_mid = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        route_hot = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        h_draw = ImageDraw.Draw(route_halo)
        m_draw = ImageDraw.Draw(route_mid)
        hot_draw = ImageDraw.Draw(route_hot)

        cx, cy = latlon_to_world(cam_lat, cam_lon, cam_zoom)

        def to_px(lat, lon):
            wx, wy = latlon_to_world(lat, lon, cam_zoom)
            return (wx - cx + W / 2.0, wy - cy + H / 2.0)

        w_halo = max(6, int(16 * S))
        w_mid = max(3, int(6 * S))
        w_hot = max(1, int(2 * S))

        for i in range(1, drawn_upto + 1):
            p1, p2 = points[i - 1], points[i]
            x1, y1 = to_px(p1["lat"], p1["lon"])
            x2, y2 = to_px(p2["lat"], p2["lon"])
            if max(x1, x2) < -60 or min(x1, x2) > W + 60 or max(y1, y2) < -60 or min(y1, y2) > H + 60:
                continue
            seg_is_flight = (p2.get("mode") == "flight")
            seg_is_auto = bool(auto_flags[i])
            col = (140, 235, 255) if seg_is_flight else MONTH_COLORS[p2["dt"].month - 1]
            age = drawn_upto - i
            recent = (f >= main_frames) or (age < 240)
            if seg_is_flight:
                h_draw.line([(x1, y1), (x2, y2)], fill=(*col, 110 if recent else 45), width=w_halo)
                if i % 2 == 1:
                    m_draw.line([(x1, y1), (x2, y2)], fill=(220, 248, 255, 235 if recent else 125), width=max(2, int(4 * S)))
            elif seg_is_auto:
                # Subtle background auto-plotted routes (softer than pointer-followed key routes)
                h_draw.line([(x1, y1), (x2, y2)], fill=(*col, 62 if recent else 35), width=max(4, int(10 * S)))
                m_draw.line([(x1, y1), (x2, y2)], fill=(*col, 145 if recent else 90), width=max(2, int(3.5 * S)))
            else:
                h_draw.line([(x1, y1), (x2, y2)], fill=(*col, 130 if recent else 55), width=w_halo)
                m_draw.line([(x1, y1), (x2, y2)], fill=(*col, 245 if recent else 130), width=w_mid)
                if recent and (f >= main_frames or age < 110):
                    hot_col = (min(255, col[0] + 120), min(255, col[1] + 120), min(255, col[2] + 120), 215)
                    hot_draw.line([(x1, y1), (x2, y2)], fill=hot_col, width=w_hot)

        if f < main_frames:
            sx, sy = to_px(points[drawn_upto]["lat"], points[drawn_upto]["lon"])
            dx, dy = to_px(dot_lat, dot_lon)
            col = MONTH_COLORS[cur_dt.month - 1]
            h_draw.line([(sx, sy), (dx, dy)], fill=(*col, 175), width=w_halo + 2)
            m_draw.line([(sx, sy), (dx, dy)], fill=(*col, 255), width=w_mid + 1)
            hot_draw.line([(sx, sy), (dx, dy)], fill=(255, 255, 255, 245), width=w_hot + 1)
        else:
            dx, dy = to_px(dot_lat, dot_lon)

        frame = Image.alpha_composite(frame, route_halo.filter(ImageFilter.GaussianBlur(max(3, int(7 * S)))))
        frame = Image.alpha_composite(frame, route_mid)
        frame = Image.alpha_composite(frame, route_hot)

        # --- LAYER: VISITED PINS (priority) + NEARBY OSM CITIES/LANDMARKS (collision-checked) ---
        placed_boxes = []
        pin_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(pin_layer)

        # 1. Visited destination pins with ripples (drawn first so they always win label space)
        for pl_key, info in pins.items():
            if drawn_upto >= info["hit_idx"]:
                if pl_key not in pin_arrival_frame:
                    pin_arrival_frame[pl_key] = f
                px, py = to_px(info["lat"], info["lon"])
                if 35 * S < px < W - 35 * S and 255 * S < py < H - 255 * S:
                    elapsed_f = f - pin_arrival_frame[pl_key]

                    burst_len = int(1.5 * FPS)
                    if elapsed_f < burst_len:
                        prog = elapsed_f / burst_len
                        ease_r = 1 - (1 - prog) ** 2.4
                        rr = (8 + 74 * ease_r) * S
                        ra = int(235 * (1 - prog) ** 1.4)
                        pdraw.ellipse((px - rr, py - rr, px + rr, py + rr), outline=(255, 232, 130, ra), width=max(2, int(3 * S)))

                    cycle_len = int(3.6 * FPS)
                    c_prog = (elapsed_f % cycle_len) / int(1.6 * FPS)
                    if c_prog < 1.0:
                        rr2 = (8 + 44 * (1 - (1 - c_prog) ** 2)) * S
                        ra2 = int(150 * (1 - c_prog) ** 1.5)
                        pdraw.ellipse((px - rr2, py - rr2, px + rr2, py + rr2), outline=(255, 255, 255, ra2), width=max(1, int(2 * S)))

                    pdraw.ellipse((px - 6 * S, py - 6 * S, px + 6 * S, py + 6 * S), fill=(255, 224, 102, 250), outline=(255, 255, 255, 230), width=max(1, int(2 * S)))

                    # Try 4 anchor positions (right, left, above, below) so visited places aren't dropped
                    tb0 = pdraw.textbbox((0, 0), info["label"], font=font_pin)
                    tw_p, th_p = tb0[2] - tb0[0], tb0[3] - tb0[1]
                    candidates = [
                        (px + 13 * S, py - th_p * 0.5),
                        (px - 13 * S - tw_p, py - th_p * 0.5),
                        (px - tw_p * 0.5, py - 14 * S - th_p),
                        (px - tw_p * 0.5, py + 12 * S),
                    ]
                    for tx, ty in candidates:
                        if tx < 20 * S or tx + tw_p > W - 20 * S:
                            continue
                        tb = pdraw.textbbox((tx, ty), info["label"], font=font_pin)
                        if not any(boxes_overlap(tb, b, pad=int(12 * S)) for b in placed_boxes):
                            pdraw.text((tx, ty), info["label"], font=font_pin, fill=(255, 255, 255, 250), stroke_width=max(2, int(2.5 * S)), stroke_fill=(0, 0, 0, 215))
                            placed_boxes.append(tb)
                            break

        # 2. Nearby major cities / towns / airports from OpenStreetMap (even if not visited)
        if osm_landmarks:
            osm_drawn = 0
            for lm in osm_landmarks:
                tier = lm["tier"]
                if tier == 2 and cam_zoom < 7.8:
                    continue
                if tier == 3 and cam_zoom < 11.2:
                    continue
                px, py = to_px(lm["lat"], lm["lon"])
                if not (40 * S < px < W - 40 * S and 255 * S < py < H - 255 * S):
                    continue
                fnt = font_osm_city if tier == 1 else font_osm_sub
                lbl = lm["name"].upper() if tier == 1 else lm["name"]
                tb0 = pdraw.textbbox((0, 0), lbl, font=fnt)
                tw_o, th_o = tb0[2] - tb0[0], tb0[3] - tb0[1]
                # Center label cleanly above the city/airport dot, with below/right fallback
                placed_lm = False
                for ox, oy in [
                    (px - tw_o * 0.5, py - 10 * S - th_o),
                    (px - tw_o * 0.5, py + 8 * S),
                    (px + 9 * S, py - th_o * 0.5),
                ]:
                    if ox < 20 * S or ox + tw_o > W - 20 * S:
                        continue
                    tb = pdraw.textbbox((ox, oy), lbl, font=fnt)
                    if not any(boxes_overlap(tb, b, pad=int(12 * S)) for b in placed_boxes):
                        dot_r = 3.5 * S if tier == 1 else 2.5 * S
                        pdraw.ellipse((px - dot_r, py - dot_r, px + dot_r, py + dot_r), fill=(215, 232, 250, 210), outline=(0, 0, 0, 160), width=1)
                        col = (225, 238, 252, 215) if tier == 1 else (195, 210, 225, 175)
                        pdraw.text((ox, oy), lbl, font=fnt, fill=col, stroke_width=max(1, int(2 * S)), stroke_fill=(0, 0, 0, 175))
                        placed_boxes.append(tb)
                        placed_lm = True
                        break
                if placed_lm:
                    osm_drawn += 1
                    if osm_drawn >= 16:
                        break

        frame = Image.alpha_composite(frame, pin_layer)

        is_auto_plot_now = (f < main_frames) and bool(auto_flags[idx])
        is_flying_now = (f < main_frames) and (
            points[idx].get("mode") == "flight" or points[min(idx + 1, len(points) - 1)].get("mode") == "flight"
        )

        # Comet trail + Car / Airplane pointer symbol (hidden during subtle auto-plot montage)
        if not is_auto_plot_now:
            dot_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ddraw = ImageDraw.Draw(dot_layer)
            if f < main_frames and len(trail) > 1:
                for ti, (tlat, tlon) in enumerate(trail[:-1]):
                    tx, ty = to_px(tlat, tlon)
                    frac = (ti + 1) / len(trail)
                    rad = max(2, int((2 + 6 * frac) * S))
                    ddraw.ellipse((tx - rad, ty - rad, tx + rad, ty + rad), fill=(255, 255, 255, int(130 * (frac ** 2))))
            frame = Image.alpha_composite(frame, dot_layer.filter(ImageFilter.GaussianBlur(max(2, int(7 * S)))))

            icon_base = plane_sprite if is_flying_now else car_sprite
            rot_icon = icon_base.rotate(-heading_deg, resample=Image.BICUBIC, expand=True)
            ix = int(round(dx - rot_icon.width / 2.0))
            iy = int(round(dy - rot_icon.height / 2.0))
            frame.alpha_composite(rot_icon, (ix, iy))
        elif f < main_frames:
            # Subtle soft spark at the leading edge while routes auto-plot by date/time
            spark = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            sr = 10 * S
            ImageDraw.Draw(spark).ellipse((dx - sr, dy - sr, dx + sr, dy + sr), fill=(255, 255, 255, 165))
            frame = Image.alpha_composite(frame, spark.filter(ImageFilter.GaussianBlur(max(2, int(5 * S)))))

        frame = Image.alpha_composite(frame, vignette)

        # Top-Middle HUD: Date + Whole-Number KM + Month Strip (frameless)
        frame = draw_centered_shadow_text(frame, int(76 * S), cur_dt.strftime("%B %d, %Y").upper(), font_date, fill=(205, 230, 255, 255), stroke=max(1, int(2 * S)))
        frame = draw_centered_shadow_text(frame, int(116 * S), f"{int(round(cur_km)):,} KM", font_km, fill=(255, 255, 255, 255), stroke=max(1, int(2 * S)))

        mdraw = ImageDraw.Draw(frame)
        m_spacing = int(78 * S)
        start_x = (W - (len(active_months) - 1) * m_spacing) // 2
        my = int(218 * S)
        for mi, m_num in enumerate(active_months):
            mx = start_x + mi * m_spacing
            is_cur = (m_num == cur_dt.month) and (f < main_frames)
            col = (*MONTH_COLORS[m_num - 1], 255) if is_cur else (180, 190, 205, 125)
            txt = MONTH_ABBR[m_num - 1]
            tb = mdraw.textbbox((0, 0), txt, font=font_month)
            tw = tb[2] - tb[0]
            mdraw.text((mx - tw // 2, my), txt, font=font_month, fill=col, stroke_width=1, stroke_fill=(0, 0, 0, 140))
            if is_cur:
                mdraw.rounded_rectangle((mx - tw // 2, my + int(28 * S), mx + tw // 2, my + int(32 * S)), radius=2, fill=col)

        # Opening subtitle below month strip (only if black-screen intro was turned off)
        if not cfg.get("use_intro_outro") and f < int(3.8 * FPS):
            alpha = int(255 * min(1.0, (3.8 * FPS - f) / (0.9 * FPS)))
            frame = draw_centered_shadow_text(frame, int(272 * S), cfg["tagline"].upper(), font_tag, fill=(225, 240, 255, alpha), shadow_alpha=int(alpha * 0.85), stroke=max(1, int(2 * S)))

        # Bottom-Middle Live Location (clean fade-out -> fade-in, ZERO overlap) OR Outro Stats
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
                    frame = draw_centered_shadow_text(frame, y_p, disp_place.upper(), font_place, fill=(255, 255, 255, a_p), shadow_alpha=int(a_p * 0.85), stroke=max(1, int(2 * S)))
        else:
            fade_in = min(1.0, (f - main_frames) / max(1.1 * FPS, 1))
            a = int(255 * fade_in)
            frame = draw_centered_shadow_text(frame, H - int(320 * S), f"{year} TRAVEL RECAP", font_date, fill=(200, 230, 255, a), shadow_alpha=int(a * 0.85))
            summary = f"{int(round(total_km)):,} KM  •  {len(unique_places)} AREAS VISITED" if unique_places else f"{int(round(total_km)):,} KM TRAVELED"
            frame = draw_centered_shadow_text(frame, H - int(265 * S), summary, font_stat_val, fill=(255, 255, 255, a), shadow_alpha=int(a * 0.85))
            frame = draw_centered_shadow_text(frame, H - int(195 * S), f"FARTHEST DESTINATION: {farthest_label.upper()}", font_stat_lbl, fill=(225, 235, 245, a), shadow_alpha=int(a * 0.85))

        ImageDraw.Draw(frame).text((int(24 * S), H - int(36 * S)), EOX_CREDIT, font=font_credit, fill=(205, 205, 205, 165))

        out_rgb = frame.convert("RGB")

        if cfg.get("use_intro_outro") and f >= main_frames:
            fade_frames = int(1.2 * FPS)
            rem = (main_frames + outro_frames - 1) - f
            if rem < fade_frames:
                blk_amt = 1.0 - (rem / max(fade_frames, 1))
                out_rgb = Image.blend(out_rgb, black_img, blk_amt * blk_amt)

        proc.stdin.write(out_rgb.tobytes())
        if g_f % 5 == 0 or g_f == total_frames - 1:
            print_progress(g_f + 1, total_frames, t0, prefix="Rendering ")

    print("\n\n[Step 4/4] Finalizing MP4 encoding...")
    proc.stdin.close()
    proc.wait()
    if sfx_wav_path and os.path.exists(sfx_wav_path):
        try:
            os.remove(sfx_wav_path)
        except Exception:
            pass

    if proc.returncode == 0:
        size_mb = os.path.getsize(cfg["out_path"]) / (1024 * 1024)
        print(f"  Done! Saved: {cfg['out_path']} ({size_mb:.1f} MB)")
        print(f"  Total time : {fmt_eta(time.time() - t0)}\n")
    else:
        print("  FFmpeg encountered an error while finalizing the video.")


if __name__ == "__main__":
    os.system("cls" if os.name == "nt" else "clear")
    print("=" * 60)
    print("          TRAVEL TIMELINE VIDEO GENERATOR")
    print("=" * 60 + "\n")

    all_jsons = find_json_files()
    chosen_jsons, merged_flag = select_json_files(all_jsons)
    pts, yr = load_timeline_points(chosen_jsons)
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
