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
    parts = [p.strip() for p in val.replace("°", "").strip().split(",")]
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
    # Shorten long airport / compound names cleanly
    s = s.replace("International Airport", "Airport")
    if " / " in s:
        s = s.split(" / ")[0].strip() + ("," + s.split(",", 1)[1] if "," in s else "")
    return s


def find_json_files():
    files = sorted(glob.glob(os.path.join(BASE_DIR, "*.json")))
    if not files:
        raise FileNotFoundError(f"No .json files found in '{BASE_DIR}'")
    return files


def select_json_files(json_files):
    if len(json_files) == 1:
        print(f"Found 1 JSON file: {os.path.basename(json_files[0])}")
        return json_files, False

    print(f"Found {len(json_files)} JSON files in this folder:")
    print("   [0] Merge ALL JSON files into one timeline (Recommended)")
    for i, jf in enumerate(json_files, start=1):
        size_kb = os.path.getsize(jf) / 1024.0
        print(f"   [{i}] {os.path.basename(jf)} ({size_kb:,.1f} KB)")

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
                    })
        elif "semanticSegments" in data:
            for seg in data.get("semanticSegments", []):
                for tp in seg.get("timelinePath", []):
                    pt = parse_latlng(tp.get("point"))
                    dt = parse_time(tp.get("time"))
                    if pt and dt:
                        all_pts.append({
                            "ts": dt.timestamp(),
                            "dt": dt,
                            "lat": pt[0],
                            "lon": pt[1],
                            "place": "",
                        })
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
                    })

    if not all_pts:
        raise ValueError("No valid GPS points found in the selected .json file(s).")

    all_pts.sort(key=lambda x: x["ts"])

    deduped = [all_pts[0]]
    for p in all_pts[1:]:
        prev = deduped[-1]
        dist = haversine_km(prev["lat"], prev["lon"], p["lat"], p["lon"])
        dt_hr = max((p["ts"] - prev["ts"]) / 3600.0, 1e-4)
        if abs(p["ts"] - prev["ts"]) < 2.0 and dist < 0.05:
            continue
        if dist < 0.03:
            continue
        if dist / dt_hr > 300 and dist < 250:
            continue
        deduped.append(p)

    if year_detected is None:
        year_detected = deduped[-1]["dt"].year

    print(f"  Loaded {len(deduped):,} points ({deduped[0]['dt'].strftime('%b %d')} - {deduped[-1]['dt'].strftime('%b %d, %Y')}).")
    return deduped, year_detected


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
            poly = fetch_osrm_road_route(prev, curr, session)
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
                    })
        routed.append(curr)

    print(f"\n  Snapped {snapped_count}/{len(gaps)} gaps to real roads -> {len(routed):,} total points.")

    if was_merged or snapped_count > 0:
        save_ans = input("  Save this cleaned/road-snapped timeline as 'merged_timeline_clean.json'? [Y/n] (default Y): ").strip().lower()
        if save_ans != "n":
            out_json = os.path.join(BASE_DIR, "merged_timeline_clean.json")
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

    key = hashlib.md5(f"{s_lat}_{w_lon}_{n_lat}_{e_lon}".encode()).hexdigest()[:10]
    cache_path = os.path.join(TILE_CACHE_DIR, f"osm_places_{key}.json")

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    print("  Fetching nearby cities & major landmarks from OpenStreetMap (cached once)...")
    query = f"""
    [out:json][timeout:20];
    (
      node["place"~"^(city|town|suburb)$"]["name"]({s_lat},{w_lon},{n_lat},{e_lon});
      node["aeroway"="aerodrome"]["iata"]["name"]({s_lat},{w_lon},{n_lat},{e_lon});
    );
    out body;
    """
    landmarks = []
    try:
        r = session.post(OVERPASS_URL, data={"data": query}, timeout=22)
        if r.status_code == 200:
            els = r.json().get("elements", [])
            seen_names = set()
            for el in els:
                tags = el.get("tags", {})
                name = (tags.get("name:en") or tags.get("name") or "").strip()
                if not name or len(name) > 26:
                    continue
                low = name.lower()
                if low in seen_names:
                    continue
                seen_names.add(low)
                ptype = tags.get("place", "airport" if tags.get("aeroway") else "suburb")
                # Tier: 1=city (always visible), 2=town/airport (visible z>=8.5), 3=suburb (visible z>=11.4)
                tier = 1 if ptype == "city" else (2 if ptype in ("town", "airport") else 3)
                landmarks.append({
                    "name": name,
                    "lat": float(el["lat"]),
                    "lon": float(el["lon"]),
                    "tier": tier,
                })
            # Sort higher importance first so collision avoidance favors cities > towns > suburbs
            landmarks.sort(key=lambda x: (x["tier"], x["name"]))
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(landmarks, f)
            print(f"  Cached {len(landmarks)} map cities & landmarks.")
    except Exception:
        print("  (Skipped OSM landmark fetch - using Esri map labels only.)")

    return landmarks


def auto_detect_pins(points, max_pins=14):
    """
    Improved destination detector:
    - Picks ALL meaningful visited places from the JSON (not blocked by broad city fallbacks).
    - Scores by dwell time + visit frequency + distance, and uses a small 2.5 km cluster radius
      so nearby major spots (e.g. Bahria Town, Askari 11, Mangla Dam, Dina, Airport, Margalla Hills)
      are all preserved. Screen-space collision avoidance prevents label overlap during rendering.
    """
    place_coords = defaultdict(list)
    place_dwell_min = defaultdict(float)
    first_seen = {}

    # Detect broad city names that also appear as ", <City>" suffixes (e.g. "Lahore", "Rawalpindi", "Islamabad")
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
        # Skip generic whole-city fallback if we have specific areas inside that city
        if "," not in pl and low in suffix_cities:
            continue
        place_coords[pl].append((p["lat"], p["lon"]))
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
        if len(coords) < 3:
            continue
        avg_lat = float(np.mean([c[0] for c in coords]))
        avg_lon = float(np.mean([c[1] for c in coords]))
        dist_from_origin = haversine_km(origin_lat, origin_lon, avg_lat, avg_lon)
        if dist_from_origin < 2.2:
            continue
        dwell_score = min(place_dwell_min[pl], 300.0) * 0.9
        dist_score = min(dist_from_origin, 260.0) * 0.55
        freq_score = min(len(coords), 35) * 2.0
        score = dwell_score + dist_score + freq_score
        scored.append((score, pl, avg_lat, avg_lon, first_seen[pl]))

    scored.sort(reverse=True)
    pins = {}
    selected_coords = []
    for _, pl, lat, lon, hit_idx in scored:
        if any(haversine_km(lat, lon, clat, clon) < 2.8 for clat, clon in selected_coords):
            continue
        short_label = simplify_place_for_ticker(pl).split(",")[0].strip()
        pins[pl] = {"label": short_label, "lat": lat, "lon": lon, "hit_idx": hit_idx}
        selected_coords.append((lat, lon))
        if len(pins) >= max_pins:
            break
    return pins


def compute_adaptive_weights(points, pin_hit_indices):
    """
    Smooth, natural pacing:
    - In cities & on sharp turns: deliberately slower so every corner & neighborhood is easy to follow.
    - On long, straight city-to-city highways: speed builds GRADUALLY (smoothed multiplier) up to ~3.2x faster.
    """
    n = len(points)
    seg_dists = [0.0] * n
    bearings = [0.0] * n
    turns = [0.0] * n

    for i in range(1, n):
        seg_dists[i] = haversine_km(
            points[i - 1]["lat"], points[i - 1]["lon"],
            points[i]["lat"], points[i]["lon"],
        )
        bearings[i] = bearing_deg(
            points[i - 1]["lat"], points[i - 1]["lon"],
            points[i]["lat"], points[i]["lon"],
        )
    for i in range(2, n):
        turns[i] = turn_angle_deg(bearings[i - 1], bearings[i])

    # Compute raw speed factor per point, then smooth widely so acceleration/deceleration is gradual
    raw_speed = [1.0] * n
    for i in range(1, n):
        lo, hi = max(1, i - 5), min(n, i + 6)
        local_span_km = sum(seg_dists[lo:hi])
        avg_turn = sum(turns[lo:hi]) / max(hi - lo, 1)
        sharp_turn = turns[i]

        # Slow down noticeably on sharp turns & dense city streets
        turn_brake = 1.0 + 1.35 * min(1.0, sharp_turn / 50.0) + 0.65 * min(1.0, avg_turn / 35.0)

        # Highway acceleration only when road is genuinely straight & long-distance
        straightness = max(0.0, 1.0 - (avg_turn / 22.0))
        stretch_factor = min(1.0, max(0.0, (local_span_km - 8.0) / 22.0))
        highway_boost = 1.0 + 2.4 * ((straightness * stretch_factor) ** 1.75)

        raw_speed[i] = highway_boost / turn_brake

    # Wide moving average so speed increases and decreases gradually (no sudden lurches)
    k = 10
    padded = [raw_speed[0]] * k + raw_speed + [raw_speed[-1]] * k
    smooth_speed = [sum(padded[i:i + 2 * k + 1]) / (2 * k + 1) for i in range(n)]

    cum_km = [0.0]
    weights = [0.0]
    for i in range(1, n):
        d = seg_dists[i]
        cum_km.append(cum_km[-1] + d)

        # Higher city floor (0.14) + gentler distance exponent (0.62) keeps city routes calm and readable
        base_w = (d ** 0.62) + 0.14
        seg_w = base_w / max(0.35, smooth_speed[i])
        beat_bonus = 2.6 if i in pin_hit_indices else 0.0
        weights.append(weights[-1] + seg_w + beat_bonus)

    return seg_dists, cum_km, weights


def ask_render_preferences(default_year):
    print("\n" + "-" * 60)
    print("VIDEO PREFERENCES (Press ENTER for Recommended)")
    print("-" * 60)

    # 1. Speed
    print("1. Video Speed / Pace (calm in cities & sharp turns, gradual speedup on highways):")
    print("   [1] Recommended  (~85s full  - smooth, easy to follow)")
    print("   [2] Slow         (~115s full - very relaxed, scenic detail)")
    print("   [3] Medium       (~65s full  - classic Reel length)")
    print("   [4] Fast         (~48s full  - energetic highlights)")
    sp = input("   Choose [1-4] (default 1): ").strip()
    speed_map = {"1": 76, "2": 105, "3": 56, "4": 40}
    speed_names = {"1": "Recommended", "2": "Slow", "3": "Medium", "4": "Fast"}
    full_main_sec = speed_map.get(sp, 76)
    speed_label = speed_names.get(sp, "Recommended")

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
    print("\n3. Render Mode (Always Full HD 1080x1920 @ 30 fps):")
    print("   [1] Full Video        (Complete timeline - Recommended)")
    print("   [2] Full Quality Test (Best 20s highlight at your exact chosen speed)")
    mode = input("   Choose [1-2] (default 1): ").strip()
    test_mode = (mode == "2")

    # 4. Intro / Outro
    io_in = input("\n4. Add cinematic black-screen intro & fade-out outro? [Y/n] (default Y): ").strip().lower()
    use_intro_outro = io_in != "n"
    intro_sec = 2.8 if use_intro_outro else 0.0

    if test_mode:
        render_main_sec = 14 if use_intro_outro else 16
        outro_sec = 3.2 if use_intro_outro else 4.0
        out_path = os.path.join(BASE_DIR, f"{default_year}_travel_test_20s_{speed_label.lower()}.mp4")
    else:
        render_main_sec = full_main_sec
        outro_sec = 7.0
        out_path = os.path.join(BASE_DIR, f"{default_year}_travel.mp4")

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
    print(f"  Intro    : {'Cinematic Fade-In' if use_intro_outro else 'None'} | Quality: 1080x1920 @ 30 fps")
    print(f"  Subtitle : {tagline}")
    print(f"  Labels   : {'On' if show_labels else 'Off'} | SFX: {'On' if use_sfx else 'Off'} | Music: {os.path.basename(music_file) if music_file else 'None'}")
    print("-" * 60)

    return {
        "full_main_sec": full_main_sec,
        "intro_sec": intro_sec,
        "main_sec": render_main_sec,
        "outro_sec": outro_sec,
        "use_intro_outro": use_intro_outro,
        "zoom_offset": zoom_offset,
        "test_mode": test_mode,
        "tagline": tagline,
        "show_labels": show_labels,
        "width": 1080,
        "height": 1920,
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


def find_best_window(points, weights, cum_km, pins, full_main_frames, clip_frames):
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

        score = len(places) * 18.0 + pin_hits * 28.0 + min(km_span, 350.0) * 0.35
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
        env = (np.sin(math.pi * t) ** 2.2)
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


def render_video(points, year, cfg):
    W, H, FPS = cfg["width"], cfg["height"], cfg["fps"]
    S = W / 1080.0
    intro_frames = int(round(cfg.get("intro_sec", 0.0) * FPS))
    full_main_frames = int(round(cfg.get("full_main_sec", cfg["main_sec"]) * FPS))
    main_frames = int(round(cfg["main_sec"] * FPS))
    outro_frames = int(round(cfg["outro_sec"] * FPS))
    total_frames = intro_frames + main_frames + outro_frames

    session = requests.Session()
    session.headers.update({"User-Agent": "TimelineVideoRenderer/6.0"})

    pins = auto_detect_pins(points, max_pins=14)
    pin_hit_indices = {info["hit_idx"] for info in pins.values()}
    osm_landmarks = fetch_osm_map_landmarks(points, session) if cfg["show_labels"] else []

    seg_dists, cum_km, weights = compute_adaptive_weights(points, pin_hit_indices)

    z_off = cfg.get("zoom_offset", 1.15)
    raw_zooms = []
    for i in range(len(points)):
        local_km = sum(seg_dists[max(0, i - 12):min(len(points), i + 13)])
        if local_km > 45:
            z = 9.7 + z_off
        elif local_km > 18:
            z = 10.7 + z_off
        elif local_km > 6:
            z = 11.8 + z_off
        else:
            z = 12.9 + z_off
        raw_zooms.append(max(5.5, min(14.5, z)))
    k = 28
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

    start_w = 0.0
    start_idx = 0
    if cfg.get("test_mode"):
        start_w, start_idx = find_best_window(points, weights, cum_km, pins, full_main_frames, main_frames)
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
    if cfg["music_file"] and sfx_wav_path:
        ffmpeg_cmd += [
            "-stream_loop", "-1", "-i", cfg["music_file"],
            "-i", sfx_wav_path,
            "-filter_complex",
            f"[1:a]volume=0.82,afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out:.2f}:d=2.5[m];"
            f"[2:a]volume=0.85[s];[m][s]amix=inputs=2:duration=shortest:normalize=0[aout]",
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", cfg["out_path"],
        ]
    elif cfg["music_file"]:
        ffmpeg_cmd += [
            "-stream_loop", "-1", "-i", cfg["music_file"],
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k",
            "-af", f"afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out:.2f}:d=2.5",
            "-shortest", cfg["out_path"],
        ]
    elif sfx_wav_path:
        ffmpeg_cmd += [
            "-i", sfx_wav_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", cfg["out_path"],
        ]
    else:
        ffmpeg_cmd += [
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
            cfg["out_path"],
        ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    cam_lat, cam_lon, cam_zoom = points[start_idx]["lat"], points[start_idx]["lon"], smooth_zooms[start_idx]
    look_lat, look_lon = 0.0, 0.0
    prev_dot_lat, prev_dot_lon = cam_lat, cam_lon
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
            prev_dot_lat, prev_dot_lon = dot_lat, dot_lon
            lead_mult = 7.5
            max_lead_deg = 0.14 * (2.0 ** (10.5 - cam_zoom))
            raw_l_lat = max(-max_lead_deg, min(max_lead_deg, v_lat * lead_mult))
            raw_l_lon = max(-max_lead_deg, min(max_lead_deg, v_lon * lead_mult))
            look_lat += (raw_l_lat - look_lat) * 0.08
            look_lon += (raw_l_lon - look_lon) * 0.08

            cam_lat += ((dot_lat + look_lat) - cam_lat) * 0.11
            cam_lon += ((dot_lon + look_lon) - cam_lon) * 0.11
            cam_zoom += (target_zoom - cam_zoom) * 0.03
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
            cam_lat += (all_clat - cam_lat) * (0.06 + 0.10 * ease)
            cam_lon += (all_clon - cam_lon) * (0.06 + 0.10 * ease)
            cam_zoom += (outro_zoom - cam_zoom) * (0.06 + 0.10 * ease)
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
            col = MONTH_COLORS[p2["dt"].month - 1]
            age = drawn_upto - i
            recent = (f >= main_frames) or (age < 240)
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

                    tx, ty = px + 13 * S, py - 12 * S
                    tb = pdraw.textbbox((tx, ty), info["label"], font=font_pin)
                    if not any(boxes_overlap(tb, b, pad=int(10 * S)) for b in placed_boxes):
                        pdraw.text((tx, ty), info["label"], font=font_pin, fill=(255, 255, 255, 245), stroke_width=max(1, int(2 * S)), stroke_fill=(0, 0, 0, 195))
                        placed_boxes.append(tb)

        # 2. Nearby major cities / towns / suburbs from OpenStreetMap (even if not visited)
        if osm_landmarks:
            for lm in osm_landmarks:
                tier = lm["tier"]
                if tier == 2 and cam_zoom < 8.5:
                    continue
                if tier == 3 and cam_zoom < 11.4:
                    continue
                px, py = to_px(lm["lat"], lm["lon"])
                if not (40 * S < px < W - 120 * S and 260 * S < py < H - 260 * S):
                    continue
                fnt = font_osm_city if tier == 1 else font_osm_sub
                lbl = lm["name"].upper() if tier == 1 else lm["name"]
                tb = pdraw.textbbox((px, py), lbl, font=fnt)
                if any(boxes_overlap(tb, b, pad=int(14 * S)) for b in placed_boxes):
                    continue
                col = (210, 225, 240, 185) if tier == 1 else (185, 200, 215, 145)
                pdraw.text((px, py), lbl, font=fnt, fill=col, stroke_width=max(1, int(2 * S)), stroke_fill=(0, 0, 0, 150))
                placed_boxes.append(tb)
                if len(placed_boxes) >= 22:
                    break

        frame = Image.alpha_composite(frame, pin_layer)

        # Comet-tail glowing dot
        dot_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ddraw = ImageDraw.Draw(dot_layer)
        if f < main_frames and len(trail) > 1:
            for ti, (tlat, tlon) in enumerate(trail[:-1]):
                tx, ty = to_px(tlat, tlon)
                frac = (ti + 1) / len(trail)
                rad = max(2, int((2 + 7 * frac) * S))
                ddraw.ellipse((tx - rad, ty - rad, tx + rad, ty + rad), fill=(255, 255, 255, int(155 * (frac ** 2))))
        glow_r = 26 * S
        ddraw.ellipse((dx - glow_r, dy - glow_r, dx + glow_r, dy + glow_r), fill=(255, 255, 255, 205))
        frame = Image.alpha_composite(frame, dot_layer.filter(ImageFilter.GaussianBlur(max(2, int(9 * S)))))
        core_r = 9 * S
        ImageDraw.Draw(frame).ellipse((dx - core_r, dy - core_r, dx + core_r, dy + core_r), fill=(255, 255, 255, 255))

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

    while True:
        prefs = ask_render_preferences(yr)
        render_video(pts, yr, prefs)

        if not prefs.get("test_mode"):
            break

        print("=" * 60)
        print("  20s TEST VIDEO COMPLETE! Open and review it now:")
        print(f"  {prefs['out_path']}")
        print("=" * 60)
        print("What would you like to do next?")
        print("  [1] Approved! Render the FULL video with these exact settings")
        print("  [2] Change speed / preferences and run another 20s test")
        print("  [3] Exit")
        nxt = input("  Choose [1-3] (default 1): ").strip()

        if nxt == "" or nxt == "1":
            prefs["test_mode"] = False
            prefs["main_sec"] = prefs["full_main_sec"]
            prefs["outro_sec"] = 7.0
            prefs["out_path"] = os.path.join(BASE_DIR, f"{yr}_travel.mp4")
            print("\nStarting FULL video render with your approved settings...")
            render_video(pts, yr, prefs)
            break
        elif nxt == "2":
            continue
        else:
            break
