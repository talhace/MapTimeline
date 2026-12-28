import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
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
EOX_CREDIT = (
    "Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH "
    "(Copernicus 2024) | Labels: Esri"
)

GAP_THRESHOLD_KM = 2.5  # Straight-line jumps larger than this trigger road-snap offer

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


def find_json_files():
    # Non-recursive: ignores raw/ or any subfolders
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

        # Format 1: Pre-merged / audited JSON ({"points": [...]})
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
        # Format 2: Standard Android Timeline export ({"semanticSegments": [...]})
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

    # Deduplicate overlapping timestamps & strip impossible GPS spikes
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
    session.headers.update({"User-Agent": "TimelineRoadRouter/4.0"})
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
                # Keep points spaced ~0.8 km apart so curves stay smooth without bloating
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


def auto_detect_pins(points, max_pins=6):
    place_coords = defaultdict(list)
    first_seen = {}

    for i, p in enumerate(points):
        pl = p.get("place", "").strip()
        if not pl:
            continue
        low = pl.lower()
        if any(k in low for k in ROAD_KEYWORDS):
            continue
        place_coords[pl].append((p["lat"], p["lon"]))
        if pl not in first_seen:
            first_seen[pl] = i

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
        score = dist_from_origin * 2.0 + min(len(coords), 25)
        scored.append((score, pl, avg_lat, avg_lon, first_seen[pl]))

    scored.sort(reverse=True)
    pins = {}
    selected_coords = []
    for _, pl, lat, lon, hit_idx in scored:
        if any(haversine_km(lat, lon, clat, clon) < 18.0 for clat, clon in selected_coords):
            continue
        short_label = pl.split(",")[0].strip()
        pins[pl] = {"label": short_label, "lat": lat, "lon": lon, "hit_idx": hit_idx}
        selected_coords.append((lat, lon))
        if len(pins) >= max_pins:
            break
    return pins


def ask_render_preferences(default_year):
    print("\n" + "-" * 60)
    print("VIDEO PREFERENCES (Press ENTER for Recommended)")
    print("-" * 60)

    # 1. Speed (always asked so Test Mode matches exact final speed)
    print("1. Video Speed / Pace:")
    print("   [1] Recommended  (~75s full  - balanced, smooth cinematic pace)")
    print("   [2] Slow         (~100s full - relaxed, easy to read every road)")
    print("   [3] Medium       (~60s full  - classic Instagram Reel length)")
    print("   [4] Fast         (~45s full  - energetic, quick highlights)")
    sp = input("   Choose [1-4] (default 1): ").strip()
    speed_map = {"1": 68, "2": 92, "3": 53, "4": 39}
    speed_names = {"1": "Recommended", "2": "Slow", "3": "Medium", "4": "Fast"}
    full_main_sec = speed_map.get(sp, 68)
    speed_label = speed_names.get(sp, "Recommended")

    # 2. Render Mode (Full Video vs 20-sec Full-HD Test at the exact chosen speed)
    print("\n2. Render Mode (Always Full HD 1080x1920 @ 30 fps):")
    print("   [1] Full Video        (Complete timeline - Recommended)")
    print("   [2] Full Quality Test (Best 20s highlight at your exact chosen speed)")
    mode = input("   Choose [1-2] (default 1): ").strip()
    test_mode = (mode == "2")

    if test_mode:
        render_main_sec, outro_sec = 16, 4
        out_path = os.path.join(BASE_DIR, f"{default_year}_travel_test_20s_{speed_label.lower()}.mp4")
    else:
        render_main_sec, outro_sec = full_main_sec, 7
        out_path = os.path.join(BASE_DIR, f"{default_year}_travel.mp4")

    # Tagline
    default_tag = f"My {default_year} in Motion"
    tagline = input(f"\n3. Opening tagline (default '{default_tag}'): ").strip() or default_tag

    # Map labels
    lbl_in = input("\n4. Show city & landmark labels on map? [Y/n] (default Y): ").strip().lower()
    show_labels = lbl_in != "n"

    # Background music (non-recursive)
    audio_files = []
    for ext in ("*.mp3", "*.m4a", "*.wav"):
        audio_files.extend(glob.glob(os.path.join(BASE_DIR, ext)))
    audio_files.sort()

    music_file = None
    if audio_files:
        print("\n5. Background Music found in folder:")
        print("   [0] No music")
        for idx, af in enumerate(audio_files, start=1):
            print(f"   [{idx}] {os.path.basename(af)}")
        m_choice = input("   Choose track number (default 0): ").strip()
        if m_choice.isdigit() and 1 <= int(m_choice) <= len(audio_files):
            music_file = audio_files[int(m_choice) - 1]
    else:
        print("\n5. Background Music: (No .mp3/.wav found in folder - skipping)")

    print("\n" + "-" * 60)
    print(f"  Output   : {os.path.basename(out_path)}")
    print(f"  Speed    : {speed_label} | Duration: {render_main_sec + outro_sec}s {'(20s Test Clip)' if test_mode else '(Full)'}")
    print("  Quality  : 1080x1920 @ 30 fps (Full HD)")
    print(f"  Tagline  : {tagline}")
    print(f"  Labels   : {'On' if show_labels else 'Off'} | Music: {os.path.basename(music_file) if music_file else 'None'}")
    print("-" * 60)

    return {
        "full_main_sec": full_main_sec,
        "main_sec": render_main_sec,
        "outro_sec": outro_sec,
        "test_mode": test_mode,
        "tagline": tagline,
        "show_labels": show_labels,
        "width": 1080,
        "height": 1920,
        "fps": 30,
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


def find_ffmpeg():
    """Locate FFmpeg automatically via PATH, imageio-ffmpeg, or common Windows folders."""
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
    """Find the most interesting contiguous slice of the timeline that fits in clip_frames at exact full-video speed."""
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

        # Find start & end point indices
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

        # Score favors rich variety of places + destination pins + solid movement
        score = len(places) * 18.0 + pin_hits * 28.0 + min(km_span, 350.0) * 0.35
        if score > best_score:
            best_score = score
            best_start_w = sw
            best_start_idx = i0

    return best_start_w, best_start_idx


def render_video(points, year, cfg):
    W, H, FPS = cfg["width"], cfg["height"], cfg["fps"]
    S = W / 1080.0
    full_main_frames = cfg.get("full_main_sec", cfg["main_sec"]) * FPS
    main_frames = cfg["main_sec"] * FPS
    outro_frames = cfg["outro_sec"] * FPS
    total_frames = main_frames + outro_frames

    pins = auto_detect_pins(points, max_pins=6)
    pin_hit_indices = {info["hit_idx"] for info in pins.values()}

    cum_km = [0.0]
    weights = [0.0]
    seg_dists = [0.0]

    for i in range(1, len(points)):
        d = haversine_km(points[i - 1]["lat"], points[i - 1]["lon"], points[i]["lat"], points[i]["lon"])
        seg_dists.append(d)
        cum_km.append(cum_km[-1] + d)
        beat_bonus = 3.5 if i in pin_hit_indices else 0.0
        weights.append(weights[-1] + (d ** 0.72) + 0.045 + beat_bonus)

    raw_zooms = []
    for i in range(len(points)):
        local_km = sum(seg_dists[max(0, i - 12):min(len(points), i + 13)])
        if local_km > 45:
            z = 9.7
        elif local_km > 18:
            z = 10.7
        elif local_km > 6:
            z = 11.8
        else:
            z = 12.9
        raw_zooms.append(z)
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
    farthest_label = farthest_p["place"] or f"{max_reach_km:,.0f} KM AWAY"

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
            f"({cum_km[end_idx] - cum_km[start_idx]:,.1f} km at exact full-video speed)"
        )

    print(f"\n[Step 3/4] Rendering {total_frames:,} frames ({cfg['main_sec'] + cfg['outro_sec']}s @ {W}x{H})...")

    session = requests.Session()
    session.headers.update({"User-Agent": "TimelineVideoRenderer/4.0"})
    vignette = make_vignette(W, H)

    font_km = load_font(84 * S, bold=True)
    font_date = load_font(33 * S, bold=True)
    font_month = load_font(23 * S, bold=True)
    font_place = load_font(44 * S, bold=True)
    font_pin = load_font(22 * S, bold=True)
    font_tag = load_font(34 * S, bold=True)
    font_stat_lbl = load_font(24 * S, bold=False)
    font_stat_val = load_font(42 * S, bold=True)
    font_credit = load_font(17 * S, bold=False)

    ffmpeg_exe = find_ffmpeg()
    ffmpeg_cmd = [
        ffmpeg_exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
    ]
    if cfg["music_file"]:
        total_sec = cfg["main_sec"] + cfg["outro_sec"]
        fade_out = max(0.5, total_sec - 2.5)
        ffmpeg_cmd += [
            "-stream_loop", "-1", "-i", cfg["music_file"],
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k",
            "-af", f"afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out:.2f}:d=2.5",
            "-shortest", cfg["out_path"],
        ]
    else:
        ffmpeg_cmd += [
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
            cfg["out_path"],
        ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    cam_lat, cam_lon, cam_zoom = points[start_idx]["lat"], points[start_idx]["lon"], smooth_zooms[start_idx]
    idx = start_idx
    trail = []
    t0 = time.time()

    for f in range(total_frames):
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
            cur_place = points[idx]["place"]

            target_zoom = smooth_zooms[idx] + t * (smooth_zooms[idx + 1] - smooth_zooms[idx])
            cam_lat += (dot_lat - cam_lat) * 0.10
            cam_lon += (dot_lon - cam_lon) * 0.10
            cam_zoom += (target_zoom - cam_zoom) * 0.028
            drawn_upto = idx
        else:
            ot = (f - main_frames) / max(outro_frames - 1, 1)
            ease = 1 - (1 - ot) ** 3
            cam_lat += (all_clat - cam_lat) * (0.06 + 0.10 * ease)
            cam_lon += (all_clon - cam_lon) * (0.06 + 0.10 * ease)
            cam_zoom += (outro_zoom - cam_zoom) * (0.06 + 0.10 * ease)
            dot_lat, dot_lon = points[-1]["lat"], points[-1]["lon"]
            cur_km = total_km
            cur_dt = points[-1]["dt"]
            cur_place = ""
            drawn_upto = len(points) - 1

        trail.append((dot_lat, dot_lon))
        if len(trail) > 18:
            trail.pop(0)

        frame = render_map_bg(cam_lat, cam_lon, cam_zoom, W, H, session, cfg["show_labels"]).convert("RGBA")
        route_glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        route_core = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        g_draw = ImageDraw.Draw(route_glow)
        c_draw = ImageDraw.Draw(route_core)

        cx, cy = latlon_to_world(cam_lat, cam_lon, cam_zoom)

        def to_px(lat, lon):
            wx, wy = latlon_to_world(lat, lon, cam_zoom)
            return (wx - cx + W / 2.0, wy - cy + H / 2.0)

        w_glow = max(4, int(11 * S))
        w_core = max(2, int(5 * S))

        for i in range(1, drawn_upto + 1):
            p1, p2 = points[i - 1], points[i]
            x1, y1 = to_px(p1["lat"], p1["lon"])
            x2, y2 = to_px(p2["lat"], p2["lon"])
            if max(x1, x2) < -60 or min(x1, x2) > W + 60 or max(y1, y2) < -60 or min(y1, y2) > H + 60:
                continue
            col = MONTH_COLORS[p2["dt"].month - 1]
            recent = (f >= main_frames) or ((drawn_upto - i) < 220)
            g_draw.line([(x1, y1), (x2, y2)], fill=(*col, 115 if recent else 45), width=w_glow)
            c_draw.line([(x1, y1), (x2, y2)], fill=(*col, 240 if recent else 115), width=w_core)

        if f < main_frames:
            sx, sy = to_px(points[drawn_upto]["lat"], points[drawn_upto]["lon"])
            dx, dy = to_px(dot_lat, dot_lon)
            col = MONTH_COLORS[cur_dt.month - 1]
            g_draw.line([(sx, sy), (dx, dy)], fill=(*col, 155), width=w_glow + 1)
            c_draw.line([(sx, sy), (dx, dy)], fill=(*col, 255), width=w_core + 1)
        else:
            dx, dy = to_px(dot_lat, dot_lon)

        frame = Image.alpha_composite(frame, route_glow.filter(ImageFilter.GaussianBlur(max(2, int(4 * S)))))
        frame = Image.alpha_composite(frame, route_core)

        # Pulsing destination pins
        pin_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(pin_layer)
        for info in pins.values():
            if drawn_upto >= info["hit_idx"]:
                px, py = to_px(info["lat"], info["lon"])
                if 30 * S < px < W - 30 * S and 240 * S < py < H - 240 * S:
                    pulse = 0.5 + 0.5 * math.sin(f * 0.22 + info["hit_idx"])
                    pr = (10 + 7 * pulse) * S
                    pdraw.ellipse((px - pr, py - pr, px + pr, py + pr), outline=(255, 255, 255, int(170 - 90 * pulse)), width=max(1, int(2 * S)))
                    pdraw.ellipse((px - 5 * S, py - 5 * S, px + 5 * S, py + 5 * S), fill=(255, 220, 90, 245))
                    pdraw.text((px + 12 * S, py - 12 * S), info["label"], font=font_pin, fill=(255, 255, 255, 235), stroke_width=max(1, int(2 * S)), stroke_fill=(0, 0, 0, 180))
        frame = Image.alpha_composite(frame, pin_layer)

        # Comet-tail glowing dot
        dot_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ddraw = ImageDraw.Draw(dot_layer)
        if f < main_frames and len(trail) > 1:
            for ti, (tlat, tlon) in enumerate(trail[:-1]):
                tx, ty = to_px(tlat, tlon)
                frac = (ti + 1) / len(trail)
                rad = max(2, int((2 + 7 * frac) * S))
                ddraw.ellipse((tx - rad, ty - rad, tx + rad, ty + rad), fill=(255, 255, 255, int(140 * (frac ** 2))))
        glow_r = 24 * S
        ddraw.ellipse((dx - glow_r, dy - glow_r, dx + glow_r, dy + glow_r), fill=(255, 255, 255, 195))
        frame = Image.alpha_composite(frame, dot_layer.filter(ImageFilter.GaussianBlur(max(2, int(8 * S)))))
        core_r = 9 * S
        ImageDraw.Draw(frame).ellipse((dx - core_r, dy - core_r, dx + core_r, dy + core_r), fill=(255, 255, 255, 255))

        frame = Image.alpha_composite(frame, vignette)

        # Top-Middle HUD: Date + Live KM + Month Strip (frameless)
        frame = draw_centered_shadow_text(frame, int(76 * S), cur_dt.strftime("%B %d, %Y").upper(), font_date, fill=(205, 230, 255, 255), stroke=max(1, int(2 * S)))
        frame = draw_centered_shadow_text(frame, int(118 * S), f"{cur_km:,.1f} KM", font_km, fill=(255, 255, 255, 255), stroke=max(1, int(2 * S)))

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

        # Opening tagline below month strip
        if f < int(3.8 * FPS):
            alpha = int(255 * min(1.0, (3.8 * FPS - f) / (0.9 * FPS)))
            frame = draw_centered_shadow_text(frame, int(272 * S), cfg["tagline"].upper(), font_tag, fill=(225, 240, 255, alpha), shadow_alpha=int(alpha * 0.85), stroke=max(1, int(2 * S)))

        # Bottom-Middle Live Location OR Outro Stats
        if f < main_frames:
            if cur_place:
                frame = draw_centered_shadow_text(frame, H - int(205 * S), cur_place.upper(), font_place, fill=(255, 255, 255, 255), stroke=max(1, int(2 * S)))
        else:
            fade_in = min(1.0, (f - main_frames) / max(1.2 * FPS, 1))
            a = int(255 * fade_in)
            frame = draw_centered_shadow_text(frame, H - int(320 * S), f"{year} TRAVEL RECAP", font_date, fill=(200, 230, 255, a), shadow_alpha=int(a * 0.85))
            summary = f"{total_km:,.0f} KM  •  {len(unique_places)} AREAS VISITED" if unique_places else f"{total_km:,.0f} KM TRAVELED"
            frame = draw_centered_shadow_text(frame, H - int(265 * S), summary, font_stat_val, fill=(255, 255, 255, a), shadow_alpha=int(a * 0.85))
            frame = draw_centered_shadow_text(frame, H - int(195 * S), f"FARTHEST DESTINATION: {farthest_label.upper()}", font_stat_lbl, fill=(225, 235, 245, a), shadow_alpha=int(a * 0.85))

        ImageDraw.Draw(frame).text((int(24 * S), H - int(36 * S)), EOX_CREDIT, font=font_credit, fill=(205, 205, 205, 165))

        proc.stdin.write(frame.convert("RGB").tobytes())
        if f % 5 == 0 or f == total_frames - 1:
            print_progress(f + 1, total_frames, t0, prefix="Rendering ")

    print("\n\n[Step 4/4] Finalizing MP4 encoding...")
    proc.stdin.close()
    proc.wait()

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
            prefs["outro_sec"] = 7
            prefs["out_path"] = os.path.join(BASE_DIR, f"{yr}_travel.mp4")
            print("\nStarting FULL video render with your approved settings...")
            render_video(pts, yr, prefs)
            break
        elif nxt == "2":
            continue
        else:
            break
