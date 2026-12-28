# MapTimeline

Turn your Google Maps Timeline JSON exports into sleek, **1080×1920 (Full HD, 30 fps)** dark-satellite travel recap videos—ready for Instagram Reels, YouTube Shorts, or TikTok.

Everything runs **100% locally on your computer**. Your location history is never uploaded to any server.

## Features
- **Dark Satellite + Labels:** Uses Sentinel-2 cloudless satellite imagery with clean city and landmark overlays.
- **Multi-Phone Merging:** Drop multiple `.json` exports into the folder to automatically merge and deduplicate them into one timeline.
- **Smart Road Snapping:** Detects straight-line GPS gaps (like when location was turned off mid-trip) and optionally snaps them along real roads via OSRM.
- **Cinematic Visuals:** Color-coded monthly routes, glowing comet-tail dot, pulsing destination pins, smooth dynamic zoom, live date/KM counter, and an outro travel recap.
- **Background Music:** Drop any `.mp3`, `.m4a`, or `.wav` file into the folder to automatically mix it with smooth fade-in and fade-out.
- **Full-HD 20s Test Mode:** Test your exact chosen speed and layout in 20 seconds before rendering the full video.

---

## Step 1: Export Your Google Maps Timeline Data

> **Note:** This only works if Google Maps Timeline was turned on during the year. Your exported file contains your full location history—**never share it publicly or upload it to GitHub.**

### Android
1. Open **Settings** on your phone.
2. Go to **Location** → **Location services** → **Timeline**.
3. Tap **Export Timeline data**, then **Continue**, and save the `.json` file.
4. Transfer the `.json` file to your computer.

### iPhone
1. Open the **Google Maps** app.
2. Tap your **profile picture** (top right) → **Settings** → **Personal content**.
3. Tap **Export Timeline data** and save the `.json` file.
4. Transfer the `.json` file to your computer.

*(Menu names may vary slightly depending on your phone and OS version.)*

---

## Step 2: One-Time Setup

1. Install **Python 3.10 or newer** from [python.org](https://www.python.org/downloads/) *(on Windows, check **"Add Python to PATH"** during installation)*.
2. Download this repository: click the green **Code** button above → **Download ZIP**, and extract the folder.
3. Open **PowerShell** (Windows) or **Terminal** (Mac/Linux) and run:
   ```bash
   pip install numpy pillow requests imageio-ffmpeg
   ```

---

## Step 3: Create Your Video

1. Copy your exported Timeline `.json` file(s) into the same folder as `timeline_video.py`.
   - *(Optional)* Drop an `.mp3`, `.m4a`, or `.wav` music track into the same folder if you want background music.
2. **Run the generator:**
   - **Windows (easiest):** Double-click **`run_timeline.bat`**.
   - **Mac / Linux / PowerShell:** Run:
     ```bash
     python timeline_video.py
     ```
3. Follow the on-screen menu to choose:
   - Which `.json` file to use (or merge all of them)
   - Whether to snap long straight-line GPS gaps to real roads
   - Video speed (**Recommended**, **Slow**, **Medium**, or **Fast**)
   - **Full Video** or **20-Second Full-HD Test**
   - Opening tagline, map labels, and background music

Your finished `.mp4` video will be saved right inside the same folder.

---

## Tips
- **Test first:** Pick the **20-Second Full-HD Test** option on your first run to make sure the speed and tagline look right.
- **Fast re-renders:** Map tiles are cached locally in a `tile_cache/` folder, so tweaking settings and re-rendering is much faster after the first run.
- **Keep old files separate:** Only `.json` files in the main folder are read—subfolders (like `raw/`) are ignored.

---

## Credits & Attribution
- **Satellite Imagery:** [Sentinel-2 cloudless](https://s2maps.eu) by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2024) — free for non-commercial use with attribution.
- **Map Labels:** Esri World Boundaries and Places.
- **Road Routing:** [OSRM](https://project-osrm.org/) (OpenStreetMap data).

## License
Released under the [MIT License](LICENSE).
