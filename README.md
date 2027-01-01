# MapTimeline *(v1 Python CLI — Discontinued)*

> [!WARNING]
> **Notice: This Python CLI version (v1) is discontinued and no longer maintained or updated.**
>
> **We have moved to MapTimeline Studio v2 (Web App)!**
>
> ### 👉 Try v2 Live on the Web: **[https://maptimeline.vercel.app/](https://maptimeline.vercel.app/)**
>
> * No Python downloads, no terminal setup, and **100% private** (runs directly in your browser).
> * Faster hardware-accelerated MP4 export, interactive visual Trip Editor, 3D airplane animations, and active updates.

---

*(Archived v1 documentation kept below for reference only.)*

Turn your Google Maps Timeline history into a **Full HD (1080×1920, 30 fps)** dark-satellite travel recap video—ready for Instagram Reels, YouTube Shorts, or TikTok.

> [!IMPORTANT]
> **100% Private & Local:** Everything runs directly on your own computer. Your location history never leaves your device.

---

## What It Does
* **Dark Satellite + Clean Labels:** Combines Sentinel-2 cloudless satellite imagery with crisp city and landmark names.
* **Multi-Phone Merging:** Drop multiple `.json` files (e.g., if you switched phones) and it automatically merges and removes duplicates.
* **Smart Road Snapping:** Fixes straight-line GPS gaps (when location was turned off mid-trip) by snapping them along real roads.
* **Adaptive Speed & Camera:** Stays readable on city turns, accelerates smoothly on long straight highways, and gently leads the camera ahead of your route.
* **Cinematic Polish:** Black-screen intro & outro recap, 3-layer glowing neon path, comet-tail dot, destination arrival ripples, smooth location crossfades, subtle sound effects, and optional background music.
* **20-Second HD Test Mode:** Previews the best 20-second highlight at your exact chosen speed before asking if you want to render the full video.

---

## Step 1: Export Your Google Maps Timeline

> [!CAUTION]
> Your exported `.json` file contains your full location history (including home and work). **Never share it publicly or upload it to GitHub.**

### Android
1. Open **Settings** on your phone.
2. Go to **Location** → **Location services** → **Timeline**.
3. Tap **Export Timeline data**, then **Continue**, and save the `.json` file.
4. Copy the `.json` file to your computer.

### iPhone
1. Open the **Google Maps** app.
2. Tap your **profile picture** (top right) → **Settings** → **Personal content**.
3. Tap **Export Timeline data** and save the `.json` file.
4. Copy the `.json` file to your computer.

*(Menu names can vary slightly depending on your phone model. Timeline must have been turned on during the year.)*

---

## Step 2: Run It (No Coding Required)

### Option A: 1-Step Setup on Windows *(Easiest)*
You don't need Python or Git installed. Just:
1. Press **Windows Key**, type **PowerShell**, and press **Enter**.
2. Paste this single command and press **Enter**:
   ```powershell
   $d="$env:USERPROFILE\Desktop\MapTimeline"; mkdir $d -Force|Out-Null; iwr "[https://raw.githubusercontent.com/talhace/MapTimeline/main/timeline_video.py](https://raw.githubusercontent.com/talhace/MapTimeline/main/timeline_video.py)" -OutFile "$d\timeline_video.py"; iwr "[https://raw.githubusercontent.com/talhace/MapTimeline/main/run_timeline.bat](https://raw.githubusercontent.com/talhace/MapTimeline/main/run_timeline.bat)" -OutFile "$d\run_timeline.bat"; ii $d; & "$d\run_timeline.bat"
   ```
3. This creates a **MapTimeline** folder on your Desktop, installs Python and required components automatically, and opens the folder.
4. Drop your `.json` file into that folder, press **Enter** in the window, and follow the on-screen menu.

### Option B: Download ZIP *(Windows)*
1. Click the green **Code** button at the top of this page → **Download ZIP** and extract it.
2. Drop your Timeline `.json` file(s) into the extracted folder *(optional: drop an `.mp3`/`.wav` file for background music)*.
3. Double-click **`run_timeline.bat`**.

### Option C: Mac / Linux
1. Download or clone this repository and place your `.json` file(s) inside the folder.
2. Open **Terminal** in that folder and run:
   ```bash
   pip install numpy pillow requests imageio-ffmpeg
   python3 timeline_video.py
   ```

---

## Interactive Menu Options

When you launch the tool, just press **Enter** on any question to use the recommended default:

| Setting | Options |
| :--- | :--- |
| **JSON Files** | Pick a single file or press `0` to merge all `.json` files in the folder |
| **Road Snapping** | Automatically snap long straight-line GPS gaps (> 2.5 km) to real roads |
| **Speed** | `Recommended (~75s)`, `Slow (~100s)`, `Medium (~60s)`, or `Fast (~45s)` |
| **Camera Zoom** | `Close / Zoomed In`, `Balanced`, or `Wide` |
| **Render Mode** | `Full Video` or `20s Full-HD Test` (with instant approval to render full) |
| **Intro & Outro** | Optional black-screen title reveal and fade-out recap card |
| **Audio** | Subtle built-in sound effects (chimes & whooshes) + any `.mp3`/`.wav` in the folder |

---

## Tips
> [!TIP]
> * **Always try the 20s Test first:** It picks the most active 20-second stretch of your data at your exact chosen speed. Once you like it, press `1` to render the full video immediately.
> * **Re-renders are fast:** Satellite tiles are cached locally in `tile_cache/`, so tweaking settings later takes much less time.
> * **Subfolders are ignored:** You can move old or raw `.json` backups into a subfolder (like `raw/`) and the script will ignore them.

---

## Credits & License
* **Satellite Map:** [Sentinel-2 cloudless](https://s2maps.eu) by EOX IT Services GmbH *(Contains modified Copernicus Sentinel data 2024 — free for non-commercial use with attribution)*.
* **Map Labels:** Esri World Boundaries and Places.
* **Road Routing:** [OSRM](https://project-osrm.org/) *(OpenStreetMap contributors)*.
* **License:** Released under the [MIT License](LICENSE).
