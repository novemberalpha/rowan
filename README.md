# Pokémon Go Multi-Stage Vision Inventory Pipeline 🚀

This repository contains an end-to-end, automated pipeline that records, extracts, analyzes, and merges your Pokémon Go inventory into a single master CSV spreadsheet. 

By leveraging **Android Debug Bridge (ADB)** for screen automation/recording, **FFmpeg** and **OpenCV** for grid stitching and frame extraction, and **Gemini 3.6 Flash Batch API** for structured vision parsing, this pipeline catalogs everything from basic grid statistics (Shiny, Shadow, Favorite status) to deep detail pages (moves, catch location/date, height/weight) and exact Appraisal IV stats (0–15 Attack, Defense, HP).

---

## 📋 Pipeline Architecture & Workflow

```mermaid
graph TD
    A[ADB Screen Automation] -->|Record Segments| B[(Local mp4 captures)]
    B --> C(v3_grid_stitcher.py)
    C -->|Stitch scrolling video| D[Master Panoramas]
    D --> E(pano_slicer.py)
    E -->|Slice into 3x5 chunks| F[extracted_frames/grid_chunks/]
    F -->|Stage 1: main.py --stage grid| G[Batch Vision Processing]
    G -->|Output| H[inventory_grid.csv]
    
    B -->|Stage 2: main.py --stage detail| I[Extract Detail Frames & Group TOP/BOTTOM views]
    I -->|Output| J[data/detail_cache.json]
    
    B -->|Stage 3: main.py --stage appraisal| K[Extract Appraisal Frames & Parse IV bars]
    K -->|Output| L[data/appraisal_cache.json]
    
    H & J & L -->|Stage 4: Master Merging| M[Sliding Window Sequence Matcher]
    M -->|Export| N[master_inventory.csv]
```

1. **Grid Pre-processing**: Uses computer vision template matching to perfectly stitch scrolling videos into a seamless master panorama, truncating edge-case iOS screen bounces automatically. The panorama is then perfectly mathematically sliced into 3x5 grid chunks.
2. **Stage 1 (Grid View)**: Submits sliced grid chunks to Gemini Batch API. Detects species, CP, shiny status, shadow/purified status, forms/costumes, and favorite badges.
3. **Stage 2 (Detail View)**: Parses individual Pokémon detail cards (Weight, Height, Stardust, Candy counts, Fast Attack, Charge Attacks, Catch Location, Catch Date).
4. **Stage 3 (Appraisal View)**: Analyzes Team Leader Appraisal screens to read the Attack, Defense, and HP IV bars (scaled from 0 to 15) and star rating badges.
5. **Stage 4 (Master Merger)**: Aligns and merges the three stages into a single master sheet (`master_inventory.csv`) using a **sliding window sequence alignment algorithm** based on Species and CP, preventing alignment drift.

---

## 🛠️ Step-by-Step Setup Guide

### 1. Android Device Setup (For recording captures)
To automate the swiping and screen recording process, your computer needs to send touch inputs to your phone via ADB.

1. **Enable Developer Options**: Tap **Build Number** 7 times in Settings -> About Phone.
2. **Enable USB Debugging**: In Developer Options, enable USB Debugging.
3. **Connect to Your Computer**: Connect via USB and accept the *"Allow USB Debugging?"* prompt.

---

### 2. Computer Dependencies Setup

#### For macOS (Recommended)
1. **Install Homebrew**:
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```
2. **Install ADB & FFmpeg**:
   ```bash
   brew install android-platform-tools ffmpeg
   ```
3. **Verify ADB Connection**:
   ```bash
   adb devices
   ```

---

### 3. Python Environment Setup
1. **Clone/Navigate to the workspace root**:
   ```bash
   cd /path/to/Rowan
   ```
2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install google-genai pydantic pillow python-dotenv opencv-python numpy
   ```

---

### 4. Google Gemini API Key Setup
The pipeline uses the **Gemini 3.6 Flash** vision model via the asynchronous Batch API.
1. Get an API key from [Google AI Studio](https://aistudio.google.com/).
2. Create a file named `.env.local` in the project root directory.
3. Add your key to the file:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```

---

## 📹 How to Capture Video Data

We provide automatic capturing bash scripts in the `scripts/` folder that control your device, simulate standard scroll/swipe patterns, and record the screen segments automatically.

> [!IMPORTANT]
> **Before Capturing:**
> - Set your phone's screen resolution to its native default.
> - Open Pokémon Go and sort your Pokémon box by **Number** (Pokedex order).
> - Set your phone's display language to **English**.

### Script 1: Capture Grid View (Stage 1)
This records you scrolling down through your inventory box.
1. Scrolled to the absolute top of your Pokémon Box.
2. Run the script:
   ```bash
   ./scripts/capture_grid.sh ./captures_grid
   ```
3. The phone will start scrolling down automatically while recording. Press `Ctrl+C` in the terminal as soon as you reach the bottom of your collection.

### Script 2: Capture Detail View (Stage 2)
1. Open the **Detail view** of the **first** Pokémon in your box.
2. Run the script:
   ```bash
   ./scripts/capture_detail.sh ./captures_detail
   ```
3. Press `Ctrl+C` in the terminal once you have gone through all of them.

### Script 3: Capture Appraisal View (Stage 3)
1. Open the Detail view of the **first** Pokémon, tap the menu (bottom-right), and tap **APPRAISE**.
2. Run the script:
   ```bash
   ./scripts/capture_appraisal.sh ./captures_appraisal
   ```
3. Press `Ctrl+C` in the terminal once you reach the end.

---

## 🚀 Running the Pipeline

### Step 1: Pre-Process & Slice the Grid Videos
Before running the main AI pipeline, you must convert your raw scrolling grid videos into perfectly aligned, stationary 3x5 image chunks.
1. Stitch your grid video(s) into seamless master panoramas. If you recorded multiple segments (e.g. `pogo_01`, `pogo_02`), process them one by one:
   ```bash
   python src/v3_grid_stitcher.py pogo_01
   python src/v3_grid_stitcher.py pogo_02
   # ...etc
   ```
2. Slice the panoramas into cleanly formatted `pano_chunk_*.png` images:
   ```bash
   python src/pano_slicer.py
   ```

### Step 2: Execute the AI Extraction Pipeline
You can run the entire pipeline end-to-end or stage-by-stage. The pipeline makes heavy use of localized JSON/CSV caches (`data/detail_cache.json`, `inventory_grid.csv`), meaning you can stop and resume work safely.

#### Run everything end-to-end:
```bash
python main.py --stage all
```

#### Run Modular Rescans:
If your Pokémon count changes and you record *new* Detail/Appraisal videos, you can perform a targeted partial rescan without paying to re-analyze your Grid chunks!

Just drop your new MP4s into `captures_detail/` and use the `--ignore-cache` flag to force the pipeline to bypass saved cache files and perform a fresh extraction:

```bash
# Force a fresh scan of ONLY the detail videos
python main.py --stage detail --ignore-cache

# Force a fresh scan of ONLY the appraisal videos
python main.py --stage appraisal --ignore-cache
```

### Parameters Guide:
- `--stage`: Stage to run: `grid`, `detail`, `appraisal`, or `all` (default: `all`).
- `--ignore-cache`: Ignores existing `inventory_grid.csv` and JSON caches, forcing a full fresh parsing pass on the target stage.
- `--swipe-interval`: Cadence at which frames are extracted from swipe videos (default: `1.0`). Should match the swipe rhythm.
- `--workers`: Number of concurrent API workers (default: `3`). Paid-tier Gemini keys can safely increase this for faster Stage 2/3 processing.

---

## 🛡️ Robustness & Resiliency Features

- **Sub-Pixel Grid Compositing**: The custom `pano_slicer.py` calculates absolute virtual grid coordinates and smoothly bridges boundary overlaps between multiple stitched video files, maintaining sub-pixel row heights.
- **Auto-Truncation**: End-of-video bounces and iOS control center pulldowns are automatically detected (via negative step tracking) and truncated by the stitching engine, ensuring zero garbage data is fed to the LLM.
- **Pydantic Structured Outputs**: Vision scans are output directly into Pydantic models to guarantee data type safety.
- **Fail-Safe View Classification**: The Vision API explicitly categorizes each detail frame as `TOP` or `BOTTOM`. Mid-swipe or blurry transition frames are identified as `INVALID` and discarded.
- **Batch API**: The grid stage utilizes Google's asynchronous Batch API to process hundreds of chunk files concurrently and affordably.
