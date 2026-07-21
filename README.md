# Pokémon Go Multi-Stage Vision Inventory Pipeline 🚀

This repository contains an end-to-end, automated pipeline that records, extracts, analyzes, and merges your Pokémon Go inventory into a single master CSV spreadsheet. 

By leveraging **Android Debug Bridge (ADB)** for screen automation/recording, **FFmpeg** for frame extraction, and **Gemini 3.6 Flash** for structured vision parsing, this pipeline catalogs everything from basic grid statistics (Shiny, Shadow, Favorite status) to deep detail pages (moves, catch location/date, height/weight) and exact Appraisal IV stats (0–15 Attack, Defense, HP).

---

## 📋 Pipeline Stages

```mermaid
graph TD
    A[ADB Screen Automation Scripts] -->|Record Screen segments| B[(Local captures/ Directories)]
    B -->|Stage 1: main.py --stage grid| C[Extract Grid Frames & Catalog Box]
    C -->|Output| D[inventory_grid.csv]
    D -->|Resume / Cache | E[Stage 2: main.py --stage detail]
    B -->|Stage 2: main.py --stage detail| E[Extract Detail Frames & Group TOP/BOTTOM views]
    E -->|Output| F[detail_results]
    D -->|Resume / Cache| G[Stage 3: main.py --stage appraisal]
    B -->|Stage 3: main.py --stage appraisal| G[Extract Appraisal Frames & Parse IV bars]
    G -->|Output| H[appraisal_results]
    F & H & D -->|Stage 4: Master Merging| I[Sliding Window Sequence Matcher]
    I -->|Export| J[master_inventory.csv]
```

1. **Stage 1 (Grid View)**: Processes inventory box scrolling captures. Detects species, CP, shiny status, shadow/purified status, forms/costumes, and favorite badges. Deduplicates overlapping frames to build a unique inventory catalog (`inventory_grid.csv`).
2. **Stage 2 (Detail View)**: Parses individual Pokémon detail cards (Weight, Height, Stardust, Candy counts, Fast Attack, Charge Attacks, Catch Location, and Catch Date). Uses a structural classification parser to group `TOP` and `BOTTOM` views cleanly.
3. **Stage 3 (Appraisal View)**: Analyzes Team Leader Appraisal screens, using vision AI to read the Attack, Defense, and HP IV bars (scaled from 0 to 15), star rating badges, and catch location.
4. **Stage 4 (Master Merger)**: Aligns and merges the three stages into a single master sheet (`master_inventory.csv`) using a **sliding window sequence alignment algorithm** based on Species and CP, preventing alignment drift if swipes are skipped or doubled.

---

## 🛠️ Step-by-Step Setup Guide

### 1. Android Device Setup (For recording captures)
To automate the swiping and screen recording process, your computer needs to send touch inputs to your phone via ADB.

1. **Enable Developer Options**:
   - Open your Android phone's **Settings**.
   - Go to **About Phone** (or **System** -> **About Phone**).
   - Locate the **Build Number** and tap it **7 times** until you see a message saying "You are now a developer!".
2. **Enable USB Debugging**:
   - Go back to the main Settings menu and search for **Developer Options** (usually under **System** or **System -> Advanced**).
   - Open Developer Options and scroll down to locate **USB Debugging**.
   - Tap the toggle to **Enable USB Debugging**.
3. **Connect to Your Computer**:
   - Connect your phone to your computer using a high-quality USB cable.
   - Unlock your phone. You will see a prompt asking: **"Allow USB Debugging?"**. Check the box for *"Always allow from this computer"* and tap **Allow**.

---

### 2. Computer Dependencies Setup

#### For macOS (Recommended)
1. **Install Homebrew** (if you don't have it):
   Open your terminal and run:
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```
2. **Install ADB & FFmpeg**:
   Run the following command to install the Android platform tools and video processing tools:
   ```bash
   brew install android-platform-tools ffmpeg
   ```
3. **Verify ADB Connection**:
   With your phone plugged in, run:
   ```bash
   adb devices
   ```
   You should see your phone's serial number listed next to the word `device`. If it says `unauthorized`, unlock your phone screen and accept the prompt.

---

### 3. Python Environment Setup
1. **Clone/Navigate to the workspace root**:
   ```bash
   cd /path/to/Rowan
   ```
2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On macOS/Linux
   # or .venv\Scripts\activate     # On Windows
   ```
3. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install google-genai pydantic pillow python-dotenv
   ```

---

### 4. Google Gemini API Key Setup
The pipeline uses the **Gemini 3.6 Flash** vision model.
1. Get a free or pay-as-you-go API key from [Google AI Studio](https://aistudio.google.com/).
2. Create a file named `.env.local` in the project root directory.
3. Add your key to the file:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```

---

## 📹 How to Capture Video Data

We provide automatic capturing bash scripts in the `scripts/` folder that control your device, simulate standard scroll/swipe patterns, and record the screen segments automatically.

A demo video of the automated detail swipe capture in action is included in the repository:
🎥 **[docs/media/capture_demo.mov](file:///Users/jjuhnke/Code/Rowan/docs/media/capture_demo.mov)**

> [!IMPORTANT]
> **Before Capturing:**
> - Set your phone's screen resolution to its native default.
> - Open Pokémon Go and sort your Pokémon box by **Number** (Pokedex order).
> - Set your phone's display language to **English**.

### Script 1: Capture Grid View (Stage 1)
This records you scrolling down through your inventory box.
1. Open Pokémon Go and go to your **Pokémon Box** screen (grid of icons). Scrolled to the absolute top.
2. Run the script:
   ```bash
   ./scripts/capture.sh ./captures
   ```
3. The phone will start scrolling down automatically while recording. Press `Ctrl+C` in the terminal as soon as you reach the bottom of your collection.

### Script 2: Capture Detail View (Stage 2)
This records you swiping through every individual Pokémon's details (top view + scroll down to bottom view).
1. Open the **Detail view** of the **first** Pokémon in your box (so you see its CP, weight, etc.).
2. Run the script:
   ```bash
   ./scripts/capture_detail.sh ./captures_detail
   ```
3. The phone will automatically scroll down to reveal moves, swipe left to the next Pokémon, scroll down, and repeat. Press `Ctrl+C` in the terminal once you have gone through all of them.

### Script 3: Capture Appraisal View (Stage 3)
This records you swiping through the Team Leader Appraisal screens for IV stats.
1. Open the Detail view of the **first** Pokémon, tap the menu (bottom-right), and tap **APPRAISE** to show the IV bars.
2. Run the script:
   ```bash
   ./scripts/capture_appraisal.sh ./captures_appraisal
   ```
3. The phone will automatically swipe left through the appraisal screens. Press `Ctrl+C` in the terminal once you reach the end.

---

## 🚀 Running the Pipeline

You can run the entire pipeline end-to-end or stage-by-stage. Since Stage 1 is cached, you can safely resume or rerun the pipeline from Stage 2/3 at any time.

### Run everything end-to-end:
```bash
python main.py \
  --stage all \
  --swipe-interval 1.35 \
  --workers 5 \
  --delay 1.5 \
  --output-csv ./master_inventory.csv
```

### Resume from Stage 2 & 3 (uses cached grid data):
If you already ran Stage 1 and have `./inventory_grid.csv` on your disk, running the command below will skip Stage 1 and immediately execute Stages 2, 3, and 4:
```bash
python main.py --stage all
```

### Parameters Guide:
- `--stage`: Stage to run: `grid`, `detail`, `appraisal`, or `all` (default: `all`).
- `--swipe-interval`: Cadence at which frames are extracted from swipe videos (default: `1.35`). Should match the swipe rhythm.
- `--workers`: Number of concurrent API workers (default: `5`). Paid-tier Gemini keys can safely increase this to `10` or `15` for faster processing.
- `--delay`: Optional request stagger delay in seconds to stay within API rate limit windows (default: `1.5`).

---

## 🛡️ Robustness & Resiliency Features

- **Pydantic Structured Outputs**: Vision scans are output directly into Pydantic models to guarantee data type safety.
- **Fail-Safe View Classification**: The Vision API explicitly categorizes each detail frame as `TOP` or `BOTTOM`. Mid-swipe or blurry transition frames are identified as `INVALID` and discarded.
- **Sliding Window Sequence Matcher**: Rather than naive index merging, the Stage 4 merger scans a sliding window of 15 items in chronological sequence to match detail/appraisal results with their grid item via **Species and CP** matching, preventing dataset shifts.
- **Exponential Backoff Retry**: Automatic error handlers capture network issues or Google API rate limit errors (like 503/504) and automatically retry up to 10 times with backoffs.
- **Resume Cache Capability**: Saves Stage 1 output to disk (`inventory_grid.csv`) so that lengthy vision operations do not have to be repeated from scratch.
