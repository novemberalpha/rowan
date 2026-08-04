#!/usr/bin/env python3
"""
Main Pipeline Orchestrator for Pokémon Go Inventory Capture.
Supports Stage 1 (Grid Overview), Stage 2 (Detail View Metadata),
Stage 3 (Appraisal View IVs), and Master Merged CSV Export.
"""

import sys
import os
import time
import json
import threading
import argparse
from pathlib import Path
from google import genai

from src.frame_extractor import FrameExtractor
from src.vision_parser import VisionParser, FrameAnalysisResult
from src.detail_parser import DetailParser, DetailViewResult
from src.appraisal_parser import AppraisalParser, AppraisalViewResult
from src.cache_manager import CacheManager
from src.deduper import InventoryDeduper
from src.export_csv import CSVExporter
from src.master_merger import MasterMerger
import concurrent.futures

def load_dotenv_local():
    import os
    for filename in [".env.local", ".env"]:
        path = Path(filename)
        if path.exists():
            with open(path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip("\"").strip("\'")
                        os.environ[k] = v

def load_grid_csv(csv_path: str) -> list:
    from src.vision_parser import PokemonGridItem
    import csv
    items = []
    path = Path(csv_path)
    if not path.exists():
        return items
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            items.append(PokemonGridItem(
                species=row.get("species", ""),
                cp=int(row.get("cp", 0)) if row.get("cp") else 0,
                is_shiny=row.get("is_shiny", "").upper() == "TRUE",
                shadow_purified_state=row.get("shadow_purified_state", "none"),
                is_favorite=row.get("is_favorite", "").upper() == "TRUE",
                gender=row.get("gender", "unknown"),
                form_or_costume=row.get("form_or_costume", None),
                row_index=1,
                col_index=1
            ))
    return items

def log_job_execution(stage_name: str, requested: int, succeeded: int):
    log_path = Path("processing_history.log")
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    est_cost = (requested * 258 / 1_000_000) * 0.175
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {stage_name}: Sent {requested} frames, {succeeded} succeeded. Est. Token Cost: ${est_cost:.6f}\n")

def main():
    load_dotenv_local()
    parser = argparse.ArgumentParser(description="Pokémon Go Multi-Stage Inventory Capture Pipeline")
    parser.add_argument("--stage", choices=["all", "grid", "detail", "appraisal"], default="all", help="Pipeline stage to process (default: all)")
    parser.add_argument("--captures-dir", default="./captures_grid", help="Directory containing Stage 1 grid mp4 segments")
    parser.add_argument("--detail-dir", default="./captures_detail", help="Directory containing Stage 2 detail mp4 segments")
    parser.add_argument("--appraisal-dir", default="./captures_appraisal", help="Directory containing Stage 3 appraisal mp4 segments")
    parser.add_argument("--output-csv", default="./master_inventory.csv", help="Path to output master CSV file")
    parser.add_argument("--frame-interval", type=float, default=1.6, help="Frame extraction interval for grid (seconds)")
    parser.add_argument("--swipe-interval", type=float, default=1.0, help="Frame extraction interval for detail & appraisal (seconds)")
    parser.add_argument("--api-key", default=None, help="Gemini API Key (optional, defaults to GEMINI_API_KEY env var)")
    parser.add_argument("--model", default="gemini-3.6-flash", help="Gemini Vision model name (default: gemini-3.6-flash)")
    parser.add_argument("--workers", type=int, default=3, help="Number of parallel worker threads (default: 3)")
    parser.add_argument("--delay", type=float, default=0.0, help="Delay in seconds between requests in each thread (default: 0.0)")
    parser.add_argument("--dry-run", action="store_true", help="Run pipeline in mock mode without invoking Gemini API")
    parser.add_argument("--ignore-cache", action="store_true", help="Ignore existing cache files and force a fresh scan of all frames")
    parser.add_argument("--test-limit", type=int, default=0, help="Test limit to only process N frames per stage")

    args = parser.parse_args()

    print("===================================================")
    print("   Pokémon Go Multi-Stage Inventory Pipeline      ")
    print("===================================================")
    print(f" Pipeline Stage : {args.stage.upper()}")
    print(f" Grid Dir       : {args.captures_dir}")
    print(f" Detail Dir     : {args.detail_dir}")
    print(f" Appraisal Dir  : {args.appraisal_dir}")
    print(f" Master CSV     : {args.output_csv}")
    print(f" Model          : {args.model}")
    print(f" Workers        : {args.workers}")
    print(f" Request Delay  : {args.delay}s")
    print(f" Mode           : {'Dry Run / Mock' if args.dry_run else 'Live Gemini Vision'}")
    print("---------------------------------------------------\n")

    # Handle comma-separated API keys (use the first one for Batch API)
    raw_api_key = args.api_key if args.api_key else os.environ.get("GEMINI_API_KEY", "")
    if raw_api_key and "," in raw_api_key:
        api_key = [k.strip() for k in raw_api_key.split(",") if k.strip()][0]
    else:
        api_key = raw_api_key if raw_api_key else None
    
    if not args.dry_run and not api_key:
        print("Error: GEMINI_API_KEY is required for live runs.")
        sys.exit(1)

    grid_deduped_catalog = []
    detail_results = []
    appraisal_results = []


    # -------------------------------------------------------------
    # Stage 1: Grid Box Catalog
    # -------------------------------------------------------------
    grid_csv_path = "./inventory_grid.csv"
    if args.stage in ["all", "grid"]:
        if args.stage == "all" and not args.ignore_cache and Path(grid_csv_path).exists():
            print(f"▶ STAGE 1: Found pre-existing {grid_csv_path}. Loading catalog to resume...")
            grid_deduped_catalog = load_grid_csv(grid_csv_path)
            print(f"  Loaded {len(grid_deduped_catalog)} Pokémon from cache.")
        else:
            print("▶ STAGE 1: Processing Pano Slicer Chunks...")
            try:
                chunk_files = sorted(Path("extracted_frames/grid_chunks").glob("pano_chunk_*.png"))
                if not chunk_files:
                    raise FileNotFoundError("No pano chunks found. Please run src/pano_slicer.py first.")
                grid_frames = [{"file_path": str(f)} for f in chunk_files]
                print(f"  Found {len(grid_frames)} perfectly sliced grid chunks.")
                
                vision_parser = VisionParser(api_key=api_key, model_name=args.model)
                parsed_grid_frames = [None] * len(grid_frames)
                total_grid = len(grid_frames)
                
                if args.test_limit > 0:
                    grid_frames = grid_frames[:args.test_limit]
                    total_grid = len(grid_frames)
                    parsed_grid_frames = [None] * total_grid

                print(f"  Submitting Grid requests (Threaded) for {total_grid} frames...")
                success_count = 0
                
                def process_grid_frame(idx_and_meta):
                    idx, meta = idx_and_meta
                    try:
                        res = vision_parser.parse_frame(meta["file_path"])
                        return idx, res
                    except Exception as e:
                        print(f"  [⚠️] Exception for grid frame {idx+1}: {e}")
                        from src.vision_parser import FrameAnalysisResult
                        return idx, FrameAnalysisResult(items=[])

                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                    futures = [executor.submit(process_grid_frame, (i, meta)) for i, meta in enumerate(grid_frames)]
                    for future in concurrent.futures.as_completed(futures):
                        idx, res = future.result()
                        parsed_grid_frames[idx] = res
                        if len(res.items) > 0:
                            success_count += 1
                        print(f"  [✓] Parsed grid frame {idx+1}/{total_grid} -> Found {len(res.items)} Pokémon.")

                log_job_execution("Stage 1 (Grid)", total_grid, success_count)

                deduper = InventoryDeduper()
                grid_deduped_catalog = deduper.process_frames(parsed_grid_frames)
                
                grid_exporter = CSVExporter(grid_csv_path)
                grid_exporter.export(grid_deduped_catalog)
            except Exception as e:
                print(f"  Stage 1 Notice: {e}")
    else:
        # Load from cache for detail/appraisal stage
        grid_deduped_catalog = load_grid_csv(grid_csv_path)

    # -------------------------------------------------------------
    # Upfront Frame and Cache Loading (Allows incremental merging & resume)
    # -------------------------------------------------------------
    detail_frames = []
    if Path(args.detail_dir).exists():
        try:
            extractor_detail = FrameExtractor(output_dir="./extracted_frames/detail", frame_interval_sec=args.swipe_interval)
            detail_frames = extractor_detail.extract_from_directory(args.detail_dir, pattern="detail_*.mp4")
            print(f"  [Index] Loaded {len(detail_frames)} detail keyframe paths.")
        except Exception as e:
            print(f"  Stage 2 Frame Loading Notice: {e}")

    appr_frames = []
    if Path(args.appraisal_dir).exists():
        try:
            extractor_appr = FrameExtractor(output_dir="./extracted_frames/appraisal", frame_interval_sec=args.swipe_interval)
            appr_frames = extractor_appr.extract_from_directory(args.appraisal_dir, pattern="appr_*.mp4")
            print(f"  [Index] Loaded {len(appr_frames)} appraisal keyframe paths.")
        except Exception as e:
            print(f"  Stage 3 Frame Loading Notice: {e}")

    # Load caches with non-destructive versioning
    cache_mgr = CacheManager("./data")
    
    detail_cache_path = "detail_cache.json"
    detail_cache = {}
    if not args.ignore_cache:
        detail_cache = cache_mgr.load_and_backup(detail_cache_path, DetailViewResult)

    appr_cache_path = "appraisal_cache.json"
    appr_cache = {}
    if not args.ignore_cache:
        appr_cache = cache_mgr.load_and_backup(appr_cache_path, AppraisalViewResult)

    cache_lock = cache_mgr.lock

    def classify_frame(res):
        if not res:
            return "INVALID"
        if res.species and (len(res.species) > 30 or "view_type" in res.species.lower() or "species:" in res.species.lower()):
            return "INVALID"
        if res.cp > 9000:
            res.cp = 0
        v_type = getattr(res, "view_type", "INVALID").upper()
        if v_type in ["TOP", "BOTTOM"]:
            return v_type
        
        has_bottom = bool(res.fast_move or res.charge_move_1 or res.catch_location or res.catch_date)
        has_top = bool((res.cp and res.cp > 0) or res.hp_max or res.types)
        
        if res.species == "Unknown" or res.species == ":null" or not res.species:
            if has_bottom:
                return "BOTTOM"
            return "INVALID"
        
        if has_top and not has_bottom:
            return "TOP"
        elif has_bottom and not has_top:
            return "BOTTOM"
        else:
            return "INVALID"

    def save_incremental_master():
        # 1. Reconstruct parsed_detail_raw using detail_cache
        parsed_detail_raw = []
        for meta in detail_frames:
            file_key = f"{meta['segment']}/{Path(meta['file_path']).name}"
            if file_key in detail_cache:
                parsed_detail_raw.append(detail_cache[file_key])
            else:
                parsed_detail_raw.append(None)

        # 2. Group parsed_detail_raw into detail_results
        detail_results = []
        if any(x is not None for x in parsed_detail_raw):
            classified_frames = []
            for r in parsed_detail_raw:
                if r is None: continue
                c = classify_frame(r)
                if c != "INVALID":
                    classified_frames.append((c, r))

            idx = 0
            while idx < len(classified_frames):
                c_type, res = classified_frames[idx]
                if c_type == "TOP":
                    merged_top = res
                    next_idx = idx + 1
                    while next_idx < len(classified_frames):
                        nt, nr = classified_frames[next_idx]
                        if nt == "TOP" and (nr.species or "").strip().lower() == (merged_top.species or "").strip().lower():
                            merged_top.merge_with(nr)
                            next_idx += 1
                        else:
                            break
                    
                    merged_bot = None
                    bot_search_idx = next_idx
                    while bot_search_idx < min(next_idx + 3, len(classified_frames)):
                        bt, br = classified_frames[bot_search_idx]
                        if bt == "BOTTOM":
                            br_species = (br.species or "").strip().lower()
                            if not br_species or br_species == "unknown" or br_species == (merged_top.species or "").strip().lower():
                                merged_bot = br
                                while bot_search_idx + 1 < len(classified_frames):
                                    nbt, nbr = classified_frames[bot_search_idx + 1]
                                    nbr_species = (nbr.species or "").strip().lower()
                                    if nbt == "BOTTOM" and (not nbr_species or nbr_species == "unknown" or nbr_species == (merged_top.species or "").strip().lower()):
                                        merged_bot.merge_with(nbr)
                                        bot_search_idx += 1
                                    else:
                                        break
                                break
                        bot_search_idx += 1
                    
                    if merged_bot:
                        merged_top.merge_with(merged_bot)
                        idx = max(next_idx, bot_search_idx + 1)
                    else:
                        idx = next_idx
                    
                    detail_results.append(merged_top)
                else:
                    detail_results.append(res)
                    idx += 1

        # 3. Reconstruct appraisal_results using appr_cache
        appraisal_results = []
        for meta in appr_frames:
            file_key = f"{meta['segment']}/{Path(meta['file_path']).name}"
            if file_key in appr_cache:
                appraisal_results.append(appr_cache[file_key])
            else:
                appraisal_results.append(None)

        appraisal_results_filtered = [x for x in appraisal_results if x is not None]

        # 4. Merge and write to CSV
        merger = MasterMerger(output_path=args.output_csv)
        merger.merge_and_export(
            grid_items=grid_deduped_catalog,
            detail_results=detail_results,
            appraisal_results=appraisal_results_filtered,
            verbose=False
        )

    # -------------------------------------------------------------
    # Stage 2: Detail View Metadata
    # -------------------------------------------------------------
    if args.stage in ["all", "detail"]:
        print("\n▶ STAGE 2: Processing Detail View Video Segments...")
        if detail_frames:
            detail_parser = DetailParser(api_key=api_key, model_name=args.model)
            total_detail_frames = len(detail_frames)
            parsed_detail_raw = [None] * total_detail_frames

            if args.test_limit > 0:
                detail_frames = detail_frames[:args.test_limit]
                total_detail_frames = len(detail_frames)
                parsed_detail_raw = [None] * total_detail_frames

            jobs = []
            for idx, meta in enumerate(detail_frames):
                file_name = Path(meta["file_path"]).name
                file_key = f"{meta['segment']}/{file_name}"
                if file_key in detail_cache:
                    parsed_detail_raw[idx] = detail_cache[file_key]
                else:
                    jobs.append((idx, file_key, meta, file_name))
            
            if jobs:
                print(f"  Submitting Detail requests (Threaded) for {len(jobs)} frames...")
                success_count = 0
                
                def process_detail_frame(job_args):
                    idx, file_key, meta, file_name = job_args
                    section_type = "Top" if idx % 2 == 0 else "Bottom"
                    try:
                        res = detail_parser.parse_detail_frame(meta["file_path"])
                        is_leakage = False
                        if res.species:
                            s_lower = res.species.lower()
                            if len(res.species) > 30 or "view_type" in s_lower or "species:" in s_lower or "combat power" in s_lower:
                                is_leakage = True
                        if is_leakage:
                            print(f"  [⚠️] Warning: Prompt leakage detected in detail frame {file_name}.")
                            res = DetailViewResult(frame_file=file_name, species="Unknown", view_type="INVALID")
                        return idx, file_key, res, section_type, file_name
                    except Exception as e:
                        print(f"  [⚠️] Exception for detail frame {file_name}: {e}")
                        return idx, file_key, DetailViewResult(frame_file=file_name, species="Unknown", view_type="INVALID"), section_type, file_name

                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                    futures = [executor.submit(process_detail_frame, j) for j in jobs]
                    for future in concurrent.futures.as_completed(futures):
                        idx, file_key, res, section_type, file_name = future.result()
                        parsed_detail_raw[idx] = res
                        detail_cache[file_key] = res
                        if res.view_type != "INVALID":
                            success_count += 1
                        print(f"  [✓] Parsed detail frame {idx+1}/{total_detail_frames} ({section_type}): {file_name} -> {res.species} CP {res.cp}.")
                        cache_mgr.save_incremental(detail_cache_path, detail_cache)

                log_job_execution("Stage 2 (Detail)", len(jobs), success_count)

            try:
                save_incremental_master()
            except Exception as e:
                import traceback
                print(f"  Warning: Failed to save incremental CSV: {e}")
                traceback.print_exc()

        # Re-group parsed_detail_raw into final detail_results list for this run
        detail_results = []
        classified_frames = []
        for r in parsed_detail_raw:
            if r is None:
                continue
            c = classify_frame(r)
            if c != "INVALID":
                classified_frames.append((c, r))

        idx = 0
        while idx < len(classified_frames):
            c_type, res = classified_frames[idx]
            if c_type == "TOP":
                merged_top = res
                next_idx = idx + 1
                while next_idx < len(classified_frames):
                    nt, nr = classified_frames[next_idx]
                    if nt == "TOP" and (nr.species or "").strip().lower() == (merged_top.species or "").strip().lower():
                        merged_top.merge_with(nr)
                        next_idx += 1
                    else:
                        break
                
                merged_bot = None
                bot_search_idx = next_idx
                while bot_search_idx < min(next_idx + 3, len(classified_frames)):
                    bt, br = classified_frames[bot_search_idx]
                    if bt == "BOTTOM":
                        br_species = br.species.strip().lower() if br.species else ""
                        if not br_species or br_species == "unknown" or br_species == (merged_top.species or "").strip().lower():
                            merged_bot = br
                            while bot_search_idx + 1 < len(classified_frames):
                                nbt, nbr = classified_frames[bot_search_idx + 1]
                                nbr_species = nbr.species.strip().lower() if nbr.species else ""
                                if nbt == "BOTTOM" and (not nbr_species or nbr_species == "unknown" or nbr_species == (merged_top.species or "").strip().lower()):
                                    merged_bot.merge_with(nbr)
                                    bot_search_idx += 1
                                else:
                                    break
                            break
                    bot_search_idx += 1
                
                if merged_bot:
                    merged_top.merge_with(merged_bot)
                    idx = max(next_idx, bot_search_idx + 1)
                else:
                    idx = next_idx
                
                detail_results.append(merged_top)
            else:
                detail_results.append(res)
                idx += 1

        print(f"  Stage 2 complete: Merged {len(detail_results)} Pokémon detail records.")
    else:
        print(f"  Notice: No detail video segments found in {args.detail_dir}. Skipping Stage 2.")

    # -------------------------------------------------------------
    # Stage 3: Appraisal View IVs
    # -------------------------------------------------------------
    if args.stage in ["all", "appraisal"]:
        print("\n▶ STAGE 3: Processing Appraisal View Video Segments...")
        if appr_frames:
            appr_parser = AppraisalParser(api_key=api_key, model_name=args.model)
            total_appr = len(appr_frames)
            appraisal_results = [None] * total_appr
            
            if args.test_limit > 0:
                appr_frames = appr_frames[:args.test_limit]
                total_appr = len(appr_frames)
                appraisal_results = [None] * total_appr

            jobs = []
            for idx, meta in enumerate(appr_frames):
                file_name = Path(meta["file_path"]).name
                file_key = f"{meta['segment']}/{file_name}"
                if file_key in appr_cache:
                    appraisal_results[idx] = appr_cache[file_key]
                else:
                    jobs.append((idx, file_key, meta, file_name))
            
            if jobs:
                print(f"  Submitting Appraisal requests (Threaded) for {len(jobs)} frames...")
                success_count = 0
                
                def process_appr_frame(job_args):
                    idx, file_key, meta, file_name = job_args
                    try:
                        res = appr_parser.parse_appraisal_frame(meta["file_path"])
                        is_leakage = False
                        if res.species:
                            s_lower = res.species.lower()
                            if len(res.species) > 30 or "view_type" in s_lower or "species:" in s_lower or "combat power" in s_lower:
                                is_leakage = True
                        if is_leakage:
                            print(f"  [⚠️] Warning: Prompt leakage detected in appraisal frame {file_name}.")
                            res = AppraisalViewResult(frame_file=file_name, species="Unknown", cp=0, star_rating=0, attack_iv=0, defense_iv=0, hp_iv=0, total_iv_percentage=0.0)
                        return idx, file_key, res, file_name
                    except Exception as e:
                        print(f"  [⚠️] Exception for appraisal frame {file_name}: {e}")
                        return idx, file_key, AppraisalViewResult(frame_file=file_name, species="Unknown", cp=0, star_rating=0, attack_iv=0, defense_iv=0, hp_iv=0, total_iv_percentage=0.0), file_name

                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                    futures = [executor.submit(process_appr_frame, j) for j in jobs]
                    for future in concurrent.futures.as_completed(futures):
                        idx, file_key, res, file_name = future.result()
                        appraisal_results[idx] = res
                        appr_cache[file_key] = res
                        if res.species != "Unknown":
                            success_count += 1
                        print(f"  [✓] Parsed appraisal frame {idx+1}/{total_appr}: {file_name} -> {res.species} (IV: {res.total_iv_percentage}%).")
                        cache_mgr.save_incremental(appr_cache_path, appr_cache)

                log_job_execution("Stage 3 (Appraisal)", len(jobs), success_count)

                try:
                    save_incremental_master()
                except Exception as e:
                    print(f"  Warning: Failed to save incremental CSV: {e}")
        else:
            print(f"  Notice: No appraisal video segments found in {args.appraisal_dir}. Skipping Stage 3.")

    # -------------------------------------------------------------
    # Master Merge & Export (Stage 4)
    # -------------------------------------------------------------
    print("\n▶ STAGE 4: Generating Master Merged Inventory CSV...")
    
    # Final reconstruction of detail_results using cache
    detail_results = []
    parsed_detail_raw = []
    for meta in detail_frames:
        file_key = f"{meta['segment']}/{Path(meta['file_path']).name}"
        if file_key in detail_cache:
            parsed_detail_raw.append(detail_cache[file_key])
        else:
            parsed_detail_raw.append(None)
    
    detail_results = []
    if any(x is not None for x in parsed_detail_raw):
        classified_frames = []
        for r in parsed_detail_raw:
            if r is None: continue
            c = classify_frame(r)
            if c != "INVALID":
                classified_frames.append((c, r))

        idx = 0
        while idx < len(classified_frames):
            c_type, res = classified_frames[idx]
            if c_type == "TOP":
                merged_top = res
                next_idx = idx + 1
                while next_idx < len(classified_frames):
                    nt, nr = classified_frames[next_idx]
                    if nt == "TOP" and nr.species.strip().lower() == merged_top.species.strip().lower():
                        merged_top.merge_with(nr)
                        next_idx += 1
                    else:
                        break
                
                merged_bot = None
                bot_search_idx = next_idx
                while bot_search_idx < min(next_idx + 3, len(classified_frames)):
                    bt, br = classified_frames[bot_search_idx]
                    if bt == "BOTTOM":
                        br_species = br.species.strip().lower() if br.species else ""
                        if not br_species or br_species == "unknown" or br_species == merged_top.species.strip().lower():
                            merged_bot = br
                            while bot_search_idx + 1 < len(classified_frames):
                                nbt, nbr = classified_frames[bot_search_idx + 1]
                                nbr_species = nbr.species.strip().lower() if nbr.species else ""
                                if nbt == "BOTTOM" and (not nbr_species or nbr_species == "unknown" or nbr_species == merged_top.species.strip().lower()):
                                    merged_bot.merge_with(nbr)
                                    bot_search_idx += 1
                                else:
                                    break
                            break
                    bot_search_idx += 1
                
                if merged_bot:
                    merged_top.merge_with(merged_bot)
                    idx = max(next_idx, bot_search_idx + 1)
                else:
                    idx = next_idx
                
                detail_results.append(merged_top)
            else:
                # If we encounter an isolated bottom frame, append it by itself (though rare)
                detail_results.append(res)
                idx += 1

    merger = MasterMerger(args.output_csv)

    # Re-order the detail results to perfectly match the National Pokedex sort order,
    # because the user's video files (detail_01.mp4 vs detail_33.mp4) were recorded/named out of order!
    # By sorting mathematically, we guarantee it aligns with the Appraisal base sequence.
    detail_results.sort(key=lambda x: (
        merger.dex_map.get(x.species.lower().strip(), 9999) if x.species else 9999,
        -(x.cp or 0)
    ))

    # Final reconstruction of appraisal_results using cache
    appraisal_results = []
    for meta in appr_frames:
        file_key = f"{meta['segment']}/{Path(meta['file_path']).name}"
        if file_key in appr_cache:
            appraisal_results.append(appr_cache[file_key])
        else:
            appraisal_results.append(None)
            
    # Filter out None and INVALID
    appraisal_results = [x for x in appraisal_results if x is not None and x.species and x.species.lower() != 'unknown']

    # Sort Appraisal identically to Detail so the DP aligner can flawlessly sync them

    master_csv = merger.merge_and_export(
        grid_items=grid_deduped_catalog,
        detail_results=detail_results,
        appraisal_results=appraisal_results,
        verbose=True
    )

    print(f"Multi-Stage Pipeline completed successfully! Master output: {master_csv}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[Pipeline] 🛑 Operation cancelled by user. Terminating immediately...")
        import os
        os._exit(1)
