#!/usr/bin/env python3
"""
Main Pipeline Orchestrator for Pokémon Go Inventory Capture.
Supports Stage 1 (Grid Overview), Stage 2 (Detail View Metadata),
Stage 3 (Appraisal View IVs), and Master Merged CSV Export.
"""

import sys
import time
import json
import threading
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from src.frame_extractor import FrameExtractor
from src.vision_parser import VisionParser, FrameAnalysisResult
from src.detail_parser import DetailParser, DetailViewResult
from src.appraisal_parser import AppraisalParser, AppraisalViewResult
from src.deduper import InventoryDeduper
from src.export_csv import CSVExporter
from src.master_merger import MasterMerger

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

def main():
    load_dotenv_local()
    parser = argparse.ArgumentParser(description="Pokémon Go Multi-Stage Inventory Capture Pipeline")
    parser.add_argument("--stage", choices=["all", "grid", "detail", "appraisal"], default="all", help="Pipeline stage to process (default: all)")
    parser.add_argument("--captures-dir", default="./captures", help="Directory containing Stage 1 grid mp4 segments")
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

    api_key = None if args.dry_run else args.api_key

    grid_deduped_catalog = []
    detail_results = []
    appraisal_results = []


    # -------------------------------------------------------------
    # Stage 1: Grid Box Catalog
    # -------------------------------------------------------------
    grid_csv_path = "./inventory_grid.csv"
    if args.stage in ["all", "grid"]:
        if args.stage == "all" and Path(grid_csv_path).exists():
            print(f"▶ STAGE 1: Found pre-existing {grid_csv_path}. Loading catalog to resume...")
            grid_deduped_catalog = load_grid_csv(grid_csv_path)
            print(f"  Loaded {len(grid_deduped_catalog)} Pokémon from cache.")
        else:
            print("▶ STAGE 1: Processing Grid Box Video Segments...")
            extractor = FrameExtractor(output_dir="./extracted_frames/grid", frame_interval_sec=args.frame_interval)
            try:
                grid_frames = extractor.extract_from_directory(args.captures_dir, pattern="pogo_*.mp4")
                print(f"  Extracted {len(grid_frames)} grid keyframes.")
                
                vision_parser = VisionParser(api_key=api_key, model_name=args.model)
                parsed_grid_frames = [None] * len(grid_frames)
                total_grid = len(grid_frames)
                
                print(f"  Processing {total_grid} grid frames in parallel using {args.workers} workers...")

                def parse_one_grid(idx, meta):
                    # Stagger startup to prevent hitting concurrency rate limit instantly
                    time.sleep((idx % args.workers) * 0.6)
                    if args.delay > 0:
                        time.sleep(args.delay)
                    res = vision_parser.parse_frame(meta["file_path"])
                    print(f"  [✓] Parsed grid frame {idx+1}/{total_grid}: {Path(meta['file_path']).name} -> Found {len(res.items)} Pokémon.")
                    return idx, res

                with ThreadPoolExecutor(max_workers=args.workers) as executor:
                    futures = [executor.submit(parse_one_grid, idx, meta) for idx, meta in enumerate(grid_frames)]
                    for fut in futures:
                        idx, res = fut.result()
                        parsed_grid_frames[idx] = res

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

    # Load caches
    detail_cache_path = "./detail_cache.json"
    detail_cache = {}
    if Path(detail_cache_path).exists():
        try:
            with open(detail_cache_path, "r") as f:
                data = json.load(f)
                for k, v in data.items():
                    detail_cache[k] = DetailViewResult(**v)
            print(f"  Loaded {len(detail_cache)} detail records from cache.")
        except Exception as e:
            print(f"  Warning: Failed to load detail cache: {e}")

    appr_cache_path = "./appraisal_cache.json"
    appr_cache = {}
    if Path(appr_cache_path).exists():
        try:
            with open(appr_cache_path, "r") as f:
                data = json.load(f)
                for k, v in data.items():
                    appr_cache[k] = AppraisalViewResult(**v)
            print(f"  Loaded {len(appr_cache)} appraisal records from cache.")
        except Exception as e:
            print(f"  Warning: Failed to load appraisal cache: {e}")

    cache_lock = threading.Lock()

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

        # 4. Merge and write to CSV
        merger = MasterMerger(args.output_csv)
        merger.merge_and_export(
            grid_items=grid_deduped_catalog,
            detail_results=detail_results if detail_results else None,
            appraisal_results=appraisal_results if any(x is not None for x in appraisal_results) else None,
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

            print(f"  Processing {total_detail_frames} detail frames in parallel using {args.workers} workers...")

            def parse_one_detail(idx, meta):
                file_name = Path(meta["file_path"]).name
                file_key = f"{meta['segment']}/{file_name}"
                if file_key in detail_cache:
                    return idx, detail_cache[file_key]

                section_type = "Top" if idx % 2 == 0 else "Bottom"
                # Stagger startup only for the initial workers batch
                if idx < args.workers:
                    time.sleep(idx * 0.6)
                if args.delay > 0:
                    time.sleep(args.delay)
                res = detail_parser.parse_detail_frame(meta["file_path"])
                
                # Check for prompt leakage
                is_leakage = False
                if res.species:
                    s_lower = res.species.lower()
                    if len(res.species) > 30 or "view_type" in s_lower or "species:" in s_lower or "combat power" in s_lower:
                        is_leakage = True

                if is_leakage:
                    print(f"  [⚠️] Warning: Prompt leakage detected in detail frame {file_name}. Skipping cache stashing.")
                    res = DetailViewResult(frame_file=file_name, species="Unknown", view_type="INVALID")
                    return idx, res

                print(f"  [✓] Parsed detail frame {idx+1}/{total_detail_frames} ({section_type}): {file_name} -> {res.species} CP {res.cp}.")
                
                with cache_lock:
                    detail_cache[file_key] = res
                    try:
                        with open(detail_cache_path, "w") as f:
                            json.dump({k: v.model_dump() for k, v in detail_cache.items()}, f, indent=2)
                        save_incremental_master()
                    except Exception as e:
                        print(f"  Warning: Failed to save detail cache/incremental CSV: {e}")
                return idx, res

            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(parse_one_detail, idx, meta) for idx, meta in enumerate(detail_frames)]
                for fut in futures:
                    try:
                        idx, res = fut.result()
                        parsed_detail_raw[idx] = res
                    except Exception as e:
                        print(f"\n[⚠️ Stage 2 Error] Failed to process a detail frame: {e}")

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

            print(f"  Processing {total_appr} appraisal frames in parallel using {args.workers} workers...")

            def parse_one_appr(idx, meta):
                file_name = Path(meta["file_path"]).name
                file_key = f"{meta['segment']}/{file_name}"
                if file_key in appr_cache:
                    return idx, appr_cache[file_key]

                # Stagger startup only for the initial workers batch
                if idx < args.workers:
                    time.sleep(idx * 0.6)
                if args.delay > 0:
                    time.sleep(args.delay)
                res = appr_parser.parse_appraisal_frame(meta["file_path"])
                
                # Check for prompt leakage
                is_leakage = False
                if res.species:
                    s_lower = res.species.lower()
                    if len(res.species) > 30 or "view_type" in s_lower or "species:" in s_lower or "combat power" in s_lower:
                        is_leakage = True

                if is_leakage:
                    print(f"  [⚠️] Warning: Prompt leakage detected in appraisal frame {file_name}. Skipping cache stashing.")
                    res = AppraisalViewResult(frame_file=file_name, species="Unknown", star_rating=0, attack_iv=0, defense_iv=0, hp_iv=0, total_iv_percentage=0.0)
                    return idx, res

                print(f"  [✓] Parsed appraisal frame {idx+1}/{total_appr}: {file_name} -> {res.species} (IV: {res.total_iv_percentage}%).")
                
                with cache_lock:
                    appr_cache[file_key] = res
                    try:
                        with open(appr_cache_path, "w") as f:
                            json.dump({k: v.model_dump() for k, v in appr_cache.items()}, f, indent=2)
                        save_incremental_master()
                    except Exception as e:
                        print(f"  Warning: Failed to save appraisal cache/incremental CSV: {e}")
                return idx, res

            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(parse_one_appr, idx, meta) for idx, meta in enumerate(appr_frames)]
                for fut in futures:
                    try:
                        idx, res = fut.result()
                        appraisal_results[idx] = res
                    except Exception as e:
                        print(f"\n[⚠️ Stage 3 Error] Failed to process an appraisal frame: {e}")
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
    
    if any(x is not None for x in parsed_detail_raw):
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
                detail_results.append(res)
                idx += 1

    # Final reconstruction of appraisal_results using cache
    appraisal_results = []
    for meta in appr_frames:
        file_key = f"{meta['segment']}/{Path(meta['file_path']).name}"
        if file_key in appr_cache:
            appraisal_results.append(appr_cache[file_key])
        else:
            appraisal_results.append(None)

    merger = MasterMerger(args.output_csv)
    master_csv = merger.merge_and_export(
        grid_items=grid_deduped_catalog,
        detail_results=detail_results if detail_results else None,
        appraisal_results=appraisal_results if any(x is not None for x in appraisal_results) else None,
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
