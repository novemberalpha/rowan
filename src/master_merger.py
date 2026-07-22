#!/usr/bin/env python3
"""
Master Merger Module for Pokémon Go Inventory Capture.
Combines Stage 1 (Grid), Stage 2 (Detail View), and Stage 3 (Appraisal View)
records into a unified master inventory CSV.
"""

import csv
from pathlib import Path
from typing import List, Dict, Optional
from src.vision_parser import PokemonGridItem
from src.detail_parser import DetailViewResult
from src.appraisal_parser import AppraisalViewResult

class MasterMerger:
    def __init__(self, output_path: str = "./master_inventory.csv"):
        self.output_path = Path(output_path)

    def merge_and_export(
        self,
        grid_items: List[PokemonGridItem],
        detail_results: Optional[List[DetailViewResult]] = None,
        appraisal_results: Optional[List[AppraisalViewResult]] = None,
        verbose: bool = True
    ) -> str:
        """
        Merges Stage 1, Stage 2, and Stage 3 data by positional index and fingerprint.
        """
        fieldnames = [
            "id",
            "species",
            "cp",
            "is_shiny",
            "shadow_purified_state",
            "is_favorite",
            "gender",
            "form_or_costume",
            # Stage 2 Detail Fields
            "hp_current",
            "hp_max",
            "weight_kg",
            "height_m",
            "types",
            "stardust_total",
            "candy_name",
            "candy_count",
            "candy_xl_count",
            "fast_move",
            "fast_move_power",
            "charge_move_1",
            "charge_move_1_power",
            "charge_move_2",
            "charge_move_2_power",
            "catch_location",
            "catch_date",
            "catch_method",
            "event_tag",
            # Stage 3 Appraisal IV Fields
            "star_rating",
            "attack_iv",
            "defense_iv",
            "hp_iv",
            "total_iv_percentage"
        ]

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        rows = []
        total_items = len(grid_items)

        detail_idx = 0
        appr_idx = 0

        for i in range(total_items):
            grid = grid_items[i]
            grid_species_lower = grid.species.strip().lower()

            # Find matching detail result
            detail = None
            if detail_results:
                matched_detail_idx = -1
                # 1. Look ahead in a window of 15 items for species + CP match
                for scan_offset in range(15):
                    idx = detail_idx + scan_offset
                    if idx >= len(detail_results):
                        break
                    d = detail_results[idx]
                    d_species = d.species.strip().lower() if d.species else ""
                    if d_species == grid_species_lower and d.cp > 0 and abs(d.cp - grid.cp) <= 15:
                        matched_detail_idx = idx
                        break
                
                # 2. If no species + CP match, look for species-only match in next 3 items
                if matched_detail_idx == -1:
                    for scan_offset in range(3):
                        idx = detail_idx + scan_offset
                        if idx >= len(detail_results):
                            break
                        d = detail_results[idx]
                        d_species = d.species.strip().lower() if d.species else ""
                        if d_species == grid_species_lower:
                            matched_detail_idx = idx
                            break
                
                if matched_detail_idx != -1:
                    detail = detail_results[matched_detail_idx]
                    detail_idx = matched_detail_idx + 1

            # Find matching appraisal result
            appraisal = None
            if appraisal_results:
                matched_appr_idx = -1
                # 1. Look ahead in a window of 15 items for species + CP match
                for scan_offset in range(15):
                    idx = appr_idx + scan_offset
                    if idx >= len(appraisal_results):
                        break
                    a = appraisal_results[idx]
                    a_species = a.species.strip().lower() if a.species else ""
                    if a_species == grid_species_lower and a.cp > 0 and abs(a.cp - grid.cp) <= 15:
                        matched_appr_idx = idx
                        break
                
                # 2. If no species + CP match, look for species-only match in next 3 items
                if matched_appr_idx == -1:
                    for scan_offset in range(3):
                        idx = appr_idx + scan_offset
                        if idx >= len(appraisal_results):
                            break
                        a = appraisal_results[idx]
                        a_species = a.species.strip().lower() if a.species else ""
                        if a_species == grid_species_lower:
                            matched_appr_idx = idx
                            break

                if matched_appr_idx != -1:
                    appraisal = appraisal_results[matched_appr_idx]
                    appr_idx = matched_appr_idx + 1

            types_str = ", ".join(detail.types) if (detail and detail.types) else ""

            row = {
                "id": i + 1,
                "species": (detail and detail.species) or grid.species,
                "cp": (detail and detail.cp) or grid.cp,
                "is_shiny": "TRUE" if grid.is_shiny else "FALSE",
                "shadow_purified_state": grid.shadow_purified_state,
                "is_favorite": "TRUE" if grid.is_favorite else "FALSE",
                "gender": grid.gender,
                "form_or_costume": grid.form_or_costume or "",
                # Detail view
                "hp_current": detail.hp_current if detail else "",
                "hp_max": detail.hp_max if detail else "",
                "weight_kg": detail.weight_kg if detail else "",
                "height_m": detail.height_m if detail else "",
                "types": types_str,
                "stardust_total": detail.stardust_total if detail else "",
                "candy_name": detail.candy_name if detail else "",
                "candy_count": detail.candy_count if detail else "",
                "candy_xl_count": detail.candy_xl_count if detail else "",
                "fast_move": detail.fast_move if detail else "",
                "fast_move_power": detail.fast_move_power if detail else "",
                "charge_move_1": detail.charge_move_1 if detail else "",
                "charge_move_1_power": detail.charge_move_1_power if detail else "",
                "charge_move_2": detail.charge_move_2 if detail else "",
                "charge_move_2_power": detail.charge_move_2_power if detail else "",
                "catch_location": (detail and detail.catch_location) or (appraisal and appraisal.catch_location) or "",
                "catch_date": (detail and detail.catch_date) or (appraisal and appraisal.catch_date) or "",
                "catch_method": detail.catch_method if detail else "",
                "event_tag": detail.event_tag if detail else "",
                # Appraisal view
                "star_rating": appraisal.star_rating if appraisal else "",
                "attack_iv": appraisal.attack_iv if appraisal else "",
                "defense_iv": appraisal.defense_iv if appraisal else "",
                "hp_iv": appraisal.hp_iv if appraisal else "",
                "total_iv_percentage": f"{appraisal.total_iv_percentage:.1f}%" if appraisal else ""
            }
            rows.append(row)

        with open(self.output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        if verbose:
            print("\n================ MASTER INVENTORY SUMMARY ================")
            print(f" Master CSV File : {self.output_path.resolve()}")
            print(f" Total Records   : {len(rows)} Pokémon cataloged")
            if detail_results:
                print(f" Detail Metadata : {len(detail_results)} records merged")
            if appraisal_results:
                print(f" Appraisal IVs   : {len(appraisal_results)} records merged")
            print("===========================================================\n")

        return str(self.output_path.resolve())


if __name__ == "__main__":
    grid_dummy = [PokemonGridItem(cp=351, species="Tinkatink", is_shiny=False, shadow_purified_state="none", is_favorite=True, gender="female")]
    detail_dummy = [DetailViewResult(frame_file="f1.png", species="Tinkatink", cp=351, hp_current=77, hp_max=77, weight_kg=12.76, height_m=0.49, types=["FAIRY", "STEEL"])]
    appraisal_dummy = [AppraisalViewResult(frame_file="f1.png", species="Tinkatink", cp=351, star_rating=3, attack_iv=12, defense_iv=15, hp_iv=12, total_iv_percentage=86.7)]

    merger = MasterMerger("./test_master_inventory.csv")
    merger.merge_and_export(grid_dummy, detail_dummy, appraisal_dummy)
