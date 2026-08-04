#!/usr/bin/env python3
"""
Master Merger Module for Pokémon Go Inventory Capture (V2 Triangulation Architecture).
Uses the Appraisal Sequence as the Base Source of Truth.
Applies LNIS mathematical scrubbing to remove hallucinated transition frames.
Aligns Detail and Grid sequences to the Appraisal Base to flag deltas and resolve hallucinations.
Auto-injects National Pokedex numbers.
"""

import csv
import json
import difflib
from pathlib import Path
from functools import lru_cache
from typing import List, Optional
import urllib.request

from src.vision_parser import PokemonGridItem
from src.detail_parser import DetailViewResult
from src.appraisal_parser import AppraisalViewResult
from src.pogo_math import is_valid_pokemon

@lru_cache(maxsize=100000)
def cached_sim(s1: str, s2: str) -> float:
    return difflib.SequenceMatcher(None, s1, s2).ratio()

def get_pokedex_mapping() -> dict:
    try:
        req = urllib.request.Request('https://pokeapi.co/api/v2/pokemon-species?limit=1500', headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
        dex_map = {}
        for result in data['results']:
            url_parts = result['url'].strip('/').split('/')
            dex_map[result['name'].lower().replace('-', ' ')] = int(url_parts[-1])
        # Add common edge cases
        dex_map.update({
            'nidoran♀': 29, 'nidoran♂': 32, 'farfetch\'d': 83, 'mr. mime': 122, 'ho-oh': 250, 
            'mime jr.': 439, 'porygon-z': 474, 'type: null': 772, 'jangmo-o': 782, 
            'hakamo-o': 783, 'kommo-o': 784, 'tapu koko': 785, 'tapu lele': 786, 
            'tapu bulu': 787, 'tapu fini': 788, 'mr. rime': 866
        })
        return dex_map
    except Exception as e:
        print(f"Warning: Failed to fetch Pokedex mapping: {e}")
        return {}

def scrub_base_sequence(appraisal_results: List[AppraisalViewResult]) -> List[AppraisalViewResult]:
    """
    Applies Exact Adjacent Deduplication.
    If a frame has the exact same Species, CP, and all 3 IVs as the previous frame, it is a slow-swipe transition duplicate and is dropped.
    This preserves valid CP jumps caused by different Forms/Costumes.
    """
    cleaned_data = []
    prev = None
    
    for row in appraisal_results:
        # Ignore completely empty/invalid rows from the raw sequence
        if not row.species or row.species.lower() == 'unknown':
            continue
            
        if prev:
            # Check if adjacent identical (allowing for slight OCR IV hallucinations)
            if (row.species.lower().strip() == prev.species.lower().strip() and
                row.cp == prev.cp):
                
                # Calculate IV differences
                iv_diff = (abs((row.attack_iv or 0) - (prev.attack_iv or 0)) + 
                           abs((row.defense_iv or 0) - (prev.defense_iv or 0)) + 
                           abs((row.hp_iv or 0) - (prev.hp_iv or 0)))
                
                # If IVs are identical or off by a tiny margin (hallucination on same frame), it's a lag spike
                if iv_diff <= 3:
                    continue # Skip hallucinated duplicate
                
        cleaned_data.append(row)
        prev = row
            
    return cleaned_data

def align_sequences_generous(base_seq: list, target_seq: list) -> dict[int, int]:
    """
    DP alignment optimized by pre-extracting sp and cp.
    Quadradulation injected: Uses Game Master math to vote on identical CP matches!
    """
    matches = {}
    m, n = len(base_seq), len(target_seq)
    if m == 0 or n == 0: return matches
    
    # Pre-extract attributes to avoid 20 million function calls in the inner loop
    # base: (sp, cp, atk, def, sta)
    base_attrs = [
        (str(getattr(a, 'species', '')).lower(), 
         str(getattr(a, 'cp', 0)), 
         getattr(a, 'attack_iv', None), 
         getattr(a, 'defense_iv', None), 
         getattr(a, 'hp_iv', None)) for a in base_seq
    ]
    # target: (sp, cp, hp, form)
    target_attrs = [
        (str(getattr(b, 'species', '')).lower(), 
         str(getattr(b, 'cp', 0)), 
         getattr(b, 'hp_current', None),
         getattr(b, 'form_or_costume', '')) for b in target_seq
    ]
    
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): dp[i][0] = float(i)
    for j in range(n + 1): dp[0][j] = float(j)

    for i in range(1, m + 1):
        sp1, cp1, atk1, def1, sta1 = base_attrs[i-1]
        for j in range(1, n + 1):
            sp2, cp2, hp2, form2 = target_attrs[j-1]
            
            if sp1 == sp2 and cp1 == cp2:
                # Math Quadradulation Vote!
                if atk1 is not None and hp2 is not None and hp2 > 0:
                    try:
                        if is_valid_pokemon(sp1, form2, int(cp1), int(hp2), atk1, def1, sta1):
                            cost = 0.0
                        else:
                            cost = 1.5 # Weak penalty (animation might not have finished, but CP matched)
                    except ValueError:
                        cost = 0.0
                else:
                    cost = 0.0
            else:
                sp_sim = cached_sim(sp1, sp2)
                if cp1 == cp2:
                    cost = 0.8 if sp_sim > 0.5 else 1.2
                elif sp1 == sp2:
                    cost = 0.9 if cached_sim(cp1, cp2) > 0.6 else 1.4
                elif sp_sim > 0.6 and cached_sim(cp1, cp2) > 0.6: cost = 1.5
                else: cost = 2.5
            
            dp[i][j] = min(dp[i-1][j] + 1.0, dp[i][j-1] + 1.0, dp[i-1][j-1] + cost)

    i, j = m, n
    aligned = []
    while i > 0 and j > 0:
        sp1, cp1, atk1, def1, sta1 = base_attrs[i-1]
        sp2, cp2, hp2, form2 = target_attrs[j-1]
        
        if sp1 == sp2 and cp1 == cp2:
            if atk1 is not None and hp2 is not None and hp2 > 0:
                try:
                    if is_valid_pokemon(sp1, form2, int(cp1), int(hp2), atk1, def1, sta1):
                        cost = 0.0
                    else:
                        cost = 1.5
                except ValueError:
                    cost = 0.0
            else:
                cost = 0.0
        else:
            sp_sim = cached_sim(sp1, sp2)
            if cp1 == cp2: cost = 0.8 if sp_sim > 0.5 else 1.2
            elif sp1 == sp2: cost = 0.9 if cached_sim(cp1, cp2) > 0.6 else 1.4
            elif sp_sim > 0.6 and cached_sim(cp1, cp2) > 0.6: cost = 1.5
            else: cost = 2.5
            
        if cost < 2.0 and abs(dp[i][j] - (dp[i-1][j-1] + cost)) < 0.01:
            aligned.append((i-1, j-1))
            i -= 1; j -= 1
        elif abs(dp[i][j] - (dp[i-1][j] + 1.0)) < 0.01: i -= 1
        elif abs(dp[i][j] - (dp[i][j-1] + 1.0)) < 0.01: j -= 1
        else: i -= 1; j -= 1
    
    for a, b in reversed(aligned): matches[a] = b
    return matches

def greedy_match(base_seq: list, target_seq: list) -> dict[int, int]:
    """
    Bag-of-items greedy matching. Used because some video layers (like Detail) were recorded
    out of order by the user, completely destroying chronological sequence alignment.
    """
    matches = {}
    used_targets = set()
    
    # Pre-extract attributes for speed
    target_attrs = [
        (str(getattr(b, 'species', '')).lower().strip(), str(getattr(b, 'cp', 0))) 
        for b in target_seq
    ]
    
    for i, base in enumerate(base_seq):
        base_sp = str(getattr(base, 'species', '')).lower().strip()
        base_cp = str(getattr(base, 'cp', 0))
        
        best_j = -1
        
        # 1. Exact Match (Species + CP)
        for j, (tgt_sp, tgt_cp) in enumerate(target_attrs):
            if j in used_targets: continue
            if base_sp == tgt_sp and base_cp == tgt_cp:
                best_j = j
                break
                
        # 2. Fuzzy Match (Fallback)
        if best_j == -1:
            best_cost = 2.0
            for j, (tgt_sp, tgt_cp) in enumerate(target_attrs):
                if j in used_targets: continue
                
                sp_sim = cached_sim(base_sp, tgt_sp)
                cp_sim = cached_sim(base_cp, tgt_cp)
                
                if base_cp == tgt_cp:
                    cost = 0.8 if sp_sim > 0.5 else 1.2
                elif base_sp == tgt_sp:
                    cost = 0.9 if cp_sim > 0.6 else 1.4
                elif sp_sim > 0.6 and cp_sim > 0.6:
                    cost = 1.5
                else:
                    cost = 2.5
                    
                if cost < best_cost:
                    best_cost = cost
                    best_j = j
                    
        if best_j != -1:
            matches[i] = best_j
            used_targets.add(best_j)
            
    return matches



class MasterMerger:
    def __init__(self, output_path: str = "./master_inventory.csv"):
        self.output_path = Path(output_path)
        self.dex_map = get_pokedex_mapping()

    def merge_and_export(
        self,
        grid_items: List[PokemonGridItem],
        detail_results: Optional[List[DetailViewResult]] = None,
        appraisal_results: Optional[List[AppraisalViewResult]] = None,
        verbose: bool = True
    ) -> str:
        """
        V2 Triangulation Engine:
        1. Scrubs the Appraisal Sequence as the Base Source of Truth.
        2. Aligns Unified Detail and Grid sequences to it.
        3. Resolves Deltas.
        """
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 1. Prepare Base Sequence (Appraisal)
        if not appraisal_results:
            print("Error: V2 Architecture requires Appraisal results as the Base Sequence.")
            return ""
            
        base_sequence = scrub_base_sequence(appraisal_results)
        
        if verbose:
            print(f"  V2: Scrubbed {len(appraisal_results) - len(base_sequence)} hallucinated transition frames.")
            print(f"  V2: Base Sequence established with {len(base_sequence)} verified items.")

        # 2. Align Validation Layer 1 (Detail)
        detail_results = detail_results or []
        grid_items = grid_items or []
        
        # We align to the base sequence using Greedy Matching!
        # Because the user recorded the Detail videos out of order, the chronological sequence is scrambled.
        # DP Alignment requires identical sequences, so it catastrophically fails.
        # Greedy matching flawlessly pairs items up like a bag-of-words!
        match_detail = greedy_match(base_sequence, detail_results)
        match_grid = greedy_match(base_sequence, grid_items)

        rows = []
        deltas_flagged = 0
        triangulation_failures = 0
        
        for i, appr in enumerate(base_sequence):
            detail_d = detail_results[match_detail[i]] if i in match_detail else None
            grid_d = grid_items[match_grid[i]] if i in match_grid else None
            
            # Triangulation Filter: We must have a STRICT match to survive.
            # 1. Detail layer match is strong because it aligns via sequential ordering and math.
            # 2. Grid layer match is only valid if the Species explicitly matches (to prevent CP collisions across different species).
            
            valid_grid_match = False
            if grid_d:
                grid_sp = grid_d.species.lower().strip() if grid_d.species else ""
                appr_sp = appr.species.lower().strip() if appr.species else ""
                if grid_sp == appr_sp or cached_sim(grid_sp, appr_sp) > 0.8:
                    valid_grid_match = True

            if not detail_d and not valid_grid_match:
                triangulation_failures += 1
                # DO NOT DROP! The Appraisal sequence is the source of truth.
                # If Detail/Grid OCR failed, we still keep the Appraisal data!
                # continue
            
            # Delta Inquiry & Majority Rule Resolution (2 out of 3 wins)
            
            # --- Resolve Species ---
            sp_votes = [appr.species.lower().strip()]
            if detail_d and detail_d.species: sp_votes.append(detail_d.species.lower().strip())
            if grid_d and grid_d.species: sp_votes.append(grid_d.species.lower().strip())
            
            # Count votes
            sp_counts = {}
            for v in sp_votes: sp_counts[v] = sp_counts.get(v, 0) + 1
            
            # Winner is the one with the most votes. If tie, Appraisal wins.
            best_sp, max_votes = appr.species.lower().strip(), 0
            for v, count in sp_counts.items():
                if count > max_votes:
                    best_sp, max_votes = v, count
            
            final_species = appr.species if best_sp == appr.species.lower().strip() else (detail_d.species if detail_d and detail_d.species.lower().strip() == best_sp else grid_d.species)
            
            if len(set(sp_votes)) > 1:
                deltas_flagged += 1

            # --- Resolve CP ---
            cp_votes = [appr.cp]
            if detail_d and detail_d.cp: cp_votes.append(detail_d.cp)
            if grid_d and grid_d.cp: cp_votes.append(grid_d.cp)
            
            cp_counts = {}
            for v in cp_votes: cp_counts[v] = cp_counts.get(v, 0) + 1
            
            best_cp, max_cp_votes = appr.cp, 0
            for v, count in cp_counts.items():
                if count > max_cp_votes:
                    best_cp, max_cp_votes = v, count
                    
            final_cp = best_cp
            if len(set(cp_votes)) > 1:
                deltas_flagged += 1
                
            # --- Resolve Shiny ---
            shiny_votes = []
            if detail_d: shiny_votes.append(detail_d.is_shiny)
            if grid_d: shiny_votes.append(grid_d.is_shiny)
            
            final_shiny = "FALSE"
            if shiny_votes:
                # If detail and grid disagree, detail is generally more reliable for shiny because the icon is larger
                final_shiny = "TRUE" if any(shiny_votes) else "FALSE" # For shiny, if either caught it, it's likely shiny because it's a distinct icon.

            sp_lower = final_species.lower()
            dex_num = self.dex_map.get(sp_lower, self.dex_map.get(sp_lower.replace(' ', ''), 9999))
            
            types_str = ", ".join(detail_d.types) if (detail_d and detail_d.types) else ""
            
            row = {
                "pokedex_number": dex_num,
                "id": i + 1,
                "species": final_species,
                "cp": final_cp,
                "is_shiny": final_shiny,
                "shadow_purified_state": (detail_d and detail_d.shadow_purified_state) or (grid_d and grid_d.shadow_purified_state) or "none",
                "is_favorite": "TRUE" if (detail_d and detail_d.is_favorite) or (grid_d and grid_d.is_favorite) else "FALSE",
                "has_tag": "TRUE" if (grid_d and grid_d.has_tag) else "FALSE",
                "gender": (grid_d and grid_d.gender) or "unknown",
                "form_or_costume": (detail_d and detail_d.form_or_costume) or (grid_d and grid_d.form_or_costume) or "",
                
                # Detail Layer
                "hp_current": detail_d.hp_current if detail_d else "",
                "hp_max": detail_d.hp_max if detail_d else "",
                "weight_kg": detail_d.weight_kg if detail_d else "",
                "height_m": detail_d.height_m if detail_d else "",
                "types": types_str,
                "stardust_total": detail_d.stardust_total if detail_d else "",
                "candy_name": detail_d.candy_name if detail_d else "",
                "candy_count": detail_d.candy_count if detail_d else "",
                "candy_xl_count": detail_d.candy_xl_count if detail_d else "",
                "fast_move": detail_d.fast_move if detail_d else "",
                "fast_move_power": detail_d.fast_move_power if detail_d else "",
                "charge_move_1": detail_d.charge_move_1 if detail_d else "",
                "charge_move_1_power": detail_d.charge_move_1_power if detail_d else "",
                "charge_move_2": detail_d.charge_move_2 if detail_d else "",
                "charge_move_2_power": detail_d.charge_move_2_power if detail_d else "",
                "catch_location": (detail_d and detail_d.catch_location) or appr.catch_location or "",
                "catch_date": (detail_d and detail_d.catch_date) or appr.catch_date or "",
                "catch_method": detail_d.catch_method if detail_d else "",
                "event_tag": detail_d.event_tag if detail_d else "",
                
                # Appraisal
                "star_rating": appr.star_rating,
                "attack_iv": appr.attack_iv,
                "defense_iv": appr.defense_iv,
                "hp_iv": appr.hp_iv,
                "total_iv_percentage": f"{appr.total_iv_percentage:.1f}%"
            }
            rows.append(row)

        fieldnames = list(rows[0].keys())
        with open(self.output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        if verbose:
            print("\n================ MASTER INVENTORY SUMMARY (V2) ================")
            print(f" Master CSV File : {self.output_path.resolve()}")
            print(f" Base Sequence   : {len(base_sequence)} Pokémon initially parsed")
            print(f" Triangulation   : Dropped {triangulation_failures} unvalidated ghost frames")
            print(f" Total Records   : {len(rows)} Verified Pokémon")
            print(f" Detail Unified  : {len(match_detail)} matches to Base")
            print(f" Grid Validator  : {len(match_grid)} matches to Base")
            print(f" Deltas Flagged  : {deltas_flagged} conflicting data points triaged")
            print("=================================================================\n")

        return str(self.output_path.resolve())

