#!/usr/bin/env python3
"""
Deduplication Engine Module for Pokémon Go Inventory Capture.
Deduplicates overlapping rows across sequential screen frames recorded in Pokédex sort order.
"""

from typing import List, Dict, Tuple, Optional
from src.vision_parser import PokemonGridItem, FrameAnalysisResult

class InventoryDeduper:
    def __init__(self, max_overlap_window: int = 12):
        self.max_overlap_window = max_overlap_window

    def item_signature(self, item: PokemonGridItem) -> Tuple:
        """
        Creates a comparison fingerprint signature for a single Pokémon item.
        """
        return (
            item.species.strip().lower(),
            item.cp,
            item.is_shiny,
            item.shadow_purified_state,
            item.is_favorite,
            item.gender,
            (item.form_or_costume or "").strip().lower()
        )

    def find_overlap_offset(self, catalog_items: List[PokemonGridItem], frame_items: List[PokemonGridItem]) -> int:
        """
        Finds how many leading items in frame_items overlap with trailing items in catalog_items.
        Returns the number of leading frame_items to skip.
        """
        if not catalog_items or not frame_items:
            return 0

        catalog_sigs = [self.item_signature(it) for it in catalog_items]
        frame_sigs = [self.item_signature(it) for it in frame_items]

        # Consider trailing slice of catalog up to max_overlap_window
        window_size = min(len(catalog_sigs), self.max_overlap_window)
        trailing_catalog = catalog_sigs[-window_size:]

        # Search for longest matching prefix of frame_sigs in trailing_catalog
        max_overlap_len = 0

        for frame_len in range(1, min(len(frame_sigs), window_size) + 1):
            frame_prefix = frame_sigs[:frame_len]
            
            # Check if frame_prefix matches any contiguous slice ending at the end of trailing_catalog
            for start_idx in range(len(trailing_catalog) - frame_len + 1):
                if trailing_catalog[start_idx : start_idx + frame_len] == frame_prefix:
                    # Preference given to matches that extend to the tail of catalog
                    if start_idx + frame_len == len(trailing_catalog):
                        max_overlap_len = max(max_overlap_len, frame_len)

        return max_overlap_len

    def process_frames(self, frame_results: List[FrameAnalysisResult]) -> List[PokemonGridItem]:
        """
        Deduplicates a sequential sequence of FrameAnalysisResults into a single catalog list.
        """
        catalog: List[PokemonGridItem] = []

        for frame_idx, frame in enumerate(frame_results):
            if not frame.items:
                continue

            if not catalog:
                catalog.extend(frame.items)
                print(f"[Deduper] Frame 1 ({frame.frame_file}): Added initial {len(frame.items)} items.")
                continue

            overlap_count = self.find_overlap_offset(catalog, frame.items)
            new_items = frame.items[overlap_count:]

            if new_items:
                catalog.extend(new_items)
                print(f"[Deduper] Frame {frame_idx + 1} ({frame.frame_file}): Skipped {overlap_count} overlapping items, added {len(new_items)} new items. Total catalog: {len(catalog)}")
            else:
                print(f"[Deduper] Frame {frame_idx + 1} ({frame.frame_file}): All {overlap_count} items overlapped with previous frame.")

        return catalog


if __name__ == "__main__":
    # Self-test with synthetic overlapping frame data
    dummy_item1 = PokemonGridItem(cp=1500, species="Bulbasaur", is_shiny=False, shadow_purified_state="none", is_favorite=True, gender="male", row_index=1, col_index=1)
    dummy_item2 = PokemonGridItem(cp=1450, species="Ivysaur", is_shiny=True, shadow_purified_state="none", is_favorite=False, gender="female", row_index=1, col_index=2)
    dummy_item3 = PokemonGridItem(cp=2200, species="Venusaur", is_shiny=False, shadow_purified_state="shadow", is_favorite=True, gender="male", row_index=2, col_index=1)

    f1 = FrameAnalysisResult(frame_file="frame_01.png", items=[dummy_item1, dummy_item2])
    f2 = FrameAnalysisResult(frame_file="frame_02.png", items=[dummy_item2, dummy_item3])

    deduper = InventoryDeduper()
    res = deduper.process_frames([f1, f2])
    print(f"Self-test output count: {len(res)} (Expected: 3)")
