#!/usr/bin/env python3
"""
CSV Exporter Module for Pokémon Go Inventory Capture.
Exports deduplicated inventory items into structured CSV format.
"""

import csv
from pathlib import Path
from typing import List
from src.vision_parser import PokemonGridItem

class CSVExporter:
    def __init__(self, output_path: str = "./inventory.csv"):
        self.output_path = Path(output_path)

    def export(self, items: List[PokemonGridItem]) -> str:
        """
        Writes inventory items to CSV file and prints catalog summary.
        """
        fieldnames = [
            "id",
            "species",
            "cp",
            "is_shiny",
            "shadow_purified_state",
            "is_favorite",
            "gender",
            "form_or_costume"
        ]

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for idx, item in enumerate(items, 1):
                writer.writerow({
                    "id": idx,
                    "species": item.species,
                    "cp": item.cp,
                    "is_shiny": "TRUE" if item.is_shiny else "FALSE",
                    "shadow_purified_state": item.shadow_purified_state,
                    "is_favorite": "TRUE" if item.is_favorite else "FALSE",
                    "gender": item.gender,
                    "form_or_costume": item.form_or_costume or ""
                })

        print(f"\n================ INVENTORY SUMMARY ================")
        print(f" Output File    : {self.output_path.resolve()}")
        print(f" Total Cataloged: {len(items)} Pokémon")
        
        shinies = sum(1 for it in items if it.is_shiny)
        shadows = sum(1 for it in items if it.shadow_purified_state == "shadow")
        purified = sum(1 for it in items if it.shadow_purified_state == "purified")
        favorites = sum(1 for it in items if it.is_favorite)

        print(f" Shinies        : {shinies}")
        print(f" Shadows        : {shadows}")
        print(f" Purified       : {purified}")
        print(f" Favorites      : {favorites}")
        print(f"===================================================\n")

        return str(self.output_path.resolve())


if __name__ == "__main__":
    dummy_items = [
        PokemonGridItem(cp=1500, species="Bulbasaur", is_shiny=False, shadow_purified_state="none", is_favorite=True, gender="male", row_index=1, col_index=1),
        PokemonGridItem(cp=1450, species="Ivysaur", is_shiny=True, shadow_purified_state="none", is_favorite=False, gender="female", row_index=1, col_index=2),
        PokemonGridItem(cp=2200, species="Venusaur", is_shiny=False, shadow_purified_state="shadow", is_favorite=True, gender="male", row_index=2, col_index=1),
    ]
    exporter = CSVExporter("./test_inventory.csv")
    exporter.export(dummy_items)
