#!/usr/bin/env python3
"""
Vision Parser Module for Pokémon Go Inventory Capture.
Uses Gemini Vision (via google-genai SDK) with Pydantic structured output
and automatic rate-limit backoff handling.
"""

import os
import time
from pathlib import Path
from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

class PokemonGridItem(BaseModel):
    cp: int = Field(description="Combat Power integer (e.g. 1500 for CP 1500)")
    species: str = Field(description="Pokémon species name")
    is_shiny: bool = Field(default=False, description="True if shiny sparkle icon is present on the card background or corner")
    shadow_purified_state: Literal["none", "shadow", "purified"] = Field(
        default="none", 
        description="'shadow' if purple flame aura/symbol is visible, 'purified' if blue purified aura/symbol is visible, else 'none'"
    )
    is_favorite: bool = Field(default=False, description="True if yellow favorite star icon is visible")
    has_tag: bool = Field(default=False, description="True if a small grey tag icon is visible next to the species name")
    is_weather_boosted: bool = Field(default=False, description="True if a weather boost icon (small kite-shaped symbol) is visible near the CP")
    gender: Literal["male", "female", "genderless", "unknown"] = Field(
        default="unknown",
        description="Gender symbol: 'male', 'female', 'genderless', or 'unknown'"
    )
    form_or_costume: Optional[str] = Field(
        default=None, 
        description="Special form or costume descriptor if present (e.g. 'Alolan', 'Galarian', 'Party Hat')"
    )
    row_index: int = Field(default=1, description="1-indexed row position from top to bottom")
    col_index: int = Field(default=1, description="1-indexed col position from left to right")


class FrameAnalysisResult(BaseModel):
    frame_file: str = Field(description="Filename of the analyzed screenshot")
    items: List[PokemonGridItem] = Field(default_factory=list, description="List of all Pokémon cards visible in the grid")


class VisionParser:
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-3.6-flash"):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model_name = model_name
        self.client = None

        if self.api_key:
            self.client = genai.Client(api_key=self.api_key, http_options={"timeout": 60000})
        else:
            print("[VisionParser] Warning: GEMINI_API_KEY not set. Operating in mock/dry-run mode.")

    def parse_frame(self, frame_path: str, max_retries: int = 10) -> FrameAnalysisResult:
        """
        Parses a single frame image using Gemini Vision with automatic 429 rate-limit backoff.
        """
        path = Path(frame_path)
        if not path.exists():
            raise FileNotFoundError(f"Frame image not found: {path}")

        if not self.client:
            return FrameAnalysisResult(
                frame_file=path.name,
                items=[
                    PokemonGridItem(
                        cp=1498,
                        species="Bulbasaur",
                        is_shiny=False,
                        shadow_purified_state="none",
                        is_favorite=True,
                        has_tag=False,
                        is_weather_boosted=False,
                        gender="male",
                        form_or_costume=None,
                        row_index=1,
                        col_index=1
                    )
                ]
            )

        from PIL import Image
        import io

        try:
            with Image.open(path) as img:
                if img.width > 600:
                    w_percent = (600 / float(img.width))
                    h_size = int((float(img.height) * float(w_percent)))
                    img = img.resize((600, h_size), Image.Resampling.LANCZOS)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=80)
                image_bytes = buf.getvalue()
                mime_type = "image/jpeg"
        except Exception as e:
            print(f"\n[VisionParser] Warning: PIL compression failed, falling back to raw upload: {e}")
            with open(path, "rb") as f:
                image_bytes = f.read()
            mime_type = "image/png"

        prompt = """
        Examine this cleanly sliced image containing exactly 5 rows of Pokémon from the Pokémon Go inventory grid (15 Pokémon total).
        Extract every visible Pokémon card in grid reading order (top-left to bottom-right).
        There are NO partial Pokémon cut off at the top or bottom of this image. It contains exactly 5 full rows.
        
        For each visible Pokémon card:
        - cp: integer value of CP (e.g., extract 1500 from 'CP 1500').
        - species: English species name.
        - is_shiny: boolean (true if shiny sparkle icon ✨ is on the card background).
        - shadow_purified_state: 'shadow' if purple shadow aura/icon is visible, 'purified' if blue purified aura/icon is visible, else 'none'.
        - is_favorite: boolean (true if yellow favorite star icon ★ is on the card).
        - has_tag: boolean (true if a grey tag icon is present next to the species name).
        - is_weather_boosted: boolean (true if a weather boost icon is present near the CP).
        - gender: 'male', 'female', 'genderless', or 'unknown'.
        - form_or_costume: string if a costume/form is visible (e.g., Alolan, Galarian, Party Hat), else null.
        - row_index: 1-indexed row position in the visible grid.
        - col_index: 1-indexed col position in the visible grid.
        """

        image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=FrameAnalysisResult,
            temperature=0.1,
        )

        for attempt in range(1, max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=[prompt, image_part],
                    config=config
                )
                result: FrameAnalysisResult = response.parsed
                result.frame_file = path.name
                return result
            except Exception as e:
                err_str = str(e)
                if any(code in err_str for code in ["RESOURCE_EXHAUSTED", "429", "UNAVAILABLE", "503", "504", "502", "500", "DEADLINE_EXCEEDED", "INTERNAL_ERROR"]):
                    wait_time = attempt * 8
                    print(f"\n[VisionParser] ⚠️ Transient error ({err_str[:150]}). Waiting {wait_time}s before retry (Attempt {attempt}/{max_retries})...")
                    time.sleep(wait_time)
                else:
                    print(f"\n[VisionParser] Error on attempt {attempt}: {err_str[:200]}")
                    if attempt == max_retries:
                        raise e
                    time.sleep(3)

        # Raise error if all retries exhausted to avoid silent empty results
        raise RuntimeError(f"Failed to parse frame {path.name} after {max_retries} attempts due to API limits or errors.")

    def generate_batch_request(self, frame_path: str) -> dict:
        """
        Generates a dictionary for the `inline_requests` list used by the Gemini Batch API.
        Does not perform synchronous API calls.
        """
        path = Path(frame_path)
        if not path.exists():
            raise FileNotFoundError(f"Frame image not found: {path}")

        from PIL import Image
        import io

        try:
            with Image.open(path) as img:
                if img.width > 600:
                    w_percent = (600 / float(img.width))
                    h_size = int((float(img.height) * float(w_percent)))
                    img = img.resize((600, h_size), Image.Resampling.LANCZOS)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=80)
                image_bytes = buf.getvalue()
                mime_type = "image/jpeg"
        except Exception as e:
            print(f"\n[VisionParser] Warning: PIL compression failed, falling back to raw upload: {e}")
            with open(path, "rb") as f:
                image_bytes = f.read()
            mime_type = "image/png"

        prompt = """
        Examine this cleanly sliced image containing exactly 5 rows of Pokémon from the Pokémon Go inventory grid (15 Pokémon total).
        Extract every visible Pokémon card in grid reading order (top-left to bottom-right).
        There are NO partial Pokémon cut off at the top or bottom of this image. It contains exactly 5 full rows.
        
        For each visible Pokémon card:
        - cp: integer value of CP (e.g., extract 1500 from 'CP 1500').
        - species: English species name.
        - is_shiny: boolean (true if shiny sparkle icon ✨ is on the card background).
        - shadow_purified_state: 'shadow' if purple shadow aura/icon is visible, 'purified' if blue purified aura/icon is visible, else 'none'.
        - is_favorite: boolean (true if yellow favorite star icon ★ is on the card).
        - has_tag: boolean (true if a grey tag icon is present next to the species name).
        - is_weather_boosted: boolean (true if a weather boost icon is present near the CP).
        - gender: 'male', 'female', 'genderless', or 'unknown'.
        - form_or_costume: string if a costume/form is visible (e.g., Alolan, Galarian, Party Hat), else null.
        - row_index: 1-indexed row position in the visible grid.
        - col_index: 1-indexed col position in the visible grid.
        """

        return {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        types.Part.from_text(text=prompt),
                        types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
                    ]
                }
            ],
            "config": {
                "temperature": 0.1,
                "response_mime_type": "application/json",
                "response_schema": FrameAnalysisResult
            }
        }


if __name__ == "__main__":
    import sys
    test_frame = sys.argv[1] if len(sys.argv) > 1 else "./extracted_frames/pogo_calib/frame_0002.png"
    parser = VisionParser()
    res = parser.parse_frame(test_frame)
    print(f"Parsed {len(res.items)} items from {res.frame_file}:")
    for item in res.items:
        print(f"  CP {item.cp} {item.species} (Shiny: {item.is_shiny}, Shadow/Purified: {item.shadow_purified_state}, Fav: {item.is_favorite})")
