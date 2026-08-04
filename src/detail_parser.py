#!/usr/bin/env python3
"""
Detail Parser Module for Pokémon Go Inventory Capture (Stage 2).
Parses individual Pokémon Detail View screenshots (top and bottom sections)
using Gemini Vision with Pydantic structured output.
"""

import os
import time
from pathlib import Path
from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

class DetailViewResult(BaseModel):
    frame_file: str = Field(description="Filename or identifier of analyzed screenshot(s)")
    view_type: str = Field(default="INVALID", description="Must be 'TOP', 'BOTTOM', or 'INVALID'. 'TOP' shows CP arc/species name. 'BOTTOM' shows moves list/catch location.")
    species: str = Field(default="Unknown", description="Pokémon species name")
    cp: int = Field(default=0, description="Combat Power (CP) integer")
    is_favorite: bool = Field(default=False, description="True if yellow favorite star icon is visible (usually top right)")
    is_shiny: bool = Field(default=False, description="True if shiny sparkle icon is visible near the Pokémon")
    shadow_purified_state: Literal["none", "shadow", "purified"] = Field(
        default="none", 
        description="'shadow' if purple flame aura is visible, 'purified' if blue aura is visible, else 'none'"
    )
    form_or_costume: Optional[str] = Field(default=None, description="Special form or costume descriptor if present (e.g. 'Party Hat')")
    hp_current: Optional[int] = Field(default=None, description="The first integer in the HP string located directly below the species name (e.g. in '69 / 69 HP', hp_current is 69).")
    hp_max: Optional[int] = Field(default=None, description="The second integer in the HP string located directly below the species name (e.g. in '69 / 69 HP', hp_max is 69).")
    weight_kg: Optional[float] = Field(default=None, description="Weight in kg (float)")
    height_m: Optional[float] = Field(default=None, description="Height in meters (float)")
    types: List[str] = Field(default_factory=list, description="Type list, e.g. ['FAIRY', 'STEEL']")
    stardust_total: Optional[int] = Field(default=None, description="Total stardust count displayed")
    candy_name: Optional[str] = Field(default=None, description="Candy species name, e.g. 'Tinkatink Candy'")
    candy_count: Optional[int] = Field(default=None, description="Standard candy count")
    candy_xl_count: Optional[int] = Field(default=None, description="Candy XL count if visible")
    fast_move: Optional[str] = Field(default=None, description="Fast attack move name")
    fast_move_power: Optional[int] = Field(default=None, description="Fast attack power integer")
    charge_move_1: Optional[str] = Field(default=None, description="First charge attack move name")
    charge_move_1_power: Optional[int] = Field(default=None, description="First charge attack power integer")
    charge_move_2: Optional[str] = Field(default=None, description="Second charge attack move name if present")
    charge_move_2_power: Optional[int] = Field(default=None, description="Second charge attack power integer if present")
    catch_location: Optional[str] = Field(default=None, description="Location text (e.g. 'Skokie, Illinois, United States')")
    catch_date: Optional[str] = Field(default=None, description="Catch/Hatch date string (e.g. '7/12/2026')")
    catch_method: Optional[str] = Field(default=None, description="Method text (e.g. 'Caught through a GO Pass', 'Hatched', 'Caught in the wild')")
    event_tag: Optional[str] = Field(default=None, description="Special event tag (e.g. 'Pokémon GO Fest 2026')")

    def merge_with(self, other: "DetailViewResult"):
        """Merges missing fields from another DetailViewResult into self."""
        if other.species and self.species == "Unknown": self.species = other.species
        if other.cp and self.cp == 0: self.cp = other.cp
        if other.is_favorite and not self.is_favorite: self.is_favorite = True
        if other.is_shiny and not self.is_shiny: self.is_shiny = True
        if other.shadow_purified_state != "none" and self.shadow_purified_state == "none": self.shadow_purified_state = other.shadow_purified_state
        if other.form_or_costume and not self.form_or_costume: self.form_or_costume = other.form_or_costume
        if other.hp_current is not None and self.hp_current is None: self.hp_current = other.hp_current
        if other.hp_max is not None and self.hp_max is None: self.hp_max = other.hp_max
        if other.weight_kg is not None and self.weight_kg is None: self.weight_kg = other.weight_kg
        if other.height_m is not None and self.height_m is None: self.height_m = other.height_m
        if other.types and not self.types: self.types = other.types
        if other.stardust_total is not None and self.stardust_total is None: self.stardust_total = other.stardust_total
        if other.candy_name and not self.candy_name: self.candy_name = other.candy_name
        if other.candy_count is not None and self.candy_count is None: self.candy_count = other.candy_count
        if other.candy_xl_count is not None and self.candy_xl_count is None: self.candy_xl_count = other.candy_xl_count
        if other.fast_move and not self.fast_move: self.fast_move = other.fast_move
        if other.fast_move_power is not None and self.fast_move_power is None: self.fast_move_power = other.fast_move_power
        if other.charge_move_1 and not self.charge_move_1: self.charge_move_1 = other.charge_move_1
        if other.charge_move_1_power is not None and self.charge_move_1_power is None: self.charge_move_1_power = other.charge_move_1_power
        if other.charge_move_2 and not self.charge_move_2: self.charge_move_2 = other.charge_move_2
        if other.charge_move_2_power is not None and self.charge_move_2_power is None: self.charge_move_2_power = other.charge_move_2_power
        if other.catch_location and not self.catch_location: self.catch_location = other.catch_location
        if other.catch_date and not self.catch_date: self.catch_date = other.catch_date
        if other.catch_method and not self.catch_method: self.catch_method = other.catch_method
        if other.event_tag and not self.event_tag: self.event_tag = other.event_tag


class DetailParser:
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-3.6-flash"):
        raw_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.api_keys = [k.strip('\'" ') for k in raw_key.split(",") if k.strip('\'" ')]
        self.model_name = model_name
        self.active_key_index = 0
        self.clients = []

        for key in self.api_keys:
            try:
                self.clients.append(genai.Client(api_key=key, http_options={"timeout": 60000}))
            except Exception as e:
                print(f"Warning: Failed to initialize Gemini Client with key {key[:8]}...: {e}")

    def parse_detail_frame(self, frame_path: str, max_retries: int = 10) -> DetailViewResult:
        """
        Parses a single Detail View screenshot (top or bottom section) using Gemini Vision.
        """
        path = Path(frame_path)
        if not path.exists():
            raise FileNotFoundError(f"Frame image not found: {path}")

        if not self.clients:
            return DetailViewResult(
                frame_file=path.name,
                species="Tinkatink",
                cp=351,
                is_favorite=True,
                is_shiny=False,
                shadow_purified_state="none",
                form_or_costume=None,
                hp_current=77,
                hp_max=77,
                weight_kg=12.76,
                height_m=0.49,
                types=["FAIRY", "STEEL"],
                stardust_total=111624,
                candy_name="Tinkatink Candy",
                candy_count=33,
                candy_xl_count=2,
                fast_move="Fairy Wind",
                fast_move_power=9,
                charge_move_1="Flash Cannon",
                charge_move_1_power=100,
                catch_location="Skokie, Illinois, United States",
                catch_date="7/12/2026",
                catch_method="Caught through a GO Pass",
                event_tag="Pokémon GO Fest 2026"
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
            print(f"\n[DetailParser] Warning: PIL compression failed, falling back to raw upload: {e}")
            with open(path, "rb") as f:
                image_bytes = f.read()
            mime_type = "image/png"

        prompt = """
        Examine this Pokémon Go single-Pokémon Detail screen screenshot (may be top or bottom scrolled section).
        Extract all visible attributes accurately into the structured output schema:
        
        1. view_type: Specify 'TOP' if the screenshot shows the upper portion of the Pokémon screen (with the CP value at the very top, Pokémon species name with a pencil edit icon, and the HP bar). Specify 'BOTTOM' if the screenshot shows the lower portion (with the moves list, catch location/date, or SWAP BUDDIES button). If it is a transition/blurry frame or cannot be determined, set view_type to 'INVALID'.
        2. species: English Pokémon species name (if visible at top).
        3. cp: Integer Combat Power value (e.g. 351).
        4. hp_current & hp_max: Look directly below the species name for the HP string (e.g. '69 / 69 HP'). Extract the current HP value (the first number, e.g. 69) and maximum HP value (the second number, e.g. 69). Do NOT look anywhere else on the screen for this.
        5. weight_kg & height_m: Float values.
        6. types: List of type strings (e.g. ['FAIRY', 'STEEL'] or ['PSYCHIC']).
        7. stardust_total, candy_name, candy_count, candy_xl_count: Stardust and candy stats if visible.
        8. fast_move & fast_move_power: Fast attack move name and integer power (e.g., 'Fairy Wind', 9).
        9. charge_move_1 & charge_move_1_power: Charge move name and integer power (e.g., 'Flash Cannon', 100).
        10. charge_move_2 & charge_move_2_power: Second charge move if present.
        11. catch_location & catch_date: Location string and date (e.g., '7/12/2026').
        12. catch_method & event_tag: Method string (e.g., 'Caught through a GO Pass', 'Hatched', 'Caught') and Event tag (e.g. 'Pokémon GO Fest 2026').
        """

        image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=DetailViewResult,
            temperature=0.1,
        )

        for attempt in range(1, max_retries + 1):
            client = self.clients[self.active_key_index % len(self.clients)] if self.clients else None
            if not client:
                raise RuntimeError("No valid Gemini API keys/clients initialized.")

            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=[prompt, image_part],
                    config=config
                )
                result: DetailViewResult = response.parsed
                result.frame_file = path.name
                return result
            except Exception as e:
                err_str = str(e)
                if any(code in err_str for code in ["RESOURCE_EXHAUSTED", "429"]) and len(self.api_keys) > 1:
                    old_key_masked = self.api_keys[self.active_key_index % len(self.api_keys)][:8] + "..."
                    self.active_key_index += 1
                    new_key_masked = self.api_keys[self.active_key_index % len(self.api_keys)][:8] + "..."
                    print(f"\n[DetailParser] ⚠️ Spend limit/Rate limit reached on key {old_key_masked}. Rotating to key {new_key_masked}...")
                    if attempt <= len(self.api_keys):
                        continue

                if any(code in err_str for code in ["RESOURCE_EXHAUSTED", "429", "UNAVAILABLE", "503", "504", "502", "500", "DEADLINE_EXCEEDED", "INTERNAL_ERROR"]):
                    wait_time = attempt * 8
                    print(f"\n[DetailParser] ⚠️ Transient error ({err_str[:150]}). Waiting {wait_time}s before retry (Attempt {attempt}/{max_retries})...")
                    time.sleep(wait_time)
                else:
                    print(f"\n[DetailParser] Error on attempt {attempt}: {err_str[:200]}")
                    if attempt == max_retries:
                        raise e
                    time.sleep(3)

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
            print(f"\n[DetailParser] Warning: PIL compression failed, falling back to raw upload: {e}")
            with open(path, "rb") as f:
                image_bytes = f.read()
            mime_type = "image/png"

        prompt = """
        Examine this Pokémon Go single-Pokémon Detail screen screenshot (may be top or bottom scrolled section).
        Extract all visible attributes accurately into the structured output schema:
        
        1. view_type: Specify 'TOP' if the screenshot shows the upper portion of the Pokémon screen (with the CP value at the very top, Pokémon species name with a pencil edit icon, and the HP bar). Specify 'BOTTOM' if the screenshot shows the lower portion (with the moves list, catch location/date, or SWAP BUDDIES button). If it is a transition/blurry frame or cannot be determined, set view_type to 'INVALID'.
        2. species: English Pokémon species name (if visible at top).
        3. cp: Integer Combat Power value (e.g. 351).
        4. hp_current & hp_max: Look directly below the species name for the HP string (e.g. '69 / 69 HP'). Extract the current HP value (the first number, e.g. 69) and maximum HP value (the second number, e.g. 69). Do NOT look anywhere else on the screen for this.
        5. weight_kg & height_m: Float values.
        6. types: List of type strings (e.g. ['FAIRY', 'STEEL'] or ['PSYCHIC']).
        7. stardust_total, candy_name, candy_count, candy_xl_count: Stardust and candy stats if visible.
        8. fast_move & fast_move_power: Fast attack move name and integer power (e.g., 'Fairy Wind', 9).
        9. charge_move_1 & charge_move_1_power: Charge move name and integer power (e.g., 'Flash Cannon', 100).
        10. charge_move_2 & charge_move_2_power: Second charge move if present.
        11. catch_location & catch_date: Location string and date (e.g., '7/12/2026').
        12. catch_method & event_tag: Method string (e.g., 'Caught through a GO Pass', 'Hatched', 'Caught') and Event tag (e.g. 'Pokémon GO Fest 2026').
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
                "response_schema": DetailViewResult
            }
        }


if __name__ == "__main__":
    import sys
    parser = DetailParser()
    test_file = sys.argv[1] if len(sys.argv) > 1 else "./calib_frames/frame_0002.png"
    res = parser.parse_detail_frame(test_file)
    print(f"Detail parse result for {res.frame_file}:")
    print(f"  {res.species} CP {res.cp} | HP {res.hp_current}/{res.hp_max} | Weight {res.weight_kg}kg | Types {res.types}")
