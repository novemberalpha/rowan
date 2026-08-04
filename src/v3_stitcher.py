import cv2
import numpy as np
from pathlib import Path
from typing import Optional

class DetailStitcher:
    def __init__(self, output_dir: str = "./extracted_frames/detail_stitched"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.orb = cv2.ORB_create(500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def get_y_offset(self, img_top: np.ndarray, img_bot: np.ndarray) -> int:
        h, w = img_top.shape[:2]
        
        # Take a massive, full-width slice from the lower-middle of the top image
        # This slice is ~600 pixels tall and contains a unique combination of stats, 
        # dust, and buttons, making it impossible to falsely match.
        # We start at 60% to avoid the 3D sky, and end at 85% to avoid floating buttons.
        slice_y1 = int(h * 0.60)
        slice_y2 = int(h * 0.85)
        template = img_top[slice_y1:slice_y2, :]
        
        # Search area: use the entire bottom image (except the floating buttons at the very bottom).
        # We must extend it to 95% so that if the offset is 0 (short Pokemon), 
        # the template (which goes down to 85%) fits inside the search area!
        search_area = img_bot[0:int(h * 0.95), :]
        
        res = cv2.matchTemplate(cv2.cvtColor(search_area, cv2.COLOR_BGR2GRAY), 
                                cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), 
                                cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        
        if max_val > 0.5:
            # max_loc[1] is the y-coordinate where the template was found in the search area
            # Scroll distance is how much the template shifted UP
            scroll_dist = slice_y1 - max_loc[1]
            return max(0, scroll_dist)
            
        return 0

    def stitch_pokemon(self, top_path: Path, bot_path: Path) -> bool:
        if not (top_path.exists() and bot_path.exists()):
            return False

        out_name = top_path.name.replace("_top", "_stitched")
        out_path = self.output_dir / out_name
        
        if out_path.exists():
            return True # Already stitched

        img_top = cv2.imread(str(top_path))
        img_bot = cv2.imread(str(bot_path))
        
        if img_top is None or img_bot is None:
            return False
            
        offset_bot = self.get_y_offset(img_top, img_bot)
        if offset_bot is None:
            return False
            
        h, w = img_top.shape[:2]
        total_h = offset_bot + h
        
        canvas = np.zeros((total_h, w, 3), dtype=np.uint8)
        
        # 1. Draw the Bottom image first. It becomes the base layer.
        canvas[offset_bot:offset_bot+h, 0:w] = img_bot
        
        # 2. Draw the Top image on top.
        # The Top image has floating buttons ("X", "Swap Buddies") at the bottom 15%.
        # If we draw the full Top image, these buttons will overwrite the Caught Location 
        # data in the middle of the Stitched image. So we crop out the bottom 15% of the 
        # Top image before drawing it. The Bottom image perfectly contains the identical 
        # scroll content for this area anyway.
        crop_h = int(h * 0.85)
        
        # To prevent any black gaps if offset_bot is somehow massive (e.g. > 85%),
        # ensure crop_h is at least offset_bot so the images always touch/overlap.
        crop_h = max(crop_h, offset_bot)
        
        canvas[0:crop_h, 0:w] = img_top[0:crop_h, 0:w]
        
        # Crop the top 5% to completely remove the Android phone's clock, network, and battery icons
        status_bar_h = int(h * 0.05)
        final_canvas = canvas[status_bar_h:, 0:w]
        
        cv2.imwrite(str(out_path), final_canvas)
        return True

    def process_directory(self, detail_dir: str = "./extracted_frames/detail"):
        p = Path(detail_dir)
        # Search across all segment subdirectories
        top_files = sorted(list(p.rglob("*_pokemon_*_top.png")))
        
        success = 0
        fail = 0
        
        print(f"[DetailStitcher] Found {len(top_files)} top frames to stitch...")
        
        for top_file in top_files:
            bot_file = top_file.with_name(top_file.name.replace("_top", "_bottom"))
            
            if self.stitch_pokemon(top_file, bot_file):
                success += 1
            else:
                fail += 1
                
        print(f"[DetailStitcher] Finished. Stitched: {success}, Failed: {fail}")
        return success, fail
