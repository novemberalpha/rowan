import cv2
import numpy as np
import sys
import glob
from pathlib import Path

def get_y_offset(img1, img2):
    h, w = img1.shape[:2]
    
    slice_w = int(w * 0.5)
    x1 = int(w * 0.25)
    
    slice_h = int(h * 0.2)
    y1_slice = int(h * 0.6)
    
    template = img1[y1_slice:y1_slice+slice_h, x1:x1+slice_w]
    
    # Expand search area to FULL height of img2 so we can find identical matches!
    search_area = img2[0:h, x1:x1+slice_w]
    
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    search_gray = cv2.cvtColor(search_area, cv2.COLOR_BGR2GRAY)
    
    res = cv2.matchTemplate(search_gray, template_gray, cv2.TM_CCOEFF_NORMED)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
    
    if max_val < 0.6:
        # Try a different template slice! (e.g. higher up in img1)
        y1_slice_alt = int(h * 0.4)
        template_alt = img1[y1_slice_alt:y1_slice_alt+slice_h, x1:x1+slice_w]
        template_gray_alt = cv2.cvtColor(template_alt, cv2.COLOR_BGR2GRAY)
        res_alt = cv2.matchTemplate(search_gray, template_gray_alt, cv2.TM_CCOEFF_NORMED)
        _, max_val_alt, _, max_loc_alt = cv2.minMaxLoc(res_alt)
        
        if max_val_alt < 0.6:
            return None
        return y1_slice_alt - max_loc_alt[1]
        
    offset_y = y1_slice - max_loc[1]
    return offset_y

def stitch_pokemon(top_path, mid_path, bot_path, out_path):
    img_top = cv2.imread(str(top_path))
    img_mid = cv2.imread(str(mid_path))
    img_bot = cv2.imread(str(bot_path))
    
    if img_top is None or img_mid is None or img_bot is None:
        return False
        
    offset_mid = get_y_offset(img_top, img_mid)
    if offset_mid is None:
        return False
        
    offset_bot = get_y_offset(img_mid, img_bot)
    if offset_bot is None:
        return False
        
    h, w = img_top.shape[:2]
    
    # If images are identical, offset is 0!
    if offset_mid < 0 or offset_bot < 0:
        return False
        
    total_h = offset_mid + offset_bot + h
    
    canvas = np.zeros((total_h, w, 3), dtype=np.uint8)
    
    canvas[0:h, 0:w] = img_top
    canvas[offset_mid:offset_mid+h, 0:w] = img_mid
    canvas[offset_mid+offset_bot:offset_mid+offset_bot+h, 0:w] = img_bot
    
    cv2.imwrite(str(out_path), canvas)
    return True

def process_directory(detail_dir):
    p = Path(detail_dir)
    top_files = sorted(list(p.rglob("*_top.png")))
    
    success = 0
    fail = 0
    
    for top_file in top_files:
        mid_file = top_file.with_name(top_file.name.replace("_top", "_mid"))
        bot_file = top_file.with_name(top_file.name.replace("_top", "_bottom"))
        out_file = top_file.with_name(top_file.name.replace("_top", "_stitched"))
        
        # Skip if already stitched
        if out_file.exists():
            success += 1
            continue
            
        if not mid_file.exists() or not bot_file.exists():
            fail += 1
            continue
            
        if stitch_pokemon(top_file, mid_file, bot_file, out_file):
            success += 1
        else:
            fail += 1
            
    print(f"Stitched: {success}, Failed: {fail}")

if __name__ == "__main__":
    process_directory("extracted_frames/detail")
