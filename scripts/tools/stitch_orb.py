import cv2
import numpy as np
import sys
from pathlib import Path

def get_y_offset_orb(img1, img2):
    h, w = img1.shape[:2]
    slice_w = int(w * 0.5)
    x1 = int(w * 0.25)
    
    # We only look at the middle 50% width to avoid backgrounds
    # We also ignore the top 30% of img1 (3D model) and the bottom 15% of img2 (nav buttons)
    img1_crop = img1[int(h*0.3):h, x1:x1+slice_w]
    img2_crop = img2[0:int(h*0.85), x1:x1+slice_w]
    
    orb = cv2.ORB_create(500)
    kp1, des1 = orb.detectAndCompute(img1_crop, None)
    kp2, des2 = orb.detectAndCompute(img2_crop, None)
    
    if des1 is None or des2 is None or len(des1) < 10 or len(des2) < 10:
        return None
        
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    
    y_diffs = []
    for m in matches[:20]: # Top 20 matches
        y1 = kp1[m.queryIdx].pt[1] + int(h*0.3) # Adjust for img1 crop offset
        y2 = kp2[m.trainIdx].pt[1]              # img2 crop starts at 0
        y_diffs.append(y1 - y2)
        
    if not y_diffs: return None
    
    # Find the most common Y difference (median) to eliminate outlier mismatches
    median_offset = np.median(y_diffs)
    
    if median_offset < -10:
        return None
        
    return int(max(0, median_offset))

def stitch_pokemon(top_path, mid_path, bot_path, out_path):
    img_top = cv2.imread(str(top_path))
    img_mid = cv2.imread(str(mid_path))
    img_bot = cv2.imread(str(bot_path))
    
    if img_top is None or img_mid is None or img_bot is None:
        return False
        
    offset_mid = get_y_offset_orb(img_top, img_mid)
    if offset_mid is None:
        print(f"Top->Mid failed for {top_path.name}")
        return False
        
    offset_bot = get_y_offset_orb(img_mid, img_bot)
    if offset_bot is None:
        print(f"Mid->Bot failed for {mid_path.name}")
        return False
        
    h, w = img_top.shape[:2]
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
        
        # If the previous template matcher failed, out_file won't exist!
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
