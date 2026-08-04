import cv2
import numpy as np
import sys
from pathlib import Path

def get_y_offset(img1, img2):
    """
    Finds the vertical offset to align img2 below img1.
    Uses Template Matching on the central UI area to ignore stationary backgrounds (like the sky).
    """
    # We only care about the center width (to avoid edge UI) and the bottom/top halves
    h, w = img1.shape[:2]
    
    # We take a slice from the BOTTOM of img1 (where the white UI box is)
    # and look for it in the TOP of img2.
    slice_h = int(h * 0.2)
    slice_w = int(w * 0.6)
    x1 = int(w * 0.2)
    
    # Bottom slice of img1
    y1_slice = int(h * 0.7)
    template = img1[y1_slice:y1_slice+slice_h, x1:x1+slice_w]
    
    # Search area in img2 (top 50%)
    search_area = img2[0:int(h*0.5), x1:x1+slice_w]
    
    # Convert to grayscale for matching
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    search_gray = cv2.cvtColor(search_area, cv2.COLOR_BGR2GRAY)
    
    res = cv2.matchTemplate(search_gray, template_gray, cv2.TM_CCOEFF_NORMED)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
    
    if max_val < 0.6:
        # Failed to find a strong match
        return None
        
    # The template (from y1_slice in img1) was found at max_loc[1] in img2.
    # Therefore, the top of img2 corresponds to y1_slice - max_loc[1] in img1.
    offset_y = y1_slice - max_loc[1]
    return offset_y

def stitch_images(top_path, mid_path, bottom_path, out_path):
    img_top = cv2.imread(top_path)
    img_mid = cv2.imread(mid_path)
    img_bot = cv2.imread(bottom_path)
    
    if img_top is None or img_mid is None or img_bot is None:
        print("Missing images!")
        return False
        
    # Find offsets
    offset_mid = get_y_offset(img_top, img_mid)
    if offset_mid is None:
        print("Failed to align Mid to Top!")
        return False
        
    offset_bot = get_y_offset(img_mid, img_bot)
    if offset_bot is None:
        print("Failed to align Bottom to Mid!")
        return False
        
    print(f"Offsets: Mid={offset_mid}, Bot={offset_bot}")
    
    # Calculate total canvas height
    h, w = img_top.shape[:2]
    total_h = offset_mid + offset_bot + h
    
    # Create blank canvas
    canvas = np.zeros((total_h, w, 3), dtype=np.uint8)
    
    # Paste images
    canvas[0:h, 0:w] = img_top
    
    # Paste Mid (overwriting the overlap)
    canvas[offset_mid:offset_mid+h, 0:w] = img_mid
    
    # Paste Bot
    canvas[offset_mid+offset_bot:offset_mid+offset_bot+h, 0:w] = img_bot
    
    cv2.imwrite(out_path, canvas)
    print(f"Stitched successfully: {out_path}")
    return True

if __name__ == "__main__":
    # We extracted frames 50-90. Let's pick 3 frames that simulate Top, Mid, Bottom
    stitch_images(
        "scratch/stitch_test/frame_001.png", 
        "scratch/stitch_test/frame_020.png", 
        "scratch/stitch_test/frame_040.png",
        "scratch/stitch_test/stitched.png"
    )
