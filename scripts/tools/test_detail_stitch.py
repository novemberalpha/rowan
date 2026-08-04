import cv2
import numpy as np
import sys
from pathlib import Path

def get_y_offset(img1, img2):
    h, w = img1.shape[:2]
    slice_h = int(h * 0.2)
    slice_w = int(w * 0.6)
    x1 = int(w * 0.2)
    
    y1_slice = int(h * 0.7)
    template = img1[y1_slice:y1_slice+slice_h, x1:x1+slice_w]
    search_area = img2[0:int(h*0.5), x1:x1+slice_w]
    
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    search_gray = cv2.cvtColor(search_area, cv2.COLOR_BGR2GRAY)
    
    res = cv2.matchTemplate(search_gray, template_gray, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    
    if max_val < 0.6:
        return None
        
    offset_y = y1_slice - max_loc[1]
    return offset_y

def stitch_images(top_img, mid_img, bottom_img):
    offset_mid = get_y_offset(top_img, mid_img)
    if offset_mid is None:
        print("[Stitcher] Failed to align Mid to Top!")
        return None
        
    offset_bot = get_y_offset(mid_img, bottom_img)
    if offset_bot is None:
        print("[Stitcher] Failed to align Bottom to Mid!")
        return None
        
    h, w = top_img.shape[:2]
    total_h = offset_mid + offset_bot + h
    
    canvas = np.zeros((total_h, w, 3), dtype=np.uint8)
    canvas[0:h, 0:w] = top_img
    canvas[offset_mid:offset_mid+h, 0:w] = mid_img
    canvas[offset_mid+offset_bot:offset_mid+offset_bot+h, 0:w] = bottom_img
    return canvas

def test_detail_extraction(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): return
    fps = cap.get(cv2.CAP_PROP_FPS)
    ret, prev_frame = cap.read()
    if not ret: return

    # ROI for detecting motion (center of screen)
    y1, y2 = int(prev_frame.shape[0] * 0.20), int(prev_frame.shape[0] * 0.80)
    x1, x2 = int(prev_frame.shape[1] * 0.10), int(prev_frame.shape[1] * 0.90)
    
    def get_roi_gray(frame):
        roi = frame[y1:y2, x1:x2]
        down_width = 320
        down_height = int(roi.shape[0] * (down_width / roi.shape[1]))
        return cv2.cvtColor(cv2.resize(roi, (down_width, down_height)), cv2.COLOR_BGR2GRAY).astype("float")

    prev_gray = get_roi_gray(prev_frame)
    
    # States: IDLE (Top frame), SCROLLING, IDLE (Bottom frame), SWIPING
    # The bash sequence: Sleep(Top) -> Scroll Up -> Sleep(Bottom) -> Swipe Left -> Sleep(Top)
    
    state = "IDLE_TOP" 
    settle_frames = 0
    motion_frames = 0
    
    pokemon_idx = 1
    
    top_frame = prev_frame.copy()
    mid_frame = None
    bottom_frame = None
    
    mse_threshold = 40.0
    required_settle_frames = 20
    
    out_dir = Path("scratch/stitch_output")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Running 3-Phase Detail Extractor on {Path(video_path).name}...")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        gray = get_roi_gray(frame)
        err = np.sum((prev_gray - gray) ** 2) / float(prev_gray.shape[0] * prev_gray.shape[1])
        is_moving = err > mse_threshold
        
        if state == "IDLE_TOP":
            if is_moving:
                state = "SCROLLING_DOWN"
                motion_frames = 0
                
        elif state == "SCROLLING_DOWN":
            if is_moving:
                motion_frames += 1
                if motion_frames == 30: # Grab Mid frame halfway through the scroll
                    mid_frame = frame.copy()
            else:
                settle_frames += 1
                if settle_frames >= required_settle_frames:
                    # Bottom frame settled!
                    bottom_frame = frame.copy()
                    
                    # STITCH THEM!
                    if mid_frame is not None and bottom_frame is not None:
                        stitched = stitch_images(top_frame, mid_frame, bottom_frame)
                        if stitched is not None:
                            cv2.imwrite(str(out_dir / f"pokemon_{pokemon_idx:04d}_stitched.png"), stitched)
                        else:
                            print(f"Stitch failed for pokemon {pokemon_idx}")
                    else:
                        print(f"Missing mid/bottom frame for pokemon {pokemon_idx}")
                        
                    pokemon_idx += 1
                    state = "IDLE_BOTTOM"
                    settle_frames = 0
                    
        elif state == "IDLE_BOTTOM":
            if is_moving:
                state = "SWIPING_NEXT"
                settle_frames = 0
                
        elif state == "SWIPING_NEXT":
            if not is_moving:
                settle_frames += 1
                if settle_frames >= required_settle_frames:
                    # Next pokemon's Top frame settled!
                    top_frame = frame.copy()
                    mid_frame = None
                    bottom_frame = None
                    state = "IDLE_TOP"
                    settle_frames = 0
            else:
                settle_frames = 0
                
        prev_gray = gray

    cap.release()
    print(f"Processed {pokemon_idx - 1} Pokemon.")

if __name__ == "__main__":
    test_detail_extraction(sys.argv[1] if len(sys.argv) > 1 else "captures_detail/detail_01.mp4")
