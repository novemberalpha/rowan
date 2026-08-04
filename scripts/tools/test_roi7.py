import cv2
import numpy as np
import sys
from pathlib import Path

def test_dual_zone_swipe_detection(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    ret, prev_frame = cap.read()
    if not ret: return

    # Zone 1: Top Box (Name)
    z1_y1, z1_y2 = int(prev_frame.shape[0] * 0.05), int(prev_frame.shape[0] * 0.45)
    z1_x1, z1_x2 = 0, prev_frame.shape[1]
    
    # Zone 2: Bottom Box (IV Bars, left half)
    z2_y1, z2_y2 = int(prev_frame.shape[0] * 0.60), int(prev_frame.shape[0] * 0.85)
    z2_x1, z2_x2 = 0, int(prev_frame.shape[1] * 0.50)
    
    def get_gray_roi(frame, y1, y2, x1, x2):
        roi = frame[y1:y2, x1:x2]
        down_width = 320
        down_height = int(roi.shape[0] * (down_width / roi.shape[1]))
        return cv2.cvtColor(cv2.resize(roi, (down_width, down_height)), cv2.COLOR_BGR2GRAY).astype("float")

    prev_z1 = get_gray_roi(prev_frame, z1_y1, z1_y2, z1_x1, z1_x2)
    prev_z2 = get_gray_roi(prev_frame, z2_y1, z2_y2, z2_x1, z2_x2)
    
    state = "IDLE"
    swiping_frames = 0
    settle_frames = 0
    frame_count = 1 
    
    # Cooldown prevents multiple triggers per Pokemon (e.g. from badge sparkles)
    cooldown_frames = int(fps * 0.8) # 800ms cooldown
    cooldown_counter = 0
    
    t1, t2 = 50.0, 30.0
    
    print(f"Testing Dual-Zone State Machine + Lag Filter on {Path(video_path).name}...")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        z1 = get_gray_roi(frame, z1_y1, z1_y2, z1_x1, z1_x2)
        z2 = get_gray_roi(frame, z2_y1, z2_y2, z2_x1, z2_x2)
        
        if cooldown_counter > 0:
            cooldown_counter -= 1
            prev_z1 = z1
            prev_z2 = z2
            continue
            
        err1 = np.sum((prev_z1 - z1) ** 2) / float(prev_z1.shape[0] * prev_z1.shape[1])
        err2 = np.sum((prev_z2 - z2) ** 2) / float(prev_z2.shape[0] * prev_z2.shape[1])
        
        z1_moving = err1 > t1
        z2_moving = err2 > t2
        
        if state == "IDLE":
            if z1_moving or z2_moving:
                state = "SWIPING"
                swiping_frames = 0
                
        elif state == "SWIPING":
            swiping_frames += 1
            if not z1_moving:
                # Top header is fully settled! But did it actually slide, or just lag freeze?
                # A full slide takes at least 10 frames (~160ms) to clear the top threshold.
                if swiping_frames >= 10:
                    state = "FILLING"
                    settle_frames = 0
                else:
                    # Lag freeze! Stay in SWIPING state until it unfreezes and moves again.
                    pass
                
        elif state == "FILLING":
            if z1_moving:
                # Name moved again? Next swipe started, or un-froze!
                state = "SWIPING"
                swiping_frames = 0
            elif not z2_moving:
                settle_frames += 1
                if settle_frames >= 5:
                    state = "IDLE"
                    frame_count += 1
                    cooldown_counter = cooldown_frames # Ignore sparkles
            else:
                settle_frames = 0
                
        prev_z1 = z1
        prev_z2 = z2

    cap.release()
    print(f"Total Frames extracted: {frame_count}")

if __name__ == "__main__":
    test_dual_zone_swipe_detection(sys.argv[1] if len(sys.argv) > 1 else "captures_appraisal/appr_06.mp4")
