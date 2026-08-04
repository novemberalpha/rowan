import cv2
import numpy as np
import sys
from pathlib import Path

def test_detail_swipe_detection(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    ret, prev_frame = cap.read()
    if not ret: return

    # ROI: Center of the screen (Y: 20% to 80%, X: 10% to 90%)
    # This guarantees massive pixel changes during BOTH vertical and horizontal swipes
    y1, y2 = int(prev_frame.shape[0] * 0.20), int(prev_frame.shape[0] * 0.80)
    x1, x2 = int(prev_frame.shape[1] * 0.10), int(prev_frame.shape[1] * 0.90)
    
    def get_roi_gray(frame):
        roi = frame[y1:y2, x1:x2]
        down_width = 320
        down_height = int(roi.shape[0] * (down_width / roi.shape[1]))
        return cv2.cvtColor(cv2.resize(roi, (down_width, down_height)), cv2.COLOR_BGR2GRAY).astype("float")

    prev_gray = get_roi_gray(prev_frame)
    
    in_swipe = False
    settle_frames = 0
    frame_count = 1 
    
    # We can use a high threshold because entire-screen swipes generate enormous MSE
    mse_threshold = 40.0
    
    # REQUIRE 20 frames (~333ms) of absolute stillness to bypass any mid-scroll lag spikes.
    # The bash script sleeps for 1.0s (60 frames) after both vertical AND horizontal swipes.
    required_settle_frames = 20 
    
    print(f"Testing Detail View ROI with 20-frame Settle on {Path(video_path).name}...")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        gray = get_roi_gray(frame)
        
        err = np.sum((prev_gray - gray) ** 2)
        err /= float(prev_gray.shape[0] * prev_gray.shape[1])
        
        is_moving = err > mse_threshold
        
        if is_moving:
            if not in_swipe:
                in_swipe = True
            settle_frames = 0
        else:
            if in_swipe:
                settle_frames += 1
                if settle_frames >= required_settle_frames:
                    in_swipe = False
                    frame_count += 1
                    
        prev_gray = gray

    cap.release()
    print(f"Total Frames extracted: {frame_count}")

if __name__ == "__main__":
    test_detail_swipe_detection(sys.argv[1] if len(sys.argv) > 1 else "captures_detail/detail_01.mp4")
