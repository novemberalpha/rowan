import cv2
import numpy as np
import sys

def test_swipe_detection(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    ret, prev_frame = cap.read()
    if not ret: return

    # ROI for the top header (CP and Name)
    roi_y1, roi_y2 = int(prev_frame.shape[0] * 0.05), int(prev_frame.shape[0] * 0.45)
    roi_x1, roi_x2 = 0, prev_frame.shape[1]
    
    def get_roi_gray(frame):
        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
        down_width = 320
        down_height = int(roi.shape[0] * (down_width / roi.shape[1]))
        return cv2.cvtColor(cv2.resize(roi, (down_width, down_height)), cv2.COLOR_BGR2GRAY).astype("float")

    prev_gray = get_roi_gray(prev_frame)
    
    frame_idx = 0
    in_swipe = False
    swipe_count = 0
    
    mse_threshold = 100.0 
    
    # Cooldown variables
    cooldown_frames = int(fps * 0.6) # 600ms cooldown
    frames_since_swipe = 0
    
    print(f"Testing ROI with COOLDOWN ({cooldown_frames} frames)...")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame_idx += 1
        gray = get_roi_gray(frame)
        
        err = np.sum((prev_gray - gray) ** 2)
        err /= float(prev_gray.shape[0] * prev_gray.shape[1])
        
        is_moving = err > mse_threshold
        
        if in_swipe:
            frames_since_swipe += 1
            if frames_since_swipe >= cooldown_frames:
                if not is_moving:
                    in_swipe = False # Swipe fully finished and settled
        else:
            if is_moving:
                in_swipe = True
                swipe_count += 1
                frames_since_swipe = 0
            
        prev_gray = gray

    cap.release()
    print(f"Total Swipes Detected: {swipe_count}")
    print(f"Total Frames that would be extracted: {swipe_count + 1}")

if __name__ == "__main__":
    test_swipe_detection(sys.argv[1] if len(sys.argv) > 1 else "captures_appraisal/appr_06.mp4")
