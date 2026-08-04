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

    # ROI for the left-half of the bottom box (Appraisal Badge and IV Bars)
    roi_y1, roi_y2 = int(prev_frame.shape[0] * 0.60), int(prev_frame.shape[0] * 0.85)
    roi_x1, roi_x2 = 0, int(prev_frame.shape[1] * 0.50)
    
    def get_roi_gray(frame):
        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
        down_width = 320
        down_height = int(roi.shape[0] * (down_width / roi.shape[1]))
        return cv2.cvtColor(cv2.resize(roi, (down_width, down_height)), cv2.COLOR_BGR2GRAY).astype("float")

    prev_gray = get_roi_gray(prev_frame)
    
    frame_idx = 0
    in_swipe = False
    settle_frames = 0
    required_settle_frames = 5
    
    mse_threshold = 30.0 
    
    print(f"Testing Bottom-Left ROI Y:{roi_y1}-{roi_y2}, X:{roi_x1}-{roi_x2}")
    
    frame_count = 1 # We always extract the first frame immediately
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame_idx += 1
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
    test_swipe_detection(sys.argv[1] if len(sys.argv) > 1 else "captures_appraisal/appr_06.mp4")
