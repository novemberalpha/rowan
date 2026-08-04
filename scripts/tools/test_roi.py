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

    # Define Region of Interest (ROI)
    # The image is 2424 x 1080.
    # We want to isolate a static text area that only moves during a swipe.
    # The Weight/Height and Stardust/Candy area is roughly Y=1400 to 1800, X=0 to 1080.
    # This avoids the Pokemon model animation (Y=600 to 1400) and the Appraisal UI (Y=1800+).
    roi_y1, roi_y2 = int(prev_frame.shape[0] * 0.55), int(prev_frame.shape[0] * 0.75)
    roi_x1, roi_x2 = 0, prev_frame.shape[1]
    
    def get_roi_gray(frame):
        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
        # Downscale for speed
        down_width = 320
        down_height = int(roi.shape[0] * (down_width / roi.shape[1]))
        return cv2.cvtColor(cv2.resize(roi, (down_width, down_height)), cv2.COLOR_BGR2GRAY).astype("float")

    prev_gray = get_roi_gray(prev_frame)
    
    frame_idx = 0
    in_swipe = False
    swipe_count = 0
    
    # Lower threshold because we are only looking at a small cropped region
    mse_threshold = 50.0 
    
    print(f"Testing ROI Y:{roi_y1}-{roi_y2}, X:{roi_x1}-{roi_x2}")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame_idx += 1
        
        # Check every frame instead of every 2nd frame!
        gray = get_roi_gray(frame)
        
        err = np.sum((prev_gray - gray) ** 2)
        err /= float(prev_gray.shape[0] * prev_gray.shape[1])
        
        is_moving = err > mse_threshold
        
        if is_moving and not in_swipe:
            in_swipe = True
            swipe_count += 1
            # print(f"Swipe {swipe_count} detected at {frame_idx/fps:.2f}s (MSE: {err:.1f})")
            
        elif not is_moving and in_swipe:
            in_swipe = False
            
        prev_gray = gray

    cap.release()
    print(f"Total Swipes Detected: {swipe_count}")
    # Plus the initial frame = swipe_count + 1 frames extracted
    print(f"Total Frames that would be extracted: {swipe_count + 1}")

if __name__ == "__main__":
    test_swipe_detection(sys.argv[1] if len(sys.argv) > 1 else "captures_appraisal/appr_06.mp4")
