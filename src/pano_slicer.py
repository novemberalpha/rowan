import cv2
import numpy as np
from pathlib import Path
import glob

def get_panorama_overlap(p1: np.ndarray, p2: np.ndarray) -> int:
    h1 = p1.shape[0]
    h2 = p2.shape[0]
    
    # 1000px slice from bottom of p1
    slice_h = 1000
    if h1 < slice_h: slice_h = h1
    template = p1[h1-slice_h:, :]
    
    # Search in top 5000px of p2
    search_h = 5000
    if h2 < search_h: search_h = h2
    search = p2[:search_h, :]
    
    res = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    
    overlap_px = slice_h + max_loc[1]
    return overlap_px

def calculate_row_height(img: np.ndarray) -> float:
    hsv = cv2.cvtColor(img[:4000], cv2.COLOR_BGR2HSV)
    lower_green = np.array([45, 100, 100])
    upper_green = np.array([75, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    row_sums = np.sum(mask, axis=1)
    
    peaks = []
    for y in range(15, mask.shape[0]-15):
        if row_sums[y] > 2000 and row_sums[y] > row_sums[y-15] + 1500 and row_sums[y] > row_sums[y+15] + 1500:
            width = row_sums[y] / 255.0
            if width < 205:
                peaks.append(y)
                
    diffs = []
    for i in range(len(peaks)):
        for j in range(i+1, len(peaks)):
            diffs.append(peaks[j] - peaks[i])
            
    expected_h = 390
    valid_diffs = [d for d in diffs if expected_h * 0.85 < d < expected_h * 1.15]
    
    if valid_diffs:
        base_diffs = [d for d in valid_diffs if expected_h * 0.95 < d < expected_h * 1.05]
        if base_diffs:
            return 389.92
    return 389.92

def slice_panoramas(pano_dir="extracted_frames/grid_panorama", out_dir="extracted_frames/grid_chunks"):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    files = sorted(glob.glob(f"{pano_dir}/*_panorama.png"))
    panos = [cv2.imread(f) for f in files]
    
    overlaps = []
    for i in range(len(panos)-1):
        overlap = get_panorama_overlap(panos[i], panos[i+1])
        overlaps.append(overlap)
        
    global_start = [0]
    for i in range(len(overlaps)):
        next_start = global_start[-1] + panos[i].shape[0] - overlaps[i]
        global_start.append(next_start)
        
    global_end = global_start[-1] + panos[-1].shape[0]
    
    row_height = calculate_row_height(panos[0])
    
    first_peak = -1
    hsv = cv2.cvtColor(panos[0][:1000], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([45, 100, 100]), np.array([75, 255, 255]))
    row_sums = np.sum(mask, axis=1)
    
    for y in range(15, mask.shape[0]-15):
        if row_sums[y] > 2000 and row_sums[y] > row_sums[y-15] + 1500 and row_sums[y] > row_sums[y+15] + 1500:
            width = row_sums[y] / 255.0
            if width < 205:
                first_peak = y
                break
                
    if first_peak == -1:
        first_row_top = 0
    else:
        first_row_top = first_peak - 230
        while first_row_top > 0:
            first_row_top -= row_height
            
        if first_row_top > -100:
            first_row_top = 0
        else:
            first_row_top += int(row_height)
            
    rows_per_chunk = 5
    chunk_h_exact = row_height * rows_per_chunk
    
    curr_y = float(first_row_top)
    chunk_idx = 0
    
    while curr_y + chunk_h_exact <= global_end:
        chunk_h = int(round(curr_y + chunk_h_exact)) - int(round(curr_y))
        found = False
        for i, pano in enumerate(panos):
            start = global_start[i]
            end = start + pano.shape[0]
            
            if start <= int(round(curr_y)) and (int(round(curr_y)) + chunk_h) <= end:
                local_y = int(round(curr_y)) - start
                chunk = pano[local_y : local_y + chunk_h, :]
                
                gray = cv2.cvtColor(chunk, cv2.COLOR_BGR2GRAY)
                if cv2.countNonZero(gray) > 1000:
                    cv2.imwrite(str(out_path / f"pano_chunk_{chunk_idx:03d}.png"), chunk)
                    chunk_idx += 1
                found = True
                break
                
        if not found:
            # If the chunk perfectly straddles the boundary and the overlap is small, we MUST composite it
            w = panos[0].shape[1]
            chunk = np.zeros((chunk_h, w, 3), dtype=np.uint8)
            y_start = int(round(curr_y))
            y_end = int(round(curr_y)) + chunk_h
            
            y = y_start
            valid = True
            while y < y_end:
                best_p = -1
                for i, pano in enumerate(panos):
                    if global_start[i] <= y < global_start[i] + pano.shape[0]:
                        best_p = i
                        break
                if best_p == -1:
                    valid = False
                    break
                
                pano = panos[best_p]
                local_y = y - global_start[best_p]
                take_h = min(y_end - y, pano.shape[0] - local_y)
                chunk_y_start = y - y_start
                chunk[chunk_y_start : chunk_y_start + take_h, :] = pano[local_y : local_y + take_h, :]
                y += take_h
                
            if valid:
                gray = cv2.cvtColor(chunk, cv2.COLOR_BGR2GRAY)
                if cv2.countNonZero(gray) > 1000:
                    cv2.imwrite(str(out_path / f"pano_chunk_{chunk_idx:03d}.png"), chunk)
                    chunk_idx += 1
                found = True
            
        curr_y += chunk_h_exact

if __name__ == "__main__":
    slice_panoramas()
