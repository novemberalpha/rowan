import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict

class GridSlicer:
    def __init__(self, output_dir: str = "./extracted_frames/grid_sliced"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.global_tile_count = 0

    def get_y_scroll_offset(self, img1: np.ndarray, img2: np.ndarray) -> Optional[int]:
        """
        Calculates how many pixels img2 scrolled DOWN relative to img1.
        Matches a slice from img1 against img2 using robust Template Matching.
        """
        h, w = img1.shape[:2]
        
        # Take a massive 30% height slice from img1, avoiding the top UI and the bottom FABs
        # 0.40 to 0.70 contains roughly 2 full rows of Pokemon, making it highly unique
        slice_y1 = int(h * 0.40)
        slice_y2 = int(h * 0.70)
        template = img1[slice_y1:slice_y2, :]
        
        # The script scrolls from 60% to 40% (20% scroll).
        # So the content should shift UP by ~20%.
        # We search in img2 from 0.05 to 0.65 to give it plenty of room to find it.
        search_area = img2[int(h * 0.05):int(h * 0.65), :]
        
        res = cv2.matchTemplate(cv2.cvtColor(search_area, cv2.COLOR_BGR2GRAY), 
                                cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), 
                                cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        
        if max_val > 0.5:
            # max_loc[1] is the y-coordinate where the template was found in the search area.
            # To get the absolute coordinate in img2, we add the search area offset.
            found_y_in_img2 = max_loc[1] + int(h * 0.05)
            
            # The scroll distance is how much it moved UP
            scroll_dist = slice_y1 - found_y_in_img2
            return scroll_dist
            
        return None
            
    def calculate_exact_row_height(self, frame: np.ndarray) -> float:
        h = frame.shape[0]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_green = np.array([45, 100, 100])
        upper_green = np.array([75, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)
        row_sums = np.sum(mask, axis=1)
        
        peaks = []
        for y in range(15, h-15):
            # Health bars are perfectly horizontal, creating massive sharp spikes in the row sum.
            # We compare to y-15 and y+15 because the health bar itself can be 10-13px thick due to anti-aliasing.
            if row_sums[y] > 2000 and row_sums[y] > row_sums[y-15] + 1500 and row_sums[y] > row_sums[y+15] + 1500:
                width = row_sums[y] / 255.0
                if width < 205: # Max width of 3 health bars is ~190px. Bulbasaur edges are >210px.
                    peaks.append(y)
                
        diffs = []
        for i in range(len(peaks)):
            for j in range(i+1, len(peaks)):
                diffs.append(peaks[j] - peaks[i])
                
        expected_h = h * 0.16
        valid_diffs = [d for d in diffs if expected_h * 0.95 < d < expected_h * 1.05]
        
        if valid_diffs:
            return float(np.median(valid_diffs))
        return expected_h

    def get_grid_phase(self, frame: np.ndarray, row_height: float) -> int:
        h = frame.shape[0]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_green = np.array([45, 100, 100])
        upper_green = np.array([75, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)
        row_sums = np.sum(mask, axis=1)
        
        peaks = []
        for y in range(15, h-15):
            # We ONLY check y-15 for sharpness, because the bottom of the health bar bleeds into the Pokemon sprite.
            if row_sums[y] > 2000 and row_sums[y] > row_sums[y-15] + 1500:
                width = row_sums[y] / 255.0
                # Tight width filter to exclude Bulbasaur sprites (which are ~215px wide)
                if width < 190: 
                    peaks.append(y)
                
        if not peaks:
            return None
            
        offsets = [(p % row_height) for p in peaks]
        phase = int(np.median(offsets))
        return phase

    def detect_grid_offset(self, frame: np.ndarray, row_height: float) -> int:
        phase = self.get_grid_phase(frame, row_height)
        h = frame.shape[0]
        
        if phase is None:
            fallback = int(h * 0.17)
            return fallback
            
        # The user requested an additional 30px shift down. 
        # Total offset is now phase + 190.
        first_row_top = phase + 190
        
        while first_row_top < 0:
            first_row_top += row_height
            
        return int(first_row_top)

    def slice_frame(self, frame: np.ndarray, global_offset_y: float, segment_name: str, best_rows: Dict[int, float], first_row_y: float, row_height: float, debug_mode: bool = False, frame_idx: int = 0) -> int:
        h, w = frame.shape[:2]
        tile_h = int(row_height)
        
        # We expand the Safe Zone to (12% to 85%) to allow 4 rows per image.
        # The search bar ends around 10%, and the FAB buttons start around 88%.
        safe_top = h * 0.12
        safe_bottom = h * 0.85
        
        debug_frame = frame.copy() if debug_mode else None
        
        for row_idx in range(1000): # Arbitrary max
            abs_y = first_row_y + (row_idx * row_height)
            local_y = int(abs_y - global_offset_y)
            
            # Stop if we've gone past the bottom of the screen
            if local_y > h:
                break
                
            # Check if this row is currently within the Safe Zone!
            if local_y >= safe_top and (local_y + tile_h) <= safe_bottom:
                # Calculate distance to absolute center of screen (50%)
                dist_to_center = abs((local_y + tile_h/2) - (h * 0.50))
                
                # If we haven't seen this row, or if this frame is closer to the center of the screen
                if row_idx not in best_rows or dist_to_center < best_rows[row_idx]:
                    best_rows[row_idx] = dist_to_center
                    
                    # Columns are exactly 1/3 of the screen width each
                    cols = [
                        (0, int(w / 3)),
                        (int(w / 3), int(2 * w / 3)),
                        (int(2 * w / 3), w)
                    ]
                    
                    if debug_mode:
                        # Draw BLUE lines to contrast against the green Pokemon and red user lines
                        for col_idx, (x1, x2) in enumerate(cols):
                            cv2.rectangle(debug_frame, (x1, local_y), (x2, local_y + tile_h), (255, 0, 0), 2)
                            cv2.putText(debug_frame, f"Row {row_idx}", (x1 + 10, local_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                            
                    for col_idx, (x1, x2) in enumerate(cols):
                        tile = frame[local_y:local_y+tile_h, x1:x2]
                        if tile.shape[0] != tile_h or tile.shape[1] != (x2-x1):
                            continue # Skip bad crops
                            
                        # Format: {video_name}_row_{idx}_col_{idx}.png
                        out_path = self.output_dir / f"{segment_name}_row_{row_idx:04d}_col_{col_idx}.png"
                        if segment_name == "pogo_01" and col_idx == 0:
                            print(f"DEBUG: Frame {frame_idx} writing {out_path.name} (local_y={local_y}, dist={dist_to_center:.1f})")
                        cv2.imwrite(str(out_path), tile)

        if debug_mode:
            debug_out_dir = Path("extracted_frames/grid_debug")
            debug_out_dir.mkdir(parents=True, exist_ok=True)
            out_path = debug_out_dir / f"{segment_name}_frame_{frame_idx:04d}_debug.png"
            cv2.imwrite(str(out_path), debug_frame)

        return len(best_rows)

    def process_segment(self, segment_dir: Path):
        frames = sorted(list(segment_dir.glob("*_frame_*.png")))
        if not frames:
            return
            
        print(f"[GridSlicer] Processing {len(frames)} frames from {segment_dir.name}...")
        
        prev_frame = cv2.imread(str(frames[0]))
        if prev_frame is None: return
        
        exact_row_height = self.calculate_exact_row_height(prev_frame)
        print(f"[GridSlicer] Exact Row Height calculated as {exact_row_height:.2f} pixels ({exact_row_height/prev_frame.shape[0]*100:.3f}%)")
        
        first_row_y = self.detect_grid_offset(prev_frame, exact_row_height)
        prev_phase = self.get_grid_phase(prev_frame, exact_row_height)
        print(f"[GridSlicer] Auto-detected absolute grid anchor at Y={first_row_y}")
        
        global_offset_y = 0.0
        best_rows = {} # Maps row_idx -> best dist_to_center
        
        # Slice the very first frame
        self.slice_frame(prev_frame, global_offset_y, segment_dir.name, best_rows, first_row_y, exact_row_height, debug_mode=True, frame_idx=0)
        
        h = prev_frame.shape[0]
        
        frame_idx = 1
        for frame_path in frames[1:]:
            curr_frame = cv2.imread(str(frame_path))
            if curr_frame is None: continue
            
            # 1. Get raw Template Matching estimate
            tm_dist = self.get_y_scroll_offset(prev_frame, curr_frame)
            if tm_dist is None:
                tm_dist = int(h * 0.20)
                
            # 2. Skip phase snapping! Green Pokemon (Venusaur/Bulbasaur) completely corrupt the phase detection.
            # Template matching is robust enough. We'll just use the raw TM distance.
            best_dist = tm_dist
            
            print(f"Frame {frame_idx:02d}: TM={tm_dist:4f}")
            
            global_offset_y += best_dist
            
            self.slice_frame(curr_frame, global_offset_y, segment_dir.name, best_rows, first_row_y, exact_row_height, debug_mode=True, frame_idx=frame_idx)
            prev_frame = curr_frame
            frame_idx += 1
            
        segment_tiles = len(best_rows) * 3
        self.global_tile_count += segment_tiles
        
        print(f"[GridSlicer] Finished segment. Total tiles so far: {self.global_tile_count}")

    def process_directory(self, grid_dir: str = "./extracted_frames/grid"):
        p = Path(grid_dir)
        segments = [d for d in p.iterdir() if d.is_dir()]
        
        for segment in sorted(segments):
            self.process_segment(segment)
            
        print(f"[GridSlicer] Pipeline Complete! Sliced {self.global_tile_count} perfectly deduplicated grid tiles.")
        return self.global_tile_count

if __name__ == "__main__":
    slicer = GridSlicer()
    slicer.process_directory()
