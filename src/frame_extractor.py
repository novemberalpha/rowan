#!/usr/bin/env python3
"""
Frame Extractor Module for Pokémon Go Inventory Capture.
Uses OpenCV pixel-comparison (MSE) to dynamically detect swipes and capture 
the frame exactly BEFORE the next swipe begins, guaranteeing fully animated IVs.
"""

import os
import cv2
import numpy as np
import glob
from pathlib import Path
from typing import List, Dict

class FrameExtractor:
    def __init__(self, output_dir: str = "./extracted_frames", frame_interval_sec: float = 1.6):
        # We ignore frame_interval_sec for OpenCV extraction, but keep it for signature compatibility
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Threshold for MSE (Mean Squared Error). 
        # A 1080p video translation will cause a huge spike (200-1500+).
        self.mse_threshold = 150.0

    def extract_from_video(self, video_path: str) -> List[Dict]:
        """
        Extracts frames using OpenCV swipe detection.
        Captures the frame exactly BEFORE the next swipe starts.
        """
        video_path_obj = Path(video_path)
        if not video_path_obj.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        segment_name = video_path_obj.stem
        seg_output_dir = self.output_dir / segment_name
        seg_output_dir.mkdir(parents=True, exist_ok=True)

        existing_files = sorted(list(seg_output_dir.glob("*_frame_*.png")))
        if existing_files:
            print(f"[FrameExtractor] Found {len(existing_files)} pre-extracted frames in {seg_output_dir}. Skipping OpenCV.")
            
            # Rebuild metadata
            metadata_list = []
            for idx, frame_path in enumerate(existing_files):
                metadata_list.append({
                    "segment": segment_name,
                    "frame_index": idx + 1,
                    "timestamp_sec": 0.0, # We don't have the original timestamp, but it's not used anyway
                    "file_path": str(frame_path.resolve())
                })
            return metadata_list

        print(f"[FrameExtractor] Processing {video_path_obj.name} with OpenCV Swipe Detection...")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[FrameExtractor] Warning: Failed to open {video_path} with OpenCV. Skipping.")
            return []

        fps = cap.get(cv2.CAP_PROP_FPS)
        ret, prev_frame = cap.read()
        if not ret:
            cap.release()
            return []

        height, width = prev_frame.shape[:2]

        # ROI: Bottom Right (IV bars only). Avoids the circular badge completely!
        def get_roi_gray(frame, w, h):
            y1, y2 = int(h * 0.60), int(h * 0.85)
            x1, x2 = int(w * 0.25), int(w * 0.50)
            roi = frame[y1:y2, x1:x2]
            # Resize to fixed dimension for stable MSE across different device resolutions
            down_width = 320
            down_height = int(roi.shape[0] * (down_width / roi.shape[1]))
            return cv2.cvtColor(cv2.resize(roi, (down_width, down_height)), cv2.COLOR_BGR2GRAY).astype("float")

        prev_gray = get_roi_gray(prev_frame, width, height)
        
        frame_idx = 0
        in_swipe = False
        
        extracted_frames_meta = []
        
        frame_count = 0
        
        # A true swipe slide + animation takes time. The bash script sleeps for 1.0s (60 frames) after every swipe.
        # By requiring 20 frames (~333ms) of absolute stillness, we flawlessly bypass any mid-swipe lag spikes!
        required_settle_frames = 20
        settle_frames = 0
        
        # Low threshold because the IV bars area is extremely static once rendered
        mse_threshold = 30.0
        
        # Extract the very first frame immediately (it's already settled at video start)
        out_path = seg_output_dir / f"{segment_name}_frame_{frame_count:04d}.png"
        cv2.imwrite(str(out_path), prev_frame)
        extracted_frames_meta.append({
            "segment": segment_name,
            "frame_index": frame_count,
            "timestamp_sec": 0.0,
            "file_path": str(out_path.resolve())
        })
        frame_count += 1
        
        while True:
            ret, frame = cap.read()
            if not ret: 
                # If the video cuts off during the settle period (e.g. user hit Ctrl+C), save the last frame!
                if in_swipe and settle_frames > 5:
                    out_path = seg_output_dir / f"{segment_name}_frame_{frame_count:04d}.png"
                    cv2.imwrite(str(out_path), prev_frame)
                    extracted_frames_meta.append({
                        "segment": segment_name,
                        "frame_index": frame_count,
                        "timestamp_sec": frame_idx / fps,
                        "file_path": str(out_path.resolve())
                    })
                break
                
            frame_idx += 1
            gray = get_roi_gray(frame, width, height)
            
            err = np.sum((prev_gray - gray) ** 2)
            err /= float(prev_gray.shape[0] * prev_gray.shape[1])
            
            is_moving = err > mse_threshold
            
            if is_moving:
                if not in_swipe:
                    in_swipe = True # Animation started (sliding, bars filling, or stamp dropping)
                settle_frames = 0
            else:
                if in_swipe:
                    settle_frames += 1
                    if settle_frames >= required_settle_frames:
                        # Animation has completely finished and settled! Capture this exact frame!
                        in_swipe = False
                        
                        out_path = seg_output_dir / f"{segment_name}_frame_{frame_count:04d}.png"
                        cv2.imwrite(str(out_path), frame)
                        
                        extracted_frames_meta.append({
                            "segment": segment_name,
                            "frame_index": frame_count,
                            "timestamp_sec": frame_idx / fps,
                            "file_path": str(out_path.resolve())
                        })
                        frame_count += 1
                        
            prev_gray = gray

        cap.release()
        print(f"[FrameExtractor] Extracted {len(extracted_frames_meta)} precisely-timed frames to {seg_output_dir}")
        return extracted_frames_meta

    def extract_from_directory(self, captures_dir: str = "./captures", pattern: str = "pogo_*.mp4") -> List[Dict]:
        captures_path = Path(captures_dir)
        video_files = sorted(list(captures_path.glob(pattern)))
        
        if not video_files:
            raise FileNotFoundError(f"No video files found in {captures_dir} matching {pattern}")

        all_metadata = []
        for video_file in video_files:
            meta = self.extract_from_video(str(video_file))
            all_metadata.extend(meta)

        return all_metadata

class GridExtractor(FrameExtractor):
    def extract_from_video(self, video_path: str) -> List[Dict]:
        video_path_obj = Path(video_path)
        if not video_path_obj.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        segment_name = video_path_obj.stem
        seg_output_dir = self.output_dir / segment_name
        seg_output_dir.mkdir(parents=True, exist_ok=True)

        existing_files = sorted(list(seg_output_dir.glob("*_frame_*.png")))
        if existing_files:
            print(f"[GridExtractor] Found {len(existing_files)} pre-extracted frames in {seg_output_dir}. Skipping OpenCV.")
            metadata_list = []
            for idx, frame_path in enumerate(existing_files):
                metadata_list.append({
                    "segment": segment_name,
                    "frame_index": idx + 1,
                    "timestamp_sec": 0.0,
                    "file_path": str(frame_path.resolve())
                })
            return metadata_list

        print(f"[GridExtractor] Processing {video_path_obj.name} with OpenCV Swipe Detection...")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []

        fps = cap.get(cv2.CAP_PROP_FPS)
        ret, prev_frame = cap.read()
        if not ret:
            cap.release()
            return []

        height, width = prev_frame.shape[:2]

        # ROI: Center of the screen. Avoids the top search bar and bottom nav buttons.
        def get_roi_gray(frame, w, h):
            y1, y2 = int(h * 0.20), int(h * 0.85)
            x1, x2 = int(w * 0.10), int(w * 0.90)
            roi = frame[y1:y2, x1:x2]
            down_width = 320
            down_height = int(roi.shape[0] * (down_width / roi.shape[1]))
            return cv2.cvtColor(cv2.resize(roi, (down_width, down_height)), cv2.COLOR_BGR2GRAY).astype("float")

        prev_gray = get_roi_gray(prev_frame, width, height)
        
        frame_idx = 0
        in_swipe = False
        extracted_frames_meta = []
        frame_count = 0
        
        required_settle_frames = 20
        settle_frames = 0
        mse_threshold = 40.0
        
        # Extract the very first frame immediately
        out_path = seg_output_dir / f"{segment_name}_frame_{frame_count:04d}.png"
        cv2.imwrite(str(out_path), prev_frame)
        extracted_frames_meta.append({"segment": segment_name, "frame_index": frame_count, "file_path": str(out_path.resolve())})
        frame_count += 1
        
        while True:
            ret, frame = cap.read()
            if not ret: 
                if in_swipe and settle_frames > 5:
                    out_path = seg_output_dir / f"{segment_name}_frame_{frame_count:04d}.png"
                    cv2.imwrite(str(out_path), prev_frame)
                    extracted_frames_meta.append({"segment": segment_name, "frame_index": frame_count, "file_path": str(out_path.resolve())})
                break
                
            frame_idx += 1
            gray = get_roi_gray(frame, width, height)
            
            err = np.sum((prev_gray - gray) ** 2) / float(prev_gray.shape[0] * prev_gray.shape[1])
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
                        out_path = seg_output_dir / f"{segment_name}_frame_{frame_count:04d}.png"
                        cv2.imwrite(str(out_path), frame)
                        extracted_frames_meta.append({"segment": segment_name, "frame_index": frame_count, "file_path": str(out_path.resolve())})
                        frame_count += 1
                        
            prev_gray = gray

        cap.release()
        print(f"[GridExtractor] Extracted {len(extracted_frames_meta)} frames to {seg_output_dir}")
        return extracted_frames_meta

class DetailExtractor(FrameExtractor):
    def extract_from_video(self, video_path: str) -> List[Dict]:
        video_path_obj = Path(video_path)
        if not video_path_obj.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        segment_name = video_path_obj.stem
        seg_output_dir = self.output_dir / segment_name
        seg_output_dir.mkdir(parents=True, exist_ok=True)

        existing_files = sorted(list(seg_output_dir.glob("*_pokemon_*_top.png")))
        if existing_files:
            print(f"[DetailExtractor] Found {len(existing_files)} pre-extracted pokemon in {seg_output_dir}. Skipping OpenCV.")
            metadata_list = []
            for idx, top_path in enumerate(existing_files):
                metadata_list.append({
                    "segment": segment_name,
                    "pokemon_index": idx + 1,
                    "top_path": str(top_path.resolve()),
                    "mid_path": str(top_path.with_name(top_path.name.replace("_top", "_mid")).resolve()),
                    "bottom_path": str(top_path.with_name(top_path.name.replace("_top", "_bottom")).resolve())
                })
            return metadata_list

        print(f"[DetailExtractor] Processing {video_path_obj.name} with 3-Phase State Machine...")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[DetailExtractor] Warning: Failed to open {video_path}. Skipping.")
            return []

        fps = cap.get(cv2.CAP_PROP_FPS)
        ret, prev_frame = cap.read()
        if not ret:
            cap.release()
            return []

        # ROI for detecting motion (Left edge of screen, avoids 3D models which have idle animations)
        y1, y2 = int(prev_frame.shape[0] * 0.20), int(prev_frame.shape[0] * 0.80)
        x1, x2 = int(prev_frame.shape[1] * 0.05), int(prev_frame.shape[1] * 0.20)
        
        def get_roi_gray(frame):
            roi = frame[y1:y2, x1:x2]
            down_width = 320
            down_height = int(roi.shape[0] * (down_width / roi.shape[1]))
            return cv2.cvtColor(cv2.resize(roi, (down_width, down_height)), cv2.COLOR_BGR2GRAY).astype("float")

        prev_gray = get_roi_gray(prev_frame)
        
        state = "IDLE_TOP" 
        settle_frames = 0
        motion_frames = 0
        
        pokemon_idx = 1
        
        top_frame = prev_frame.copy()
        bottom_frame = None
        
        mse_threshold = 40.0
        required_settle_frames = 30
        
        extracted_metadata = []
        
        def save_pokemon(p_idx, top, bot):
            base_name = f"{segment_name}_pokemon_{p_idx:04d}"
            top_p = seg_output_dir / f"{base_name}_top.png"
            cv2.imwrite(str(top_p), top)
            
            bot_p = seg_output_dir / f"{base_name}_bottom.png"
            if bot is not None:
                cv2.imwrite(str(bot_p), bot)
                
            extracted_metadata.append({
                "segment": segment_name,
                "pokemon_index": p_idx,
                "top_path": str(top_p.resolve()),
                "bottom_path": str(bot_p.resolve()) if bot is not None else None,
            })
            
            # Note: Stitching will be handled downstream by the MasterMerger/OCR script 
            # to keep the OpenCV extraction blazingly fast.

        def is_bottom_view(frame: np.ndarray) -> bool:
            h, w = frame.shape[:2]
            # Use a very wide horizontal slice so that random text doesn't sway the mean too much
            top_slice = frame[int(h*0.10):int(h*0.15), int(w*0.1):int(w*0.9)]
            gray = cv2.cvtColor(top_slice, cv2.COLOR_BGR2GRAY)
            mean_val = np.mean(gray)
            # The stats card is mostly solid white. With a wide slice, the black text 
            # drops the mean from 255 down to ~245. The green sky is ~160-200.
            # We use 200 as the threshold to perfectly separate the white stats card 
            # from the green sky, even during deep scrolls.
            return mean_val > 200

        while True:
            ret, frame = cap.read()
            if not ret: 
                # Video ended, save the last pokemon if it was pending
                if state in ["WAIT_BOT", "WAIT_NEXT"]:
                    save_pokemon(pokemon_idx, top_frame, bottom_frame)
                break
                
            gray = get_roi_gray(frame)
            err = np.sum((prev_gray - gray) ** 2) / float(prev_gray.shape[0] * prev_gray.shape[1])
            is_moving = err > mse_threshold
            
            if state == "IDLE_TOP":
                if not is_moving:
                    settle_frames += 1
                    if settle_frames >= required_settle_frames:
                        if not is_bottom_view(frame):
                            top_frame = frame.copy()
                            state = "WAIT_BOT"
                        settle_frames = 0
                else:
                    settle_frames = 0
                    
            elif state == "WAIT_BOT":
                if not is_moving:
                    settle_frames += 1
                    if settle_frames >= required_settle_frames:
                        if is_bottom_view(frame):
                            bottom_frame = frame.copy()
                            save_pokemon(pokemon_idx, top_frame, bottom_frame)
                            pokemon_idx += 1
                            state = "WAIT_NEXT"
                            settle_frames = 0
                else:
                    settle_frames = 0
                    
            elif state == "WAIT_NEXT":
                if not is_moving:
                    settle_frames += 1
                    if settle_frames >= required_settle_frames:
                        if not is_bottom_view(frame):
                            top_frame = frame.copy()
                            bottom_frame = None
                            state = "WAIT_BOT"
                        else:
                            # User scrolled down further on the same Pokémon!
                            # Update the bottom frame to the latest (lowest) view.
                            bottom_frame = frame.copy()
                            # pokemon_idx was already incremented in WAIT_BOT, so we update the previous one
                            save_pokemon(pokemon_idx - 1, top_frame, bottom_frame)
                        settle_frames = 0
                else:
                    settle_frames = 0

            prev_gray = gray

        cap.release()
        print(f"[DetailExtractor] Extracted {len(extracted_metadata)} Pokemon (Top/Mid/Bot) to {seg_output_dir}")
        return extracted_metadata

if __name__ == "__main__":
    import sys
    target_dir = sys.argv[1] if len(sys.argv) > 1 else "./captures_appraisal"
    
    if "detail" in target_dir.lower():
        extractor = DetailExtractor(output_dir="extracted_frames/detail")
        frames = extractor.extract_from_directory(target_dir, pattern="detail_*.mp4")
    else:
        extractor = FrameExtractor(output_dir="extracted_frames/appraisal")
        frames = extractor.extract_from_directory(target_dir, pattern="appr_*.mp4")
        
    print(f"Total extracted items: {len(frames)}")
