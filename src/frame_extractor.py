#!/usr/bin/env python3
"""
Frame Extractor Module for Pokémon Go Inventory Capture.
Uses ffmpeg to extract keyframes at calibrated settling intervals from recorded video segments.
"""

import os
import subprocess
import glob
from pathlib import Path
from typing import List, Dict

class FrameExtractor:
    def __init__(self, output_dir: str = "./extracted_frames", frame_interval_sec: float = 1.6):
        self.output_dir = Path(output_dir)
        self.frame_interval_sec = frame_interval_sec
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_from_video(self, video_path: str) -> List[Dict]:
        """
        Extracts frames from a single video segment file.
        Returns metadata list containing frame filepaths, segment names, and timestamps.
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        segment_name = video_path.stem
        seg_output_dir = self.output_dir / segment_name
        seg_output_dir.mkdir(parents=True, exist_ok=True)

        existing_files = sorted(list(seg_output_dir.glob("frame_*.png")))
        if existing_files:
            print(f"[FrameExtractor] Found {len(existing_files)} pre-extracted frames in {seg_output_dir}. Skipping FFmpeg.")
            extracted_files = existing_files
        else:
            print(f"[FrameExtractor] Extracting frames from {video_path.name} at ~{self.frame_interval_sec}s cadence...")
            
            # ffmpeg command: extract 1 frame every frame_interval_sec
            fps_filter = f"fps=1/{self.frame_interval_sec}"
            output_pattern = str(seg_output_dir / "frame_%04d.png")

            cmd = [
                "ffmpeg",
                "-i", str(video_path),
                "-vf", fps_filter,
                output_pattern,
                "-y"
            ]

            result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode != 0:
                raise RuntimeError(f"FFmpeg extraction failed for {video_path.name} (exit code: {result.returncode})")

            extracted_files = sorted(list(seg_output_dir.glob("frame_*.png")))
            print(f"[FrameExtractor] Extracted {len(extracted_files)} frames to {seg_output_dir}")

        metadata_list = []
        for idx, frame_path in enumerate(extracted_files):
            timestamp_sec = idx * self.frame_interval_sec
            metadata_list.append({
                "segment": segment_name,
                "frame_index": idx + 1,
                "timestamp_sec": timestamp_sec,
                "file_path": str(frame_path.resolve())
            })

        return metadata_list

    def extract_from_directory(self, captures_dir: str = "./captures", pattern: str = "pogo_*.mp4") -> List[Dict]:
        """
        Processes all video segments matching pattern in order.
        """
        captures_path = Path(captures_dir)
        video_files = sorted(list(captures_path.glob(pattern)))
        if not video_files:
            # Fallback to calibration video if captures dir has no segments
            calib_video = Path("./pogo_calib.mp4")
            if calib_video.exists():
                print(f"[FrameExtractor] No {pattern} segments found in captures dir. Falling back to pogo_calib.mp4")
                video_files = [calib_video]
            else:
                raise FileNotFoundError(f"No video files found in {captures_dir} matching {pattern} or ./pogo_calib.mp4")

        all_metadata = []
        for video_file in video_files:
            meta = self.extract_from_video(str(video_file))
            all_metadata.extend(meta)

        return all_metadata


if __name__ == "__main__":
    import sys
    target_dir = sys.argv[1] if len(sys.argv) > 1 else "./captures"
    extractor = FrameExtractor()
    frames = extractor.extract_from_directory(target_dir)
    print(f"Total extracted frames: {len(frames)}")
