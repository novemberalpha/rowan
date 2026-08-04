import sys
from src.frame_extractor import GridExtractor

def run_extraction():
    extractor = GridExtractor(output_dir="./extracted_frames/grid")
    frames = extractor.extract_from_directory("captures", pattern="pogo_*.mp4")
    print(f"Total extracted grid frames: {len(frames)}")

if __name__ == "__main__":
    run_extraction()
