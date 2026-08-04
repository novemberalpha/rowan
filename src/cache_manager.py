import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel
import threading

class CacheManager:
    def __init__(self, cache_dir: str = "./data"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def load_and_backup(self, cache_filename: str, model_class: type[BaseModel]) -> dict:
        """
        Loads the existing JSON cache if it exists, renames it to a timestamped backup,
        and returns the loaded dictionary of pydantic models.
        """
        cache_path = self.cache_dir / cache_filename
        loaded_cache = {}

        # First, load ALL existing backups so we never lose historical parses
        for bak_file in self.cache_dir.glob(f"{Path(cache_filename).stem}_*.json.bak"):
            try:
                with open(bak_file, "r") as f:
                    data = json.load(f)
                    for k, v in data.items():
                        if k not in loaded_cache:
                            loaded_cache[k] = model_class(**v)
            except Exception:
                pass

        if cache_path.exists():
            try:
                with open(cache_path, "r") as f:
                    data = json.load(f)
                    for k, v in data.items():
                        if k not in loaded_cache:
                            loaded_cache[k] = model_class(**v)
                print(f"  [CacheManager] Loaded {len(loaded_cache)} records from {cache_filename} (including backups).")
                
                # Create the versioned backup for the current file
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_name = cache_path.stem + f"_{timestamp}" + cache_path.suffix + ".bak"
                backup_path = self.cache_dir / backup_name
                shutil.move(str(cache_path), str(backup_path))
                print(f"  [CacheManager] Backed up previous cache to {backup_name}")
            except Exception as e:
                print(f"  [CacheManager] Warning: Failed to load/backup {cache_filename}: {e}")
                
        return loaded_cache

    def save_incremental(self, cache_filename: str, cache_dict: dict):
        """
        Safely saves the current cache dictionary to disk atomically to prevent corruption.
        """
        cache_path = self.cache_dir / cache_filename
        temp_path = cache_path.with_suffix(".tmp")
        
        with self.lock:
            try:
                with open(temp_path, "w") as f:
                    json.dump({k: v.model_dump() for k, v in cache_dict.items()}, f, indent=2)
                # Atomic replace
                os.replace(temp_path, cache_path)
            except Exception as e:
                print(f"  [CacheManager] Error saving {cache_filename}: {e}")
