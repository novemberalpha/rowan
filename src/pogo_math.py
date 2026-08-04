import json
import math
from pathlib import Path

# Load base stats once
STATS_FILE = Path(__file__).parent.parent / "pogo_base_stats.json"
CPM_FILE = Path(__file__).parent.parent / "cpm.json"

_BASE_STATS = {}
_CPM = []

if STATS_FILE.exists():
    with open(STATS_FILE, 'r') as f:
        _BASE_STATS = json.load(f)

if CPM_FILE.exists():
    with open(CPM_FILE, 'r') as f:
        _CPM = json.load(f)

def get_cpm(level: float) -> float:
    """Gets the CPM for a given level (1.0 to 51.0)."""
    if level < 1.0 or level > 51.0:
        return 0.0
    
    # Levels are 1-indexed in UI, but _CPM is 0-indexed for level 1
    # Example: Level 1 -> _CPM[0]
    base_idx = int(math.floor(level)) - 1
    
    if level == math.floor(level):
        return _CPM[base_idx]
    else:
        # Half level formula: sqrt((cpm[L]^2 + cpm[L+1]^2) / 2)
        cpm1 = _CPM[base_idx]
        cpm2 = _CPM[base_idx + 1]
        return math.sqrt((cpm1**2 + cpm2**2) / 2.0)

def calculate_cp_hp(species: str, form: str, atk_iv: int, def_iv: int, hp_iv: int, level: float) -> tuple[int, int]:
    """Calculates CP and HP for a given species, form, IVs, and Level."""
    key = form.strip().upper() if form and form.strip().lower() != "unknown" else species.strip().capitalize()
    
    # Fallback to base species if form not found
    if key not in _BASE_STATS:
        key = species.strip().capitalize()
        
    if key not in _BASE_STATS:
        return 0, 0
        
    stats = _BASE_STATS[key]
    base_atk = stats['attack']
    base_def = stats['defense']
    base_sta = stats['stamina']
    
    cpm = get_cpm(level)
    
    # HP = Floor((Base Stamina + HP IV) * CPM)
    # Minimum HP is 10
    hp = math.floor((base_sta + hp_iv) * cpm)
    hp = max(10, int(hp))
    
    # CP = Floor((Base Atk + Atk IV) * Sqrt(Base Def + Def IV) * Sqrt(Base Sta + HP IV) * CPM^2 / 10)
    # Minimum CP is 10
    cp = math.floor((base_atk + atk_iv) * math.sqrt(base_def + def_iv) * math.sqrt(base_sta + hp_iv) * (cpm**2) / 10.0)
    cp = max(10, int(cp))
    
    return cp, hp

def is_valid_pokemon(species: str, form: str, cp: int, hp: int, atk_iv: int, def_iv: int, hp_iv: int) -> bool:
    """
    Checks if there is ANY valid level (1.0 to 51.0 in 0.5 increments) that produces 
    the EXACT CP and HP for the given IVs.
    """
    if not species or cp <= 0 or hp <= 0:
        return False
        
    # Test all half-levels from 1.0 to 51.0
    for l in range(2, 103):
        level = l / 2.0
        calc_cp, calc_hp = calculate_cp_hp(species, form, atk_iv, def_iv, hp_iv, level)
        if calc_cp == cp and calc_hp == hp:
            return True
            
    return False
