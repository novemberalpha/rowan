#!/usr/bin/env python3
"""
Deduplicates master_inventory.csv in-place by removing identical signatures 
within a local sliding window, keeping the entry with the most detail fields.
"""

import csv
import shutil
from pathlib import Path

def is_duplicate(row1, row2, dist):
    """
    Returns True if row2 is a duplicate of row1.
    """
    # Core fields must match:
    # 1: species, 2: cp, 3: is_shiny, 4: shadow_purified_state, 5: is_favorite, 6: gender, 7: form_or_costume
    for i in [1, 2, 3, 4, 5, 6, 7]:
        if row1[i] != row2[i]:
            return False
            
    # Count how many detail fields are populated in each row (from index 8 onwards)
    pop1 = sum(1 for x in row1[8:] if x != "")
    pop2 = sum(1 for x in row2[8:] if x != "")
    
    # If both rows have no details, they are duplicates if they are within 36 indices of each other
    if pop1 == 0 and pop2 == 0:
        return dist <= 36
        
    # If both have details, check if they conflict in any populated field.
    # If there is a conflict, they are not duplicates.
    has_common_details = False
    for i in range(8, len(row1)):
        val1 = row1[i]
        val2 = row2[i]
        if val1 != "" and val2 != "":
            if val1 != val2:
                return False
            else:
                has_common_details = True
                
    # If details don't conflict, they are duplicates if close (<= 36) or if they share common details
    if dist <= 36:
        return True
    else:
        return has_common_details

def main():
    csv_path = Path("/Users/jjuhnke/Code/Rowan/master_inventory.csv")
    backup_path = Path("/Users/jjuhnke/Code/Rowan/master_inventory_backup.csv")
    
    if not csv_path.exists():
        print(f"Error: {csv_path} does not exist.")
        return

    print(f"Reading {csv_path}...")
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    print(f"Loaded {len(rows)} rows (excluding header).")

    to_remove = set()
    for i in range(len(rows)):
        if i in to_remove:
            continue
        for j in range(i + 1, len(rows)):
            if j in to_remove:
                continue
            dist = j - i
            
            # optimization: if different species, not duplicates
            if rows[i][1] != rows[j][1]:
                continue
                
            if is_duplicate(rows[i], rows[j], dist):
                pop1 = sum(1 for x in rows[i][8:] if x != "")
                pop2 = sum(1 for x in rows[j][8:] if x != "")
                if pop2 > pop1:
                    to_remove.add(i)
                    break # rows[i] is marked for removal; stop scanning for it
                else:
                    to_remove.add(j)

    print(f"Found {len(to_remove)} duplicate rows to remove.")

    # Create backup before writing in-place
    print(f"Backing up original to {backup_path}...")
    shutil.copy2(csv_path, backup_path)

    # Write back the deduplicated rows and re-number the IDs
    clean_rows = []
    new_id = 1
    for idx, r in enumerate(rows):
        if idx in to_remove:
            continue
        # Update the ID column
        r[0] = str(new_id)
        clean_rows.append(r)
        new_id += 1

    print(f"Writing {len(clean_rows)} deduplicated rows to {csv_path}...")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(clean_rows)

    print("Deduplication complete successfully!")

if __name__ == "__main__":
    main()
