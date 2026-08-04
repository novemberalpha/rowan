import csv

with open('master_inventory.csv', 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

to_drop = []
for i in range(1, len(rows)):
    prev = rows[i-1]
    curr = rows[i]
    
    # Check if they are the same species
    if prev['species'] == curr['species']:
        # Check if one of them is missing Detail data (e.g. hp_current is empty)
        # Note: Because the CSV is chronological, the hallucination is adjacent.
        if prev['hp_current'] == '' or curr['hp_current'] == '':
            to_drop.append(i)

print(f"Found {len(to_drop)} adjacent identical species where one lacks Detail data.")
