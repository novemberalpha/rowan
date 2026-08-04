import json

with open('detail_cache.json', 'r') as f:
    cache = json.load(f)

print(f"Total Detail items in cache: {len(cache)}")

# Group by video
videos = {}
for path in cache.keys():
    vid = path.split('/')[0]
    videos[vid] = videos.get(vid, 0) + 1

for vid, count in sorted(videos.items()):
    print(f"{vid}: {count} frames")
