"""
Full grid-stitch pipeline for every capture video.
For each captures_grid/pogo_XX.mp4:
  1. dense-extract frames (~1 per <1 row of scroll) so overlaps never alias
  2. stitch into ONE clean panorama (gap-snapped seams)

Outputs:
  extracted_frames/grid_dense/pogo_XX/   (dense frames)
  extracted_frames/grid_panorama/pogo_XX_panorama.png
"""
import cv2, numpy as np, glob, sys
from pathlib import Path

TOP, BOT = 434, 250          # fixed UI crop: header 434px, FAB footer 250px
TARGET   = 280               # dense-extract: emit every ~280px measured scroll
STEP     = 2                 # inspect every Nth video frame
CX1, CX2 = 0.05, 0.78        # match columns (skip left edge + right scroll tab)

def band(f):
    return f[TOP: f.shape[0]-BOT]

# ---------- 1. dense extraction ---------- #
def dense_extract(video):
    name = Path(video).stem
    out = Path(f"extracted_frames/grid_dense/{name}"); out.mkdir(parents=True, exist_ok=True)
    existing = sorted(out.glob("*.png"))
    if len(existing) > 20:
        print(f"[{name}] dense frames already present ({len(existing)}), skipping extract")
        return out
    cap = cv2.VideoCapture(video)
    ok, frame = cap.read()
    if not ok: return out
    b0 = band(frame); h, w = b0.shape[:2]
    xa, xb = int(w*CX1), int(w*CX2)
    def cols_gray(f):
        return cv2.cvtColor(band(f)[:, xa:xb], cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    prev_g = cols_gray(frame); acc = 0.0; emitted = 0
    cv2.imwrite(str(out/f"{name}_dense_{emitted:04d}.png"), frame); emitted += 1
    # Track features from the bottom of the screen because they scroll upwards
    ty = int(h * 0.75)
    
    while True:
        for _ in range(STEP):
            ok, frame = cap.read()
            if not ok: break
        if not ok: break
        cur_g = cols_gray(frame)
        
        # 600px tall template to prevent aliasing with identical rows
        TH = 300
        tmpl = prev_g[ty-TH:ty+TH, :]
        
        # Full band search to catch huge jumps during motion blur
        search = cur_g
        res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        
        # step = original_y - found_y
        step = (ty-TH) - max_loc[1]
        
        # If good match, accept it. (Even huge steps like 600px are accepted).
        if max_val > 0.4 and step > -50:
            acc += step
            prev_g = cur_g
            
            # If we jumped a massive amount, we might need to emit multiple frames!
            # Since we only have the current clear video frame, we emit it once,
            # and just carry over the remaining distance in acc.
            # This ensures stitch() will see the large gap and fill it properly.
            if acc >= TARGET:
                cv2.imwrite(str(out/f"{name}_dense_{emitted:04d}.png"), frame)
                emitted += 1
                
                # IMPORTANT: Subtract TARGET, don't reset to 0!
                # If step was 600, acc becomes 600. We emit a frame.
                # acc becomes 320. Next frame will be emitted sooner!
                # Actually, if we jump by 600, should we emit TWO frames?
                # If we emit TWO identical frames, stitch() will see s=0 between them,
                # which doesn't help. It's better to emit ONE frame, and let the 
                # remaining acc cause the next frame to be emitted very soon.
                # But wait! If we emit ONE frame, the gap between the LAST frame 
                # and THIS frame is 600px! stitch() will handle this perfectly now!
                # So we just subtract TARGET!
                acc -= TARGET
                
                # If it's STILL >= TARGET (e.g. jumped 800px), just cap it
                # so we don't emit a million identical frames.
                # Wait, if acc is still >= TARGET, the next video frame will
                # instantly emit another dense frame. This is fine!
                
    cap.release()
    print(f"[{name}] dense-extracted {emitted} frames")
    return out

# ---------- 2. stitch ---------- #
def stitch(dense_dir):
    name = dense_dir.name
    fs = sorted(dense_dir.glob("*.png"))
    frames = [cv2.imread(str(p)) for p in fs]
    bands = [band(f) for f in frames]
    h, w = bands[0].shape[:2]
    x1, x2 = int(w*CX1), int(w*CX2)
    gs = [cv2.cvtColor(b[:, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32) for b in bands]
    hann = cv2.createHanningWindow((x2-x1, h), cv2.CV_32F)
    cum = [0.0]
    # Track features from the bottom of the screen because they scroll upwards
    ty = int(h * 0.75)
    valid_gs = [gs[0]]
    valid_bands = [bands[0]]
    for i in range(1, len(gs)):
        # Use a 600px tall template to prevent aliasing with identical rows
        TH = 300
        tmpl = valid_gs[-1][ty-TH:ty+TH, :]
        
        # Search the entire band to catch large gaps (e.g. 600px+)
        search = gs[i]
        res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        
        # step = original_y - found_y
        s = (ty-TH) - max_loc[1]
        
        print(f"stitch step s = {s}")
        if s < -10:
            print("Bounce detected! Truncating.")
            break
        if s > 15: # Ignore negative steps or tiny stutters
            cum.append(cum[-1] + s)
            valid_bands.append(bands[i])
            valid_gs.append(gs[i])
    cum = np.array(cum)
    bands = valid_bands
    pano_h = int(cum[-1] + h)

    # Calculate complexity profile per panorama row
    # Instead of counting dark pixels (which fails on light Pokemon like Dugtrio),
    # we measure the standard deviation of grayscale pixels.
    # The gap between rows is flat (low std dev). Sprites/text have high std dev.
    complexity = np.zeros(pano_h) + 9999.0  # fill with high value
    for i, b in enumerate(bands):
        g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(float)
        # std dev of each row
        d = np.std(g, axis=1)
        v = np.arange(h); P = (v + cum[i]).astype(int); inr = (P >= 0) & (P < pano_h)
        # We want the minimum complexity (flattest area)
        complexity[P[inr]] = np.minimum(complexity[P[inr]], d[v[inr]])

    def snap(M):
        a, bb = max(0, int(M-200)), min(pano_h, int(M+200))
        return a + int(np.argmin(complexity[a:bb])) if bb > a else int(M)

    canvas = np.zeros((pano_h, w, 3), np.uint8)
    centers = cum + h*0.5
    prev = 0
    for i, b in enumerate(bands):
        lo = prev
        # BIAS SEAM: Instead of centers, take as much of the NEXT frame as possible!
        # cum[i+1] is where the next frame STARTS. 
        # Add 200px safety margin to avoid the very top edge.
        if i == len(bands)-1:
            hi = pano_h
        else:
            hi = snap(cum[i+1] + 200)
            
        hi = max(hi, lo+1)
        rows = np.arange(lo, min(hi, pano_h)); v = (rows - cum[i]).astype(int)
        ok = (v >= 0) & (v < h)
        canvas[rows[ok]] = b[v[ok]]; prev = hi

    outp = Path("extracted_frames/grid_panorama"); outp.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outp/f"{name}_panorama.png"), canvas)
    print(f"[{name}] panorama {canvas.shape}  (~{pano_h//390} rows, ~{pano_h//390*3} Pokemon)  from {len(frames)} frames")

if __name__ == "__main__":
    vids = sorted(glob.glob("captures_grid/pogo_*.mp4"))
    if len(sys.argv) > 1:
        vids = [v for v in vids if Path(v).stem in sys.argv[1:]]
    for v in vids:
        d = dense_extract(v)
        stitch(d)
    print("ALL DONE")
