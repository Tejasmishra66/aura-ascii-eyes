"""
Colored ASCII-art video from a still photo of eyes.

Timeline (default):
  0.3 - 4.5 s   image "types itself in" (sparse characters -> full picture)
  4.5 - 8.5 s   frame drifts / zooms in slightly
  5.4 s         one natural blink (eyelids close and reopen)
  8.5 - 12 s    everything holds still

Usage:
  python ascii_eyes_v2.py eyes.png --crop-left 18 -o ascii_eyes.mp4
  python ascii_eyes_v2.py eyes.png --crop-left 18 --preview      # PNG frames only

Needs: pip install numpy opencv-python pillow   (+ ffmpeg on PATH)
"""
import sys, subprocess, argparse
import numpy as np, cv2
from PIL import Image, ImageFont, ImageDraw

# ------------------------------------------------------------------ settings
# Linux: "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
# macOS: "/System/Library/Fonts/Menlo.ttc"
FONT_PATH = "C:/Windows/Fonts/consola.ttf"
W, H, FPS, DUR = 1920, 1080, 30, 12
CW, CH = 6, 12                 # character cell size in px
COLS = 296                     # characters per row (more = more detail)
RAMP = " .:-=+*#%@"            # dark -> bright (sorted by real ink coverage below)

REVEAL_START, REVEAL_END = 0.3, 4.5      # seconds
MOVE_START, MOVE_END = 4.5, 8.5          # frame movement window
ZOOM = 0.04                              # total extra zoom (4 %)
PAN_X, PAN_Y = 14, -6                    # total pan in source pixels
BLINK_TIMES = [5.4]                      # add e.g. 5.4, 6.1 for a double blink
BLINK_LEN = 0.34                         # seconds per blink

# Eye ellipses in the CROPPED source image: (cx, cy, half_width, half_height, angle_deg)
# Tune these if you use a different photo (run with --debug-eyes to see them drawn).
EYES = [(312, 290, 132, 50, 12), (787, 232, 138, 60, -17)]

# ------------------------------------------------------------------ args
ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("-o", "--out", default="ascii_eyes.mp4")
ap.add_argument("--crop-left", type=int, default=0, help="px to crop off the left edge")
ap.add_argument("--preview", action="store_true", help="save a few PNG frames instead of video")
ap.add_argument("--debug-eyes", action="store_true", help="save eyes_debug.png with ellipses")
args = ap.parse_args()

rng = np.random.default_rng(7)

img = Image.open(args.image).convert("RGB")
img = img.crop((args.crop_left, 0, img.width, img.height))
src = np.array(img)
sh, sw = src.shape[:2]
ROWS = int(round(COLS * CW * sh / sw / CH))
print("grid", COLS, "x", ROWS)

if args.debug_eyes:
    d = src.copy()
    for cx, cy, a, b, ang in EYES:
        cv2.ellipse(d, (cx, cy), (a, b), ang, 0, 360, (0, 255, 0), 2)
    Image.fromarray(d).save("eyes_debug.png")
    sys.exit()

# ------------------------------------------------------------------ glyph atlas
font = ImageFont.truetype(FONT_PATH, 10)
masks = []
for c in RAMP:
    g = Image.new("L", (CW, CH), 0)
    ImageDraw.Draw(g).text((0, 0), c, font=font, fill=255)
    masks.append(np.array(g, dtype=np.float32) / 255.0)
masks = np.stack(masks)
order = np.argsort(masks.mean(axis=(1, 2)))
masks = masks[order]
N = len(masks)

# ------------------------------------------------------------------ blink setup
yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)

def eye_coords(cx, cy, a, b, ang):
    t = np.deg2rad(ang)
    dx, dy = xx - cx, yy - cy
    u = (dx * np.cos(t) + dy * np.sin(t)) / a
    v = (-dx * np.sin(t) + dy * np.cos(t)) / b
    return u, v

# "closed eyelid" skin: inpaint a slightly enlarged eye area from surrounding skin
fill_mask = np.zeros((sh, sw), np.uint8)
for cx, cy, a, b, ang in EYES:
    cv2.ellipse(fill_mask, (cx, cy), (int(a * 1.12), int(b * 1.2)), ang, 0, 360, 255, -1)
small = cv2.resize(src, (sw // 4, sh // 4), interpolation=cv2.INTER_AREA)
sm_mask = cv2.resize(fill_mask, (sw // 4, sh // 4), interpolation=cv2.INTER_NEAREST)
skin = cv2.inpaint(small, sm_mask, 9, cv2.INPAINT_TELEA)
skin = cv2.GaussianBlur(cv2.resize(skin, (sw, sh), interpolation=cv2.INTER_CUBIC), (0, 0), 6)
skin = skin.astype(np.float32)
lash_col = np.array([38, 24, 22], np.float32)
CLOSED_V = 0.30   # where the lids meet (in normalised eye height, -1 top .. +1 bottom)

eye_uv = [eye_coords(*e) for e in EYES]

def blink_amount(t):
    """0 = open, 1 = closed. Fast close, slightly slower open."""
    best = 0.0
    for t0 in BLINK_TIMES:
        x = (t - t0) / BLINK_LEN
        if 0 <= x <= 1:
            best = max(best, x / 0.4 if x < 0.4 else (1 - x) / 0.6)
    return float(np.clip(best, 0, 1))

def apply_blink(base, b):
    if b <= 0.001:
        return base
    out = base.astype(np.float32)
    s = b * b * (3 - 2 * b)
    vu = -1.0 + s * (CLOSED_V + 1.0)        # upper lid edge moves down
    vl = 1.0 - s * (1.0 - CLOSED_V) * 0.85  # lower lid edge moves up a little
    vl = max(vl, vu)
    for (u, v) in eye_uv:
        inside = np.clip((1.12 - np.sqrt(u * u + v * v)) / 0.08, 0, 1)   # soft ellipse
        closed = ((v < vu) | (v > vl)).astype(np.float32)
        closed = cv2.GaussianBlur(closed, (0, 0), 2.0)
        wgt = inside * closed
        out = out * (1 - wgt[..., None]) + skin * wgt[..., None]
        # lash line along the upper lid edge, fades in as lid descends
        lash = np.exp(-((v - vu) / 0.13) ** 2) * np.clip(1.0 - np.abs(u) ** 6, 0, 1) * inside
        lash *= 0.9 * min(1.0, s * 2.5)
        out = out * (1 - lash[..., None]) + lash_col * lash[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)

def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def sample(t):
    base = apply_blink(src, blink_amount(t))
    m = smooth((t - MOVE_START) / (MOVE_END - MOVE_START))
    z = 1.0 + ZOOM * m
    dx, dy = PAN_X * m, PAN_Y * m
    M = np.float32([[z, 0, (1 - z) * sw / 2 + dx], [0, z, (1 - z) * sh / 2 + dy]])
    w = cv2.warpAffine(base, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.resize(w, (COLS, ROWS), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

# ------------------------------------------------------------------ ASCII frame
thr = rng.random((ROWS, COLS))
LUM = np.array([0.299, 0.587, 0.114], np.float32)

def render(t):
    rgb = sample(t)
    lum = rgb @ LUM
    lo, hi = 0.10, 0.62
    l = np.clip((lum - lo) / (hi - lo), 0, 1) ** 0.85
    idx = np.clip((l * (N - 1)).astype(int), 0, N - 1)

    # each cell has its own reveal time; newly revealed cells flicker briefly, then settle
    t_cell = REVEAL_START + (REVEAL_END - REVEAL_START - 0.4) * (0.5 - 0.5 * np.cos(np.pi * thr))
    shown = t >= t_cell
    scramble = shown & ((t - t_cell) < 0.4)
    rnd = rng.integers(0, N, size=idx.shape)
    idx = np.where(scramble, np.maximum(rnd, idx // 2), idx)

    mx = np.clip(rgb.max(axis=2, keepdims=True), 0.08, 1)
    col = np.clip((rgb / mx) * (0.45 + 0.75 * l[..., None]), 0, 1)

    m = masks[idx] * shown[..., None, None]
    frame = m[..., None] * col[:, :, None, None, :]
    frame = frame.transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, COLS * CW, 3)
    canvas = np.zeros((H, W, 3), np.float32)
    oy, ox = (H - ROWS * CH) // 2, (W - COLS * CW) // 2
    canvas[oy:oy + ROWS * CH, ox:ox + COLS * CW] = frame
    return (canvas * 255).astype(np.uint8)

# ------------------------------------------------------------------ output
if args.preview:
    for t in (2.0, 4.8, 5.4, 5.55, 6.0, 9.0):
        Image.fromarray(render(t)).save(f"prev_{t}.png")
    print("saved preview PNGs")
    sys.exit()

ff = subprocess.Popen(
    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
     "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
     "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out],
    stdin=subprocess.PIPE)
for i in range(FPS * DUR):
    ff.stdin.write(render(i / FPS).tobytes())
ff.stdin.close()
ff.wait()
print("done ->", args.out)