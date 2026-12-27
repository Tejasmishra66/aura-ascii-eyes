import sys, subprocess, argparse
import numpy as np, cv2
from PIL import Image, ImageFont, ImageDraw

ap = argparse.ArgumentParser(description="Colored ASCII-art video from a still image")
ap.add_argument("image", help="input image, e.g. eyes.png")
ap.add_argument("-o", "--out", default="ascii_eyes.mp4")
ap.add_argument("--crop-left", type=int, default=0, help="pixels to crop off the left edge")
ap.add_argument("--preview", action="store_true", help="save a few PNG frames instead of a video")
args = ap.parse_args()
SRC, OUT, PREVIEW = args.image, args.out, args.preview
W, H, FPS, DUR = 1920, 1080, 30, 12
CW, CH = 6, 12
COLS = 296
RAMP = " .:-=+*#%@"

# Linux path; on Windows use "C:/Windows/Fonts/consola.ttf", on macOS "/System/Library/Fonts/Menlo.ttc"
FONT_PATH = "C:/Windows/Fonts/consola.ttf"
rng = np.random.default_rng(7)

# ---- source (crop the black edge bar on the left) ----
img = Image.open(SRC).convert("RGB")
img = img.crop((args.crop_left, 0, img.width, img.height))
src = np.array(img)
sh, sw = src.shape[:2]
ROWS = int(round(COLS * CW * sh / sw / CH))
print("grid", COLS, ROWS)

# ---- glyph atlas (coverage masks) ----
font = ImageFont.truetype(FONT_PATH, 10)
chars = list(RAMP)
masks = []
for c in chars:
    g = Image.new("L", (CW, CH), 0)
    ImageDraw.Draw(g).text((0, 0), c, font=font, fill=255)
    masks.append(np.array(g, dtype=np.float32) / 255.0) # type: ignore
masks = np.stack(masks)                      # (n, CH, CW)
cover = masks.mean(axis=(1, 2))
# order ramp by actual ink coverage so brightness maps monotonically
order = np.argsort(cover)
masks = masks[order]
cover = cover[order]
cov_norm = cover / cover.max()
N = len(masks)

def sample(t): # type: ignore
    """Slow drift/zoom so the still image feels alive; return (ROWS, COLS, 3) float 0..1."""
    z = 1.0 + 0.035 * (t / DUR)
    dx = 6 * np.sin(2 * np.pi * t / 9.0) # type: ignore
    dy = 3 * np.sin(2 * np.pi * t / 7.0 + 1) # type: ignore
    M = np.float32([[z, 0, (1 - z) * sw / 2 + dx], [0, z, (1 - z) * sh / 2 + dy]]) # type: ignore
    w = cv2.warpAffine(src, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) # type: ignore
    s = cv2.resize(w, (COLS, ROWS), interpolation=cv2.INTER_AREA)
    return s.astype(np.float32) / 255.0 # type: ignore

thr = rng.random((ROWS, COLS))               # per-cell reveal time
scr_seed = rng.random((ROWS, COLS))

def render(t):
    rgb = sample(t)
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    # contrast stretch with fixed range (same for whole video)
    lo, hi = 0.10, 0.62
    l = np.clip((lum - lo) / (hi - lo), 0, 1) ** 0.85
    idx = np.clip((l * (N - 1)).astype(int), 0, N - 1)

    # reveal: sparse dots -> full, eased over 0.3..5.0 s
    p = np.clip((t - 0.3) / 4.7, 0, 1)
    p = p * p * (3 - 2 * p)
    shown = thr < p * 1.02
    # freshly revealed cells scramble for ~0.5s before settling
    age = (p - thr) / 0.12
    scramble = shown & (age < 1.0)
    rnd = rng.integers(0, N, size=idx.shape)
    idx = np.where(scramble, np.maximum(rnd, idx // 2), idx)
    # tiny steady shimmer once complete
    if p >= 1.0:
        sh_mask = rng.random(idx.shape) < 0.004
        idx = np.where(sh_mask, np.clip(idx + rng.integers(-6, 7, idx.shape), 0, N - 1), idx)

    # colour: image hue/saturation at high brightness, glyph density carries the luminance
    mx = np.clip(rgb.max(axis=2, keepdims=True), 0.08, 1)
    hue = rgb / mx
    col = np.clip(hue * (0.45 + 0.75 * l[..., None]), 0, 1)

    m = masks[idx]                                          # (R, C, CH, CW)
    m = m * shown[..., None, None]
    frame = m[..., None] * col[:, :, None, None, :]         # (R,C,CH,CW,3)
    frame = frame.transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, COLS * CW, 3)
    canvas = np.zeros((H, W, 3), np.float32)
    oy = (H - ROWS * CH) // 2
    ox = (W - COLS * CW) // 2
    canvas[oy:oy + ROWS * CH, ox:ox + COLS * CW] = frame
    return (canvas * 255).astype(np.uint8)

n = FPS * DUR
if PREVIEW:
    for t in (0.8, 2.0, 3.5, 6.0, 11.0):
        Image.fromarray(render(t)).save(f"prev_{t}.png")
    sys.exit()

ff = subprocess.Popen(
    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
     "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
     "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT],
    stdin=subprocess.PIPE)
for i in range(n):
    ff.stdin.write(render(i / FPS).tobytes())
ff.stdin.close(); ff.wait()
print("done", OUT)