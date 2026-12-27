# Aura ASCII Eyes

Aura turns a still image into a short, colored ASCII-art video. The characters
are rendered as glyphs, so their density and color recreate the source image.
The animation can reveal the picture gradually, drift or zoom, and (in the
`aura2.py` version) blink.

## Scripts

- `aura2.py` creates the newer animation with a gradual character reveal,
  gentle zoom and pan, and a configurable blink.
- `aura.py` creates an earlier version with a gradual reveal, gentle movement,
  and a subtle shimmer after the image is fully revealed.

Both scripts accept an input image and can save either an MP4 video or a small
set of PNG preview frames.

## Requirements

- Python 3
- Python packages: NumPy, OpenCV, and Pillow
- [FFmpeg](https://ffmpeg.org/) installed and available on `PATH` to create MP4
  videos
- A monospaced font file. The scripts currently use
  `C:/Windows/Fonts/consola.ttf`; change `FONT_PATH` in the script if that path
  does not exist on your computer.

Install the Python packages with:

```bash
python -m pip install numpy opencv-python pillow
```

Check that FFmpeg is available:

```bash
ffmpeg -version
```

## Usage

Run a script from this folder and pass the path to an image:

```bash
python aura2.py eyes.png
```

By default, this writes `ascii_eyes.mp4` in the current directory. Choose a
different output path with `-o` or `--out`:

```bash
python aura2.py eyes.png --out output/my-animation.mp4
```

Crop unwanted pixels from the left edge of the input:

```bash
python aura2.py eyes.png --crop-left 18
```

Save still preview frames instead of rendering a video:

```bash
python aura2.py eyes.png --preview
```

The earlier implementation can be run the same way:

```bash
python aura.py eyes.png --out earlier-version.mp4
python aura.py eyes.png --preview
```

For `aura2.py`, `--debug-eyes` saves `eyes_debug.png` with the configured eye
regions drawn over the cropped image:

```bash
python aura2.py eyes.png --debug-eyes
```

Use an image you have permission to process and share. Generated videos and
preview images are saved locally; review them before sharing.

## Customization

Animation settings such as output size, frame rate, character density, reveal
timing, movement, and blink timing are defined near the top of each script.
`aura2.py` also defines eye positions for the blink effect; adjust `EYES` when
using a different image, and use `--debug-eyes` to inspect their placement.

## Notes

- Rendering a 12-second, 1080p video can take some time and requires enough
  memory for image processing.
- The sample input image and pre-rendered MP4 are separate assets; the scripts
  do not require that sample image if you provide your own.
