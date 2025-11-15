from pathlib import Path

FPS = 10.0
ROOT = Path(__file__).resolve().parents[1]
#IMG_DIR = ROOT / "data" / "room1" / "images"
IMG_DIR = ROOT / "data" / "room1" / "iphone_images"
#OUT_PATH = ROOT / "data" / "room1" / "timestamps.txt"
OUT_PATH = ROOT / "data" / "room1" / "iphone_timestamps.txt"

files = sorted(f for f in IMG_DIR.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"})

with OUT_PATH.open("w") as f:
    for i, img in enumerate(files):
        t = i / FPS
        f.write(f"{t:.6f} {img.name}\n")

print(f"Wrote {len(files)} timestamps to {OUT_PATH}")
