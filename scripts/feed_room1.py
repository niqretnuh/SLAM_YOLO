# scripts/feed_room1.py
from pathlib import Path
import cv2
import numpy as np
import redis
import time

ROOT = Path("/dockerMount/data/room1")
#IMG_DIR = ROOT / "images"
IMG_DIR = ROOT / "iphone_images"
#TS_FILE = ROOT / "timestamps.txt"
TS_FILE = ROOT / "iphone_timestamps.txt"

r = redis.Redis(host="localhost", port=6379, db=0)

def load_list():
    ts = []
    files = []
    with TS_FILE.open() as f:
        for line in f:
            t_str, fname = line.strip().split()
            ts.append(float(t_str))
            files.append(fname)
    return ts, files

if __name__ == "__main__":
    ts_list, files = load_list()
    print(f"Loaded {len(files)} frames from room1")

    start = time.time()
    for i, (t, fname) in enumerate(zip(ts_list, files)):
        img = cv2.imread(str(IMG_DIR / fname), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[{i}] Failed to load {fname}")
            continue

        r.set("rawPinholeGrayImage", img.tobytes())
        r.set("orbSlam_newImageAvailable", 1)

        if i % 50 == 0:
            print(f"Feeding frame {i}/{len(files)}: {fname}")

    print("Saved poses and times for room1.")

'''
import time
from pathlib import Path

import redis
import cv2
import numpy as np

DATA_ROOT = Path("/dockerMount/data/room1")   # inside container
IMG_DIR = DATA_ROOT / "images"
TS_FILE = DATA_ROOT / "timestamps.txt"

r = redis.Redis(host="localhost", port=6379, db=0)

# Load image list + timestamps
entries = []
with TS_FILE.open("r") as f:
    for line in f:
        t_str, fname = line.strip().split()
        t = float(t_str)
        entries.append((t, fname))

print(f"Loaded {len(entries)} frames from room1")

start = time.time()
pose_times = []
poses = []

for i, (t_sim, fname) in enumerate(entries):
    img_path = IMG_DIR / fname
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[{i}] Failed to load {img_path}")
        continue

    # Put raw image into Redis as bytes
    r.set("rawPinholeGrayImage", img.tobytes())
    r.set("orbSlam_newImageAvailable", 1)

    # Optional: give SLAM a bit of time
    time.sleep(0.01)

    # Read back pose if available
    pose_bytes = r.get("orbSlam_Pose")
    if pose_bytes is not None:
        mat = np.frombuffer(pose_bytes, dtype=np.float32)
        if mat.size == 16:
            T = mat.reshape(4, 4)
            poses.append(T)
            pose_times.append(t_sim)

    if i % 50 == 0:
        print(f"Feeding frame {i}/{len(entries)}: {fname}")

# Save poses to /dockerMount/data/room1
poses = np.array(poses, dtype=np.float32)
pose_times = np.array(pose_times, dtype=np.float64)

np.save(DATA_ROOT / "poses_Tcw.npy", poses)
np.save(DATA_ROOT / "pose_times.npy", pose_times)
print("Saved poses and times for room1.")
'''