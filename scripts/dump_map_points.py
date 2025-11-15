# dump_map_points.py
import time

import redis
import numpy as np

# Connect to Redis inside the container
r = redis.Redis(host="localhost", port=6379, db=0)

# Ask ORB-SLAM3 backend for the current map
r.publish("orbSlam_getMap", 0)

# Wait for backend to respond and set orbSlam_Map
raw = None
for i in range(50):  # wait up to ~5 seconds
    raw = r.get("orbSlam_Map")
    if raw is not None:
        break
    time.sleep(0.1)

if raw is None:
    raise RuntimeError(
        "orbSlam_Map is not set in Redis. "
        "Make sure redisConnectOrbSlam.py is running and that SLAM has processed some frames."
    )

arr = np.frombuffer(raw, dtype=np.float32)

# Try to infer layout
if arr.size % 3 == 0:
    pts = arr.reshape(-1, 3)
elif arr.size % 4 == 0:
    pts = arr.reshape(-1, 4)[:, :3]
elif arr.size % 6 == 0:
    pts = arr.reshape(-1, 6)[:, :3]
else:
    raise ValueError(f"Unknown map format: {arr.size} floats")

print("Map points shape:", pts.shape)

#out_path = "/dockerMount/data/room1/map_points.npy"
out_path = "/dockerMount/data/room1/iphone_map_points.npy"
np.save(out_path, pts)
print("Saved to", out_path)
