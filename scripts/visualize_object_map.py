# scripts/visualize_object_map.py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
# add config
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config.room1_config import ROOM_POINTS_NPY, OBJECT_MAP_NPY

map_pts = np.load(ROOM_POINTS_NPY)        # (M, 3)
obj_map = np.load(OBJECT_MAP_NPY, allow_pickle=True).item()

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

ax.scatter(map_pts[:,0], map_pts[:,1], map_pts[:,2],
           s=0.5, alpha=0.2)

for cls, inst in obj_map.items():
    inst_list = inst if isinstance(inst, list) else [inst]
    for i, item in enumerate(inst_list):
        c = item["center"]
        ax.scatter(c[0], c[1], c[2], s=80)
        ax.text(c[0], c[1], c[2], f"{cls}_{i}", color="red")

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
plt.show()
