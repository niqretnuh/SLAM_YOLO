import numpy as np
from pathlib import Path
import sys
# add config
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config.room1_config import OBJECT_MAP_NPY

# Load object map (may contain multiple instances per class)
obj_map = np.load(OBJECT_MAP_NPY, allow_pickle=True).item()

print("===== OBJECT MAP SUMMARY =====")
total_instances = 0

for cls, instances in obj_map.items():
    # instances may be:
    #   - a dict {"center": ..., "num_points": ...}
    #   - or a list: [ {"center": ...}, {"center": ...}, ... ]
    inst_list = instances if isinstance(instances, list) else [instances]

    print(f"\nClass: {cls}")
    for i, inst in enumerate(inst_list):
        center = inst["center"]
        npts = inst["num_points"]
        print(f"  Instance {i}: center = {center}, points = {npts}")

    total_instances += len(inst_list)

print("\nTotal object instances detected:", total_instances)
