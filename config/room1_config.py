from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"

ROOM1_ROOT     = DATA_ROOT / "room1"
ROOM_POINTS_NPY = ROOM1_ROOT / "map_points.npy"
OBJECT_MAP_NPY  = ROOM1_ROOT / "object_map.npy"
POSES_NPY       = ROOM1_ROOT / "poses_Tcw.npy"
POSE_TIMES_NPY  = ROOM1_ROOT / "pose_times.npy"

IMG_DIR         = ROOM1_ROOT / "images"
TIMESTAMPS_TXT  = ROOM1_ROOT / "timestamps.txt"

# Freiburg-style intrinsics (TUM RGB-D, freiburg2-ish)
IMG_W, IMG_H = 640, 480
FX, FY       = 520.9, 521.0
CX, CY       = 325.1, 249.7

'''
from pathlib import Path
ROOT = Path("/Users/haoranqin/SLAM_YOLO")

DATA_ROOT = ROOT / "data" / "room1"

# Data
# from dump_map_points.py
ROOM_POINTS_NPY = DATA_ROOT / "map_points.npy"      
# from build_static_map.py
STATIC_MAP_PLY  = DATA_ROOT / "static_map.ply"      
# from build_object_map.py
OBJECT_MAP_NPY  = DATA_ROOT / "object_map.npy"      
# from feed_room1.py
POSES_NPY       = DATA_ROOT / "poses_Tcw.npy"   
POSE_TIMES_NPY  = DATA_ROOT / "pose_times.npy"

# Camera intrinsics (from calibration)
FX = 4119.32775
FY = 4140.46979
CX = 2129.77666
CY = 2814.97787

# Distortion (not needed)
K1 = 0.253453408
K2 = -0.995137054
P1 = -0.00277682918
P2 = -0.000149198055
K3 = 1.16340262

# Image dimensions (MUST match actual frames)
IMG_W = 1920
IMG_H = 1080
'''