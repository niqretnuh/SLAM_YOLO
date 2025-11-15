import os
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import cv2

import torch
import clip
from PIL import Image
from ultralytics import YOLO

import sys
# add config
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

'''
# freiburg config
from config.room1_config import (
    DATA_ROOT,
    ROOM_POINTS_NPY,
    OBJECT_MAP_NPY,
    POSES_NPY,
    POSE_TIMES_NPY,
    FX, FY, CX, CY,
    IMG_W, IMG_H,
)
'''
# iphone config
from config.room1_config_iphone import (
    DATA_ROOT,
    ROOM_POINTS_NPY,
    OBJECT_MAP_NPY,
    POSES_NPY,
    POSE_TIMES_NPY,
    FX, FY, CX, CY,
    IMG_W, IMG_H,
)
from config.clip_labels import CANDIDATE_LABELS

# paths
'''
# freiburg
IMG_DIR = DATA_ROOT / "room1/images"         
TS_FILE = DATA_ROOT / "room1/timestamps.txt"  
'''
IMG_DIR = DATA_ROOT / "iphone_images"         
TS_FILE = DATA_ROOT / "iphone_timestamps.txt"

# MODELS: YOLO + CLIP
# YOLO for bounding boxes (proposal generation)
_yolo_model = YOLO("yolov8s.pt")
# CLIP for semantic labeling
_device = "cuda" if torch.cuda.is_available() else "cpu"
_clip_model, _clip_preprocess = clip.load("ViT-B/32", device=_device)

# Precompute text embeddings for candidate labels
_text_tokens = clip.tokenize(CANDIDATE_LABELS).to(_device)
with torch.no_grad():
    _text_features = _clip_model.encode_text(_text_tokens)
    _text_features = _text_features / _text_features.norm(dim=-1, keepdim=True)

def classify_with_clip(crop_bgr):
    """
    Given a BGR crop (H,W,3), return (label, score) using CLIP over CANDIDATE_LABELS.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None, 0.0

    # Convert to RGB PIL Image for CLIP
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)

    image_input = _clip_preprocess(pil_img).unsqueeze(0).to(_device)

    with torch.no_grad():
        image_features = _clip_model.encode_image(image_input)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        # cosine similarity scaled by 100 is CLIP's usual trick
        logits = 100.0 * image_features @ _text_features.T
        probs = logits.softmax(dim=-1)
        best_idx = int(probs.argmax(dim=-1).item())
        best_score = float(probs[0, best_idx].item())

    best_label = CANDIDATE_LABELS[best_idx]
    return best_label, best_score

DEBUG_DIR = Path("./debug_frames")
DEBUG_DIR.mkdir(exist_ok=True)

def draw_debug_boxes(img_bgr, detections, frame_idx):
    """Draw YOLO boxes + CLIP labels onto a frame and save to debug folder."""
    img = img_bgr.copy()

    for det in detections:
        cls = det["cls"]
        (x1, y1, x2, y2) = det["bbox"]
        score = det["score"]

        # Draw rectangle
        cv2.rectangle(
            img,
            (int(x1), int(y1)), (int(x2), int(y2)),
            (0, 255, 0), 2
        )

        # Draw label text
        label = f"{cls} ({score:.2f})"
        cv2.putText(
            img,
            label,
            (int(x1), int(y1) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    out_path = DEBUG_DIR / f"frame_{frame_idx:05d}.jpg"
    cv2.imwrite(str(out_path), img)

MAX_FRAMES = 2000        
MAX_DEPTH = 15.0  
# can adjust confidence      
MIN_SCORE = 0.3  

# 1. Detection: YOLO boxes + CLIP labels
def run_detector_on_image(img_bgr, img_path=None, min_yolo_conf=0.25):
    """
    Uses YOLOv8 for bounding boxes, CLIP for semantic labels.
    Returns: list of {"cls": str, "bbox": (u1,v1,u2,v2), "score": float}
    where score is the CLIP softmax probability for the chosen label.
    """
    # YOLO expects RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = _yolo_model(img_rgb, verbose=False)[0]
    dets = []

    if results.boxes is None or len(results.boxes) == 0:
        return dets

    for box in results.boxes:
        yolo_conf = float(box.conf[0].item())
        if yolo_conf < min_yolo_conf:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x1i, y1i, x2i, y2i = map(int, (x1, y1, x2, y2))

        # Crop image for CLIP
        crop = img_bgr[max(0, y1i):max(0, y2i), max(0, x1i):max(0, x2i)]
        if crop.size == 0:
            continue

        cls_name, clip_score = classify_with_clip(crop)
        if cls_name is None:
            continue

        dets.append({
            "cls": cls_name,
            "bbox": (x1, y1, x2, y2),
            "score": clip_score,   # CLIP confidence (0..1)
        })

    return dets

# 2. Load poses, map points, and image list
def load_poses_and_times():
    T_all = np.load(POSES_NPY)          # (N, 4, 4), T_cw per frame
    t_all = np.load(POSE_TIMES_NPY)     # (N,), seconds
    print("Loaded poses:", T_all.shape)
    print("Loaded times:", t_all.shape)
    return T_all, t_all

def load_map_points():
    pts = np.load(ROOM_POINTS_NPY)      # (M, 3), world points
    print("Loaded map points:", pts.shape)
    return pts

def load_room1_image_list():
    """
    timestamps.txt format:
        <t_sec> <filename>
    """
    timestamps = []
    filenames = []
    with TS_FILE.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            t_str, fname = line.split()
            t = float(t_str)
            timestamps.append(t)
            filenames.append(fname)
    timestamps = np.array(timestamps)
    print("Loaded room1 image list:", len(filenames), "frames")
    return timestamps, filenames

# 3. Project map points into each frame and associate
def project_points(K, R_cw, t_cw, pts_w):
    """
    Project world points pts_w (M,3) into camera frame with pose T_cw.
    Returns:
        uv (M,2): pixel coords
        depth (M,): Z in camera frame
        valid_mask (M,): points in front of camera and inside image bounds
    """
    # X_c = R_cw @ X_w + t_cw
    X_c = pts_w @ R_cw.T + t_cw.reshape(1, 3)   # (M,3)

    z = X_c[:, 2]
    valid = z > 0.1                             # in front of camera

    # Project
    x = X_c[:, 0] / z
    y = X_c[:, 1] / z
    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]

    valid &= (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)

    uv = np.stack([u, v], axis=1)
    return uv, z, valid


def build_object_map():
    # Intrinsics matrix
    K = np.array([[FX, 0,  CX],
                  [0,  FY, CY],
                  [0,  0,  1]], dtype=np.float32)

    T_all, t_all = load_poses_and_times()
    map_pts = load_map_points()
    img_ts, img_files = load_room1_image_list()

    # For now, assume pose i roughly corresponds to image i
    N = min(len(T_all), len(img_files), MAX_FRAMES)
    print(f"Using first {N} frames for POC")

    object_points = defaultdict(list)  # object_name -> list of 3D points (world)

    for i in range(N):
        T_cw = T_all[i]
        R_cw = T_cw[:3, :3]
        t_cw = T_cw[:3, 3]

        img_path = IMG_DIR / img_files[i]
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[{i}] Failed to load image:", img_path)
            continue

        detections = run_detector_on_image(img, img_path)
        if not detections:
            if i % 200 == 0:
                print(f"[{i}] No detections")
            continue
        # --- VISUALIZATION ---
        if i % 10 == 0:
            print(f"[DEBUG] Saving CLIP+YOLO debug frame {i}")
            draw_debug_boxes(img, detections, i)

        # Project map points into this frame
        uv, depth, valid = project_points(K, R_cw, t_cw, map_pts)
        valid_idx = np.where(valid & (depth < MAX_DEPTH))[0]
        if valid_idx.size == 0:
            continue

        uv_valid = uv[valid_idx]
        pts_valid = map_pts[valid_idx]

        # For each detection, collect map points whose projections lie in the bbox
        for det in detections:
            cls = det["cls"]
            (u1, v1, u2, v2) = det["bbox"]
            score = det["score"]
            if score < MIN_SCORE:
                continue

            in_box = (
                (uv_valid[:, 0] >= u1) & (uv_valid[:, 0] <= u2) &
                (uv_valid[:, 1] >= v1) & (uv_valid[:, 1] <= v2)
            )
            if not np.any(in_box):
                continue

            pts_obj = pts_valid[in_box]
            if pts_obj.shape[0] > 50:
                idx = np.random.choice(pts_obj.shape[0], 50, replace=False)
                pts_obj = pts_obj[idx]

            object_points[cls].append(pts_obj)

        if i % 100 == 0:
            print(f"[{i}] Processed frame, current object classes: {list(object_points.keys())}")

    # Merge per-frame point sets into a global object map
    object_map = {}
    for cls, list_of_arrays in object_points.items():
        if not list_of_arrays:
            continue
        all_pts = np.vstack(list_of_arrays)  # (K, 3)
        center = all_pts.mean(axis=0)
        object_map[cls] = {
            "center": center,
            "num_points": all_pts.shape[0],
        }

    print("\n===== OBJECT MAP =====")
    for cls, info in object_map.items():
        c = info["center"]
        print(f"{cls}: center = {c}, num_points = {info['num_points']}")

    # Save to disk
    np.save(OBJECT_MAP_NPY, object_map, allow_pickle=True)
    print("Saved object map to", OBJECT_MAP_NPY)


if __name__ == "__main__":
    build_object_map()
