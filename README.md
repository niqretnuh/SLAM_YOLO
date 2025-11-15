# SLAM_YOLO: ORB-SLAM3 + YOLO + 3D Object Mapping

This repository provides a minimal end-to-end pipeline for running **ORB-SLAM3 inside Docker**, extracting a **3D static map**, and performing **YOLO-based object detection + 3D association** to build a lightweight object-level spatial model.

The workflow is designed for simple room-scale real-world videos such as:

```
data/room1/raw.mp4
```

---

# Repository Structure

```
SLAM_YOLO/
  README.md

  docker/
    run_orbslam.sh            # runs ORB-SLAM3 docker container
    slamSettings_room1.yaml   # camera intrinsics + ORB-SLAM3 settings

  data/
    room1/
      raw.mp4                 # your recorded video (not included)
      images/                 # extracted frames
      timestamps.txt          # one timestamp (seconds) per frame
      poses_Tcw.npy           # SLAM poses (N, 4, 4)
      pose_times.npy          # pose timestamps (N,)
      map_points.npy          # raw SLAM map points (M, 3)
      static_map.ply          # fused static map (PLY)
      object_map.npy          # dict: object name → (center, num_points)

  scripts/
    feed_room1.py             # feeds frames → SLAM container
    dump_map_points.py        # dump SLAM map points to .npy
    build_static_map.py       # generate static_map.ply
    build_object_map.py       # YOLO + 3D spatial association
    room_model.py             # DEPRECATED: old spatial model class

  config/
    room1_config.py           # paths + camera intrinsics for room1
```

---

# Workflow Overview

The full pipeline looks like this:

```
raw video → frames → timestamps → SLAM (Docker) → map points
                                                → poses
         YOLO detections → 3D point map → object map
```

Below is the step-by-step workflow.

---

# Record & Prepare Video

Recording is manual. Save your video at:

```
data/room1/raw.mp4
```

---

# Extract Frames + Timestamps

```bash
mkdir -p data/room1/images

# Extract frames at 10 FPS
ffmpeg -i data/room1/raw.mp4 -vf fps=10 data/room1/images/frame_%06d.png

# Generate timestamps.txt aligned to the frames
python scripts/make_timestamps_room1.py
```

This produces:

- `data/room1/images/frame_000001.png`, …
- `data/room1/timestamps.txt`

---

# Configure ORB-SLAM3

Check your camera intrinsics and paths in:

```
docker/slamSettings_room1.yaml
```

Run ORB-SLAM3:

```bash
docker/run_orbslam.sh
```

This starts a container named:

```
orbslam_room1
```

---

# Run SLAM & Recover 3D Structure

In a separate terminal:

```bash
python scripts/feed_room1.py
```

This streams each frame and timestamp to the SLAM container.

Outputs (saved in `data/room1`):

- `poses_Tcw.npy`
- `pose_times.npy`
- `map_points.npy`

---

# Build Static 3D Map & Object Map

```bash
python scripts/dump_map_points.py
python scripts/build_static_map.py
python scripts/build_object_map.py
```

Outputs:

- **`static_map.ply`** — visualizable in MeshLab or Open3D  
- **`object_map.npy`** — dictionary containing:  
  ```
  {
    "chair": {center: [x,y,z], num_points: 248},
    "bed":   {center: [...],   num_points: ...},
    ...
  }
  ```

---

# Docker Example

### Terminal A — Start ORB-SLAM3

```bash
docker/run_orbslam.sh
```

### Terminal B — Inside container: start Redis + SLAM connector

```bash
docker exec -it orbslam_room1 /bin/bash
redis-server --daemonize yes
cd /dockerMount/scripts
python3 redisConnectOrbSlam.py
```

### Terminal C — Feed frames + build maps

```bash
cd /dockerMount/scripts
python3 feed_room1.py
python3 dump_map_points.py
python3 build_static_map.py
```

### Back on host — Object mapping

```bash
python scripts/build_object_map.py
```

(Deprecated utilities:  
`room_spatial_model.py`, `test_room_model_room1.py`, `visualize_object_map.py`.)

---

# Managing Containers

Stop container:

```bash
docker stop orbslam_room1
```

Remove container:

```bash
docker rm orbslam_room1
```

Force-remove:

```bash
docker rm -f orbslam_room1
```