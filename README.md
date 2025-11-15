Repository structure:
SLAM_YOLO/
  README.md

  docker/
    run_orbslam.sh        # wraps the orbpy docker run command
    slamSettings_room1.yaml

  data/
    room1/
      images/             # extracted frames from your real-world video
      timestamps.txt      # one timestamp per image (seconds)
      poses_Tcw.npy       # SLAM poses (N, 4, 4)
      pose_times.npy      # pose timestamps (N,)
      map_points.npy      # (M, 3)
      static_map.ply      # PLY point cloud for visualization
      object_map.npy      # dict of objects (name -> center, num_points)

  scripts/
    feed_room1.py         # host-side or container-side feeder for room1
    dump_map_points.py    # dataset-agnostic map points
    build_static_map.py   # PLY writer
    build_object_map.py   # detection + 3D association
    room_model.py         # RoomSpatialModel class, DEPRECATED

  config/
    room1_config.py       # paths + camera intrinsics for room1

Workflow
- Record a video, e.g. data/room1/raw.mp4
- Extract frames and timesteps
    Run:
    mkdir -p data/room1/images
    ffmpeg -i data/room1/raw.mp4 -vf fps=10 data/room1/images/frame_%06d.png
    python scripts/make_timestamps_room1.py
- Set up SLAM
    Need: camera calibration, in docker/slamSettings_room1.yaml
    Run: docker/run_orbslam.sh
- Recover 3D point cloud with SLAM
    Run: feed_room1.py
- YOLO and spatial model
    Run:
    dump_map_points.py
    build_static_map.py
    build_object_map.py

Example with Docker:
Mounting (both containers):
    docker/run_orbslam.sh
Container1:
    redis-server --daemonize yes
    cd /dockerMount/scripts
    python3 redisConnectOrbSlam.py
Container2:
    sudo docker exec -it orbslam_room1 /bin/bash
    cd /dockerMount/scripts
    python3 feed_room1.py
    python3 dump_map_points.py
    python3 build_static_map.py
Then, run the rest outside of Docker
    python build_object_map.py
    (deprecated) room_spatial_model.py, test_room_model_room1.py, visualize_object_map.py

