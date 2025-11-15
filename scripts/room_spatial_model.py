from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, List, Tuple

import numpy as np


@dataclass
class ObjectInfo:
    name: str
    center: np.ndarray  # (3,)
    num_points: int     # how many 3D points supported this estimate


class RoomSpatialModel:
    """
    High-level spatial model for a scanned room.

    Responsibilities:
      - Load static geometry (point cloud) + object map from disk.
      - Track current camera pose in world coordinates.
      - Answer queries like:
          * where_am_i()
          * where_is("fridge")
          * distance_to("fridge")
          * list_objects()
          * nearest_object()
          * path_to("fridge")  (currently straight-line stub)
    """
    def __init__(
        self,
        room_points_path: str,
        object_map_path: str,
    ) -> None:
        # Load geometry
        self.room_points = np.load(room_points_path)  # (N, 3)
        if self.room_points.ndim != 2 or self.room_points.shape[1] != 3:
            raise ValueError(f"room_points must be (N,3), got {self.room_points.shape}")

        # Load object map dict saved via np.save(..., allow_pickle=True)
        raw = np.load(object_map_path, allow_pickle=True)
        if isinstance(raw, np.lib.npyio.NpzFile):
            raw = dict(raw.items())
        if isinstance(raw, np.ndarray) and raw.dtype == object:
            # np.save of a dict often comes back as 0-d array with a dict inside
            raw = raw.item()

        if not isinstance(raw, dict):
            raise ValueError("object_map file did not contain a dict")

        self.objects: Dict[str, ObjectInfo] = {}
        for name, info in raw.items():
            center = np.asarray(info["center"], dtype=float).reshape(3)
            num_points = int(info.get("num_points", 0))
            self.objects[name] = ObjectInfo(name=name, center=center, num_points=num_points)

        # Current camera pose (world coords)
        self._cam_center: Optional[np.ndarray] = None  # shape (3,)
        self._cam_Rcw: Optional[np.ndarray] = None     # shape (3,3); original R_cw if you want orientation

    # ------------------------------------------------------------------
    # Pose handling
    # ------------------------------------------------------------------
    @staticmethod
    def camera_center_from_Tcw(T_cw: np.ndarray) -> np.ndarray:
        """
        Convert T_cw (camera-from-world) to camera center in world coordinates:

            T_cw = [ R_cw  t_cw ]
                   [ 0      1   ]

        Camera center C_w = -R_cw^T * t_cw.
        """
        if T_cw.shape != (4, 4):
            raise ValueError(f"T_cw must be 4x4, got {T_cw.shape}")
        R_cw = T_cw[:3, :3]
        t_cw = T_cw[:3, 3]
        C_w = -R_cw.T @ t_cw
        return C_w

    def set_camera_pose_Tcw(self, T_cw: np.ndarray) -> None:
        """
        Update current camera pose from a 4x4 T_cw matrix.
        """
        C_w = self.camera_center_from_Tcw(T_cw)
        self._cam_center = C_w
        self._cam_Rcw = T_cw[:3, :3].copy()

    def set_camera_center(self, C_w: np.ndarray) -> None:
        """
        Directly set camera center in world coordinates (if already computed).
        """
        C_w = np.asarray(C_w, dtype=float).reshape(3)
        self._cam_center = C_w

    # ------------------------------------------------------------------
    # Basic queries
    # ------------------------------------------------------------------
    def where_am_i(self) -> Optional[np.ndarray]:
        """
        Returns the current camera center C_w (3,) in world coordinates,
        or None if not set yet.
        """
        return None if self._cam_center is None else self._cam_center.copy()

    def list_objects(self) -> List[str]:
        """
        Return a list of all known object class names.
        """
        return sorted(self.objects.keys())

    def where_is(self, name: str) -> Optional[np.ndarray]:
        """
        Returns the 3D position of the named object (center, shape (3,)),
        or None if not found.
        """
        info = self.objects.get(name)
        if info is None:
            return None
        return info.center.copy()

    def distance_to(self, name: str) -> Optional[float]:
        """
        Returns Euclidean distance from current camera to the object center.
        Returns None if pose or object are unavailable.
        """
        if self._cam_center is None:
            return None
        center = self.where_is(name)
        if center is None:
            return None
        d = float(np.linalg.norm(self._cam_center - center))
        return d

    def nearest_object(self, class_filter: Optional[List[str]] = None) -> Optional[Tuple[str, float]]:
        """
        Returns (object_name, distance) of the nearest object to the current camera,
        optionally restricted to a subset of object classes.

        Returns None if pose not set or no matching objects.
        """
        if self._cam_center is None:
            return None

        best_name = None
        best_dist = None

        allowed = set(class_filter) if class_filter is not None else None

        for name, info in self.objects.items():
            if allowed is not None and name not in allowed:
                continue
            d = float(np.linalg.norm(self._cam_center - info.center))
            if best_dist is None or d < best_dist:
                best_dist = d
                best_name = name

        if best_name is None:
            return None
        return best_name, best_dist

    # ------------------------------------------------------------------
    # Path planning (stub)
    # ------------------------------------------------------------------
    def path_to(self, name: str, num_waypoints: int = 10) -> Optional[np.ndarray]:
        """
        Very simple 'path': straight-line interpolation from current camera to the object center.
        This is a placeholder; later you can replace it with A* on an occupancy grid or navmesh.

        Returns:
            (num_waypoints, 3) array of waypoints in world coords,
            or None if pose/object missing.
        """
        if self._cam_center is None:
            return None
        target = self.where_is(name)
        if target is None:
            return None

        # Linear interpolation between cam center and target
        t_vals = np.linspace(0.0, 1.0, num_waypoints)
        waypoints = (1.0 - t_vals[:, None]) * self._cam_center[None, :] + t_vals[:, None] * target[None, :]
        return waypoints

    # ------------------------------------------------------------------
    # Convenience: high-level verbal summaries (for debug / UI)
    # ------------------------------------------------------------------
    def describe_pose(self) -> str:
        """
        Simple human-readable summary of current pose vs objects.
        """
        if self._cam_center is None:
            return "Camera pose is not set."

        parts = [f"Camera at {self._cam_center.round(3).tolist()} in world coords."]
        if not self.objects:
            parts.append("No objects are loaded.")
            return " ".join(parts)

        # Report nearest object
        nearest = self.nearest_object()
        if nearest is not None:
            name, dist = nearest
            parts.append(f"Nearest object: '{name}' at distance {dist:.2f} m.")
        else:
            parts.append("No objects in range.")
        return " ".join(parts)
