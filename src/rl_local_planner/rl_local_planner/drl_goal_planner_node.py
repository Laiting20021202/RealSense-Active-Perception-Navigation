import heapq
import json
import math
import os
import tarfile
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from ament_index_python.packages import get_package_share_directory
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA, Float32MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - torch is optional at runtime.
    torch = None
    nn = None
    F = None


Cell = Tuple[int, int]


@dataclass
class BoxObstacle:
    x: float
    y: float
    yaw: float
    sx: float
    sy: float


@dataclass
class CylinderObstacle:
    x: float
    y: float
    radius: float


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def parse_pose(text: Optional[str]) -> Tuple[float, float, float, float, float, float]:
    values = [float(v) for v in (text or "").split()]
    while len(values) < 6:
        values.append(0.0)
    return tuple(values[:6])


class TD3Actor(nn.Module):
    """Actor architecture matching DRL_robot_navigation_ros2 td3 model."""

    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.layer_1 = nn.Linear(state_dim, 800)
        self.layer_2 = nn.Linear(800, 600)
        self.layer_3 = nn.Linear(600, action_dim)

    def forward(self, state):
        state = F.relu(self.layer_1(state))
        state = F.relu(self.layer_2(state))
        return torch.tanh(self.layer_3(state))


class RTD3LSTMActor(nn.Module):
    """Recurrent TD3 actor (feature -> LSTM -> MLP head -> tanh action)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        feature_dim: int = 256,
        lstm_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.feature = nn.Linear(state_dim, feature_dim)
        self.lstm = nn.LSTM(feature_dim, lstm_hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, seq_state):
        # seq_state: [B, T, state_dim]
        x = F.relu(self.feature(seq_state))
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        return torch.tanh(self.head(x))


class DRLGoalPlannerNode(Node):
    """DRL-style goal navigation using odom, RealSense-derived LaserScan, and a known Gazebo world map.

    This follows the practical shape of DRL_robot_navigation_ros2:
    scan sectors + relative goal state -> velocity action.  For reliability when
    clicking RViz goal poses in the house world, this node also builds a static
    A* planning grid directly from the Gazebo SDF boxes/cylinders and then uses
    a local scan-based controller to track that path through /rl_cmd_vel.
    """

    def __init__(self) -> None:
        super().__init__("drl_goal_planner_node")

        self.declare_parameter("world_file", "")
        self.declare_parameter("goal_topic", "/goal_pose")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("use_localization_pose", False)
        self.declare_parameter("localization_pose_topic", "/amcl_pose")
        self.declare_parameter("localization_pose_timeout", 1.0)
        self.declare_parameter("fallback_to_odom", True)
        self.declare_parameter("scan_topic", "/depth_scan")
        self.declare_parameter("cmd_topic", "/rl_cmd_vel")
        self.declare_parameter("map_topic", "/map")
        self.declare_parameter("planning_map_source", "world")
        self.declare_parameter("planning_map_topic", "/map")
        self.declare_parameter("planning_map_occupied_threshold", 50)
        self.declare_parameter("planning_map_unknown_is_occupied", True)
        self.declare_parameter("publish_planner_map", True)
        self.declare_parameter("planning_map_timeout", 2.0)
        self.declare_parameter("use_global_planner", True)
        self.declare_parameter("path_topic", "/global_plan")
        self.declare_parameter("local_path_topic", "/td3_local_path")
        self.declare_parameter("marker_topic", "/drl_goal_markers")
        self.declare_parameter("local_marker_topic", "/td3_local_markers")
        self.declare_parameter("realtime_scan_marker_topic", "/realtime_scan_markers")
        self.declare_parameter("policy_state_topic", "/rl_policy_state")
        self.declare_parameter("td3_status_topic", "/td3_status")
        self.declare_parameter("map_frame", "odom")
        self.declare_parameter("resolution", 0.10)
        self.declare_parameter("map_margin", 2.0)
        self.declare_parameter("robot_radius", 0.28)
        self.declare_parameter("inflation_radius", 0.38)
        self.declare_parameter("clearance_cost_radius", 1.20)
        self.declare_parameter("clearance_cost_weight", 2.50)
        self.declare_parameter("clearance_cost_power", 2.0)
        self.declare_parameter("sector_count", 20)
        self.declare_parameter("scan_max_range", 5.0)
        self.declare_parameter("scan_timeout", 0.5)
        self.declare_parameter("control_rate", 10.0)
        self.declare_parameter("goal_tolerance", 0.35)
        self.declare_parameter("lookahead_distance", 0.75)
        self.declare_parameter("max_linear_velocity", 0.35)
        self.declare_parameter("min_linear_velocity", 0.04)
        self.declare_parameter("max_angular_velocity", 1.0)
        self.declare_parameter("heading_gain", 1.8)
        self.declare_parameter("stop_distance", 0.35)
        self.declare_parameter("warning_distance", 0.85)
        self.declare_parameter("rotate_in_place_angle", 0.95)
        self.declare_parameter("replan_period", 1.5)
        self.declare_parameter("path_publish_period", 0.5)
        self.declare_parameter("local_planner_mode", "td3_torch")
        self.declare_parameter(
            "td3_actor_path",
            "models/td3_velodyne_actor.pth",
        )
        self.declare_parameter("td3_model_device", "cpu")
        self.declare_parameter("td3_state_scan_cap", 10.0)
        self.declare_parameter("td3_goal_distance_scale", 10.0)
        self.declare_parameter("td3_use_path_subgoal", True)
        self.declare_parameter("td3_heading_blend", 0.25)
        self.declare_parameter("td3_linear_floor", 0.08)
        self.declare_parameter("scan_edge_padding_rad", 0.03)
        self.declare_parameter("scan_marker_stride", 2)
        self.declare_parameter("local_path_max_points", 140)

        self.world_file = str(self.get_parameter("world_file").value)
        self.map_frame = str(self.get_parameter("map_frame").value)
        self.resolution = float(self.get_parameter("resolution").value)
        self.map_margin = float(self.get_parameter("map_margin").value)
        self.robot_radius = float(self.get_parameter("robot_radius").value)
        self.inflation_radius = float(self.get_parameter("inflation_radius").value)
        self.clearance_cost_radius = float(self.get_parameter("clearance_cost_radius").value)
        self.clearance_cost_weight = float(self.get_parameter("clearance_cost_weight").value)
        self.clearance_cost_power = float(self.get_parameter("clearance_cost_power").value)
        self.sector_count = int(self.get_parameter("sector_count").value)
        self.scan_max_range = float(self.get_parameter("scan_max_range").value)
        self.scan_timeout = float(self.get_parameter("scan_timeout").value)
        self.planning_map_source = str(self.get_parameter("planning_map_source").value).lower()
        self.planning_map_topic = str(self.get_parameter("planning_map_topic").value)
        self.planning_map_occupied_threshold = int(
            self.get_parameter("planning_map_occupied_threshold").value
        )
        self.planning_map_unknown_is_occupied = bool(
            self.get_parameter("planning_map_unknown_is_occupied").value
        )
        self.publish_planner_map = bool(self.get_parameter("publish_planner_map").value)
        self.planning_map_timeout = float(self.get_parameter("planning_map_timeout").value)
        self.use_global_planner = bool(self.get_parameter("use_global_planner").value)
        self.goal_tolerance = float(self.get_parameter("goal_tolerance").value)
        self.lookahead_distance = float(self.get_parameter("lookahead_distance").value)
        self.max_linear_velocity = float(self.get_parameter("max_linear_velocity").value)
        self.min_linear_velocity = float(self.get_parameter("min_linear_velocity").value)
        self.max_angular_velocity = float(self.get_parameter("max_angular_velocity").value)
        self.heading_gain = float(self.get_parameter("heading_gain").value)
        self.stop_distance = float(self.get_parameter("stop_distance").value)
        self.warning_distance = float(self.get_parameter("warning_distance").value)
        self.rotate_in_place_angle = float(self.get_parameter("rotate_in_place_angle").value)
        self.replan_period = float(self.get_parameter("replan_period").value)
        self.path_publish_period = float(self.get_parameter("path_publish_period").value)
        self.local_planner_mode = str(self.get_parameter("local_planner_mode").value).lower()
        self.td3_actor_path = self.resolve_td3_actor_path(
            str(self.get_parameter("td3_actor_path").value)
        )
        self.td3_model_device = str(self.get_parameter("td3_model_device").value)
        self.td3_state_scan_cap = float(self.get_parameter("td3_state_scan_cap").value)
        self.td3_goal_distance_scale = float(self.get_parameter("td3_goal_distance_scale").value)
        self.td3_use_path_subgoal = bool(self.get_parameter("td3_use_path_subgoal").value)
        self.td3_heading_blend = float(self.get_parameter("td3_heading_blend").value)
        self.td3_linear_floor = float(self.get_parameter("td3_linear_floor").value)
        self.scan_edge_padding_rad = float(self.get_parameter("scan_edge_padding_rad").value)
        self.scan_marker_stride = max(1, int(self.get_parameter("scan_marker_stride").value))
        self.local_path_max_points = max(10, int(self.get_parameter("local_path_max_points").value))
        self.use_localization_pose = bool(self.get_parameter("use_localization_pose").value)
        self.localization_pose_timeout = float(self.get_parameter("localization_pose_timeout").value)
        self.fallback_to_odom = bool(self.get_parameter("fallback_to_odom").value)

        self.external_map_ready = False
        self.last_map_update_time = -1e9
        self.last_planning_map_signature = None
        if self.planning_map_source == "topic":
            self.obstacles = []
            self.origin_x, self.origin_y, self.width, self.height = (-20.0, -20.0, 400, 400)
            self.occupied = np.zeros((self.height, self.width), dtype=bool)
            self.inflated = self.inflate_obstacles(self.occupied, self.inflation_radius)
            self.clearance_cost = self.compute_clearance_cost(self.occupied)
            self.map_data = np.full((self.height, self.width), -1, dtype=np.int8)
        else:
            self.obstacles = self.load_world_obstacles(self.world_file)
            self.origin_x, self.origin_y, self.width, self.height = self.compute_map_bounds()
            self.occupied = self.rasterize_obstacles()
            self.inflated = self.inflate_obstacles(self.occupied, self.inflation_radius)
            self.clearance_cost = self.compute_clearance_cost(self.occupied)
            self.map_data = np.where(self.occupied, 100, 0).astype(np.int8)

        self.odom_pose: Optional[Tuple[float, float, float]] = None
        self.goal: Optional[PoseStamped] = None
        self.goal_reached = False
        self.path_cells: List[Cell] = []
        self.path_world: List[Tuple[float, float]] = []
        self.latest_scan: Optional[LaserScan] = None
        self.latest_scan_time = -1e9
        self.localization_pose: Optional[Tuple[float, float, float]] = None
        self.localization_pose_time = -1e9
        self.previous_cmd = Twist()
        self.last_td3_state: Optional[np.ndarray] = None
        self.last_plan_time = -1e9
        self.last_path_publish_time = -1e9
        self.td3_actor = None
        self.td3_device = None
        self.local_path_world: List[Tuple[float, float]] = []
        self.last_td3_action: Tuple[float, float] = (0.0, 0.0)
        self.last_status_publish_time = -1e9
        self.last_goal_log_time = -1e9
        self.active_pose_source = "none"
        self.policy_kind = "none"
        self.policy_state_dim = self.sector_count + 4
        self.policy_sector_count = self.sector_count
        self.rtd3_seq_len = 1
        self.rtd3_state_buffer = deque(maxlen=1)
        self.loaded_model_path = self.td3_actor_path

        self.cmd_pub = self.create_publisher(Twist, str(self.get_parameter("cmd_topic").value), 10)
        self.map_pub = self.create_publisher(OccupancyGrid, str(self.get_parameter("map_topic").value), 1)
        self.path_pub = self.create_publisher(Path, str(self.get_parameter("path_topic").value), 10)
        self.local_path_pub = self.create_publisher(
            Path, str(self.get_parameter("local_path_topic").value), 10
        )
        self.marker_pub = self.create_publisher(MarkerArray, str(self.get_parameter("marker_topic").value), 10)
        self.local_marker_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter("local_marker_topic").value), 10
        )
        self.realtime_marker_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter("realtime_scan_marker_topic").value), 10
        )
        self.policy_state_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("policy_state_topic").value), 10
        )
        self.td3_status_pub = self.create_publisher(
            String, str(self.get_parameter("td3_status_topic").value), 10
        )

        self.create_subscription(PoseStamped, str(self.get_parameter("goal_topic").value), self.goal_callback, 10)
        self.create_subscription(Odometry, str(self.get_parameter("odom_topic").value), self.odom_callback, 20)
        self.create_subscription(
            PoseWithCovarianceStamped,
            str(self.get_parameter("localization_pose_topic").value),
            self.localization_pose_callback,
            20,
        )
        self.create_subscription(LaserScan, str(self.get_parameter("scan_topic").value), self.scan_callback, 20)
        if self.planning_map_source == "topic":
            self.create_subscription(OccupancyGrid, self.planning_map_topic, self.planning_map_callback, 5)

        self.create_timer(1.0, self.publish_map)
        rate = float(self.get_parameter("control_rate").value)
        self.create_timer(1.0 / max(rate, 1e-3), self.control_callback)
        self.load_td3_actor()

        if self.planning_map_source == "topic":
            self.get_logger().info(
                "DRL-style goal planner ready: "
                f"planning_map_source=topic ('{self.planning_map_topic}'), "
                f"local_mode={self.local_planner_mode}, use_global_planner={self.use_global_planner}"
            )
        else:
            self.get_logger().info(
                "DRL-style goal planner ready: "
                f"world='{os.path.basename(self.world_file)}', map={self.width}x{self.height}, "
                f"obstacles={len(self.obstacles)}, local_mode={self.local_planner_mode}, "
                f"use_global_planner={self.use_global_planner}"
            )
        if self.use_localization_pose:
            self.get_logger().info(
                "Localization correction enabled: using /amcl_pose for robot pose "
                f"(timeout={self.localization_pose_timeout:.2f}s, fallback_to_odom={self.fallback_to_odom})."
            )
            if self.map_frame != "map":
                self.get_logger().warn(
                    "use_localization_pose=true but map_frame is not 'map'. "
                    "For AMCL-based correction, set map_frame='map'."
                )

    def resolve_td3_actor_path(self, configured_path: str) -> str:
        path = configured_path.strip()
        if not path:
            return path
        if os.path.isabs(path):
            return path
        if os.path.exists(path):
            return os.path.abspath(path)
        share_dir = get_package_share_directory("rl_local_planner")
        candidate = os.path.join(share_dir, path)
        if os.path.exists(candidate):
            return candidate
        return path

    def resolve_actor_file_and_metadata(self, configured_path: str) -> Tuple[str, Dict[str, object]]:
        """Resolve actor source from .pth file or packaged .tar.gz checkpoint bundle."""
        path = configured_path
        metadata: Dict[str, object] = {}
        if path.endswith(".tar.gz"):
            cache_root = os.path.join(os.path.expanduser("~"), ".ros", "hybrid_rl_model_cache")
            archive_name = os.path.basename(path)[:-7]  # drop .tar.gz
            extract_dir = os.path.join(cache_root, archive_name)
            root_dir = os.path.join(extract_dir, archive_name)
            os.makedirs(cache_root, exist_ok=True)
            actor_candidate = os.path.join(root_dir, "current_checkpoint", "actor.pth")
            if not os.path.exists(actor_candidate):
                with tarfile.open(path, "r:gz") as tf:
                    tf.extractall(extract_dir)
            actor_candidate = os.path.join(root_dir, "current_checkpoint", "actor.pth")
            if not os.path.exists(actor_candidate):
                actor_candidate = os.path.join(root_dir, "saved_best_from_training", "actor.pth")
            if not os.path.exists(actor_candidate):
                raise FileNotFoundError(
                    f"Cannot find actor.pth inside archive '{path}'. "
                    "Expected current_checkpoint/actor.pth or saved_best_from_training/actor.pth."
                )
            meta_paths = [
                os.path.join(root_dir, "saved_best_from_training", "metadata.json"),
                os.path.join(root_dir, "metrics_summary.json"),
            ]
            for meta_path in meta_paths:
                if os.path.exists(meta_path):
                    try:
                        with open(meta_path, "r", encoding="utf-8") as handle:
                            metadata.update(json.load(handle))
                    except Exception:
                        pass
            self.get_logger().info(f"Using actor from archive: {actor_candidate}")
            return actor_candidate, metadata
        return path, metadata

    def load_world_obstacles(self, world_file: str) -> List[object]:
        if not world_file or not os.path.exists(world_file):
            self.get_logger().warn(f"world_file is missing or not found: '{world_file}'")
            return []

        root = ET.parse(world_file).getroot()
        obstacles: List[object] = []
        for model in root.findall(".//model"):
            model_name = model.get("name", "").lower()
            if model_name in {"ground_plane", "sun"} or model_name.startswith("ped_box_"):
                continue
            mx, my, _, _, _, myaw = parse_pose(model.findtext("pose"))
            for collision in model.findall(".//collision"):
                cx, cy, _, _, _, cyaw = parse_pose(collision.findtext("pose"))
                pose_x = mx + math.cos(myaw) * cx - math.sin(myaw) * cy
                pose_y = my + math.sin(myaw) * cx + math.cos(myaw) * cy
                pose_yaw = myaw + cyaw
                box = collision.find(".//box/size")
                if box is not None and box.text:
                    sx, sy, _ = [float(v) for v in box.text.split()[:3]]
                    obstacles.append(BoxObstacle(pose_x, pose_y, pose_yaw, sx, sy))
                    continue
                cylinder = collision.find(".//cylinder/radius")
                if cylinder is not None and cylinder.text:
                    obstacles.append(CylinderObstacle(pose_x, pose_y, float(cylinder.text)))
        return obstacles

    def compute_map_bounds(self) -> Tuple[float, float, int, int]:
        if not self.obstacles:
            return -20.0, -20.0, 400, 400

        min_x, min_y = float("inf"), float("inf")
        max_x, max_y = -float("inf"), -float("inf")
        for obstacle in self.obstacles:
            if isinstance(obstacle, BoxObstacle):
                half_diag = 0.5 * math.hypot(obstacle.sx, obstacle.sy)
                min_x = min(min_x, obstacle.x - half_diag)
                max_x = max(max_x, obstacle.x + half_diag)
                min_y = min(min_y, obstacle.y - half_diag)
                max_y = max(max_y, obstacle.y + half_diag)
            else:
                min_x = min(min_x, obstacle.x - obstacle.radius)
                max_x = max(max_x, obstacle.x + obstacle.radius)
                min_y = min(min_y, obstacle.y - obstacle.radius)
                max_y = max(max_y, obstacle.y + obstacle.radius)

        origin_x = math.floor((min_x - self.map_margin) / self.resolution) * self.resolution
        origin_y = math.floor((min_y - self.map_margin) / self.resolution) * self.resolution
        width = int(math.ceil((max_x + self.map_margin - origin_x) / self.resolution))
        height = int(math.ceil((max_y + self.map_margin - origin_y) / self.resolution))
        return origin_x, origin_y, width, height

    def rasterize_obstacles(self) -> np.ndarray:
        occupied = np.zeros((self.height, self.width), dtype=bool)
        for obstacle in self.obstacles:
            if isinstance(obstacle, BoxObstacle):
                self.rasterize_box(occupied, obstacle)
            else:
                self.rasterize_cylinder(occupied, obstacle)
        return occupied

    def rasterize_box(self, grid: np.ndarray, box: BoxObstacle) -> None:
        half_x = box.sx * 0.5
        half_y = box.sy * 0.5
        radius = math.hypot(half_x, half_y)
        min_cell = self.world_to_map_raw(box.x - radius, box.y - radius)
        max_cell = self.world_to_map_raw(box.x + radius, box.y + radius)
        if min_cell is None or max_cell is None:
            return
        cos_yaw = math.cos(-box.yaw)
        sin_yaw = math.sin(-box.yaw)
        for my in range(max(0, min_cell[1]), min(self.height, max_cell[1] + 1)):
            for mx in range(max(0, min_cell[0]), min(self.width, max_cell[0] + 1)):
                wx, wy = self.map_to_world(mx, my)
                dx = wx - box.x
                dy = wy - box.y
                lx = cos_yaw * dx - sin_yaw * dy
                ly = sin_yaw * dx + cos_yaw * dy
                if abs(lx) <= half_x and abs(ly) <= half_y:
                    grid[my, mx] = True

    def rasterize_cylinder(self, grid: np.ndarray, cylinder: CylinderObstacle) -> None:
        radius_cells = int(math.ceil(cylinder.radius / self.resolution))
        center = self.world_to_map(cylinder.x, cylinder.y)
        if center is None:
            return
        cx, cy = center
        for my in range(cy - radius_cells, cy + radius_cells + 1):
            for mx in range(cx - radius_cells, cx + radius_cells + 1):
                if not self.in_bounds(mx, my):
                    continue
                wx, wy = self.map_to_world(mx, my)
                if math.hypot(wx - cylinder.x, wy - cylinder.y) <= cylinder.radius:
                    grid[my, mx] = True

    def inflate_obstacles(self, occupied: np.ndarray, radius: float) -> np.ndarray:
        # `radius` is already the total keep-out margin. Do not add robot_radius again,
        # otherwise narrow doorways in the house world are fully closed.
        cells = max(0, int(math.ceil(radius / max(self.resolution, 1e-6))))
        inflated = occupied.copy()
        if cells <= 0:
            return inflated
        offsets = [
            (dx, dy)
            for dy in range(-cells, cells + 1)
            for dx in range(-cells, cells + 1)
            if dx * dx + dy * dy <= cells * cells
        ]
        ys, xs = np.nonzero(occupied)
        for dx, dy in offsets:
            src_x0 = max(0, -dx)
            src_x1 = min(self.width, self.width - dx)
            src_y0 = max(0, -dy)
            src_y1 = min(self.height, self.height - dy)
            dst_x0 = max(0, dx)
            dst_x1 = min(self.width, self.width + dx)
            dst_y0 = max(0, dy)
            dst_y1 = min(self.height, self.height + dy)
            inflated[dst_y0:dst_y1, dst_x0:dst_x1] |= occupied[src_y0:src_y1, src_x0:src_x1]
        return inflated

    def compute_clearance_cost(self, occupied: np.ndarray) -> np.ndarray:
        """Penalty field that makes A* prefer the center of open space.

        The hard `inflated` grid prevents collisions.  This softer field keeps
        valid cells near obstacles traversable, but more expensive, so the
        global path does not hug walls or recognizable objects when a wider
        route is available.
        """

        radius = max(0.0, self.clearance_cost_radius)
        cells = int(math.ceil(radius / max(self.resolution, 1e-6)))
        cost = np.zeros(occupied.shape, dtype=np.float32)
        if cells <= 0 or not np.any(occupied):
            return cost

        offsets = []
        for dy in range(-cells, cells + 1):
            for dx in range(-cells, cells + 1):
                distance = math.hypot(dx, dy) * self.resolution
                if distance > radius:
                    continue
                normalized = 1.0 - distance / max(radius, 1e-6)
                penalty = normalized ** max(self.clearance_cost_power, 0.1)
                offsets.append((dx, dy, penalty))

        for dx, dy, penalty in offsets:
            src_x0 = max(0, -dx)
            src_x1 = min(self.width, self.width - dx)
            src_y0 = max(0, -dy)
            src_y1 = min(self.height, self.height - dy)
            dst_x0 = max(0, dx)
            dst_x1 = min(self.width, self.width + dx)
            dst_y0 = max(0, dy)
            dst_y1 = min(self.height, self.height + dy)
            if src_x1 <= src_x0 or src_y1 <= src_y0:
                continue
            near_obstacle = occupied[src_y0:src_y1, src_x0:src_x1]
            if np.any(near_obstacle):
                target = cost[dst_y0:dst_y1, dst_x0:dst_x1]
                target[near_obstacle] = np.maximum(target[near_obstacle], penalty)

        cost[occupied] = 1.0
        return cost

    def load_td3_actor(self) -> None:
        if self.local_planner_mode != "td3_torch":
            return
        if torch is None or nn is None or F is None:
            self.get_logger().warn("PyTorch is unavailable; falling back to heuristic local planner.")
            self.local_planner_mode = "heuristic"
            return
        if not self.td3_actor_path or not os.path.exists(self.td3_actor_path):
            self.get_logger().warn(
                f"TD3 actor file not found: '{self.td3_actor_path}'. Falling back to heuristic local planner."
            )
            self.local_planner_mode = "heuristic"
            return
        try:
            actor_file, metadata = self.resolve_actor_file_and_metadata(self.td3_actor_path)
            if not os.path.exists(actor_file):
                raise FileNotFoundError(f"Resolved actor file not found: {actor_file}")
            self.td3_device = torch.device(self.td3_model_device)
            state_dict = torch.load(actor_file, map_location=self.td3_device)
            if not isinstance(state_dict, dict):
                raise TypeError(f"Unexpected actor object type: {type(state_dict)}")

            if any(str(k).startswith("lstm.") for k in state_dict.keys()):
                state_dim = int(state_dict["feature.weight"].shape[1])
                feature_dim = int(state_dict["feature.weight"].shape[0])
                lstm_hidden_dim = int(state_dict["lstm.weight_hh_l0"].shape[1])
                action_dim = int(state_dict["head.4.weight"].shape[0])
                actor = RTD3LSTMActor(
                    state_dim=state_dim,
                    action_dim=action_dim,
                    feature_dim=feature_dim,
                    lstm_hidden_dim=lstm_hidden_dim,
                ).to(self.td3_device)
                self.policy_kind = "rtd3_lstm"
                self.rtd3_seq_len = max(1, int(metadata.get("seq_len", 10)))
                self.rtd3_state_buffer = deque(maxlen=self.rtd3_seq_len)
            else:
                state_dim = int(state_dict["layer_1.weight"].shape[1])
                action_dim = int(state_dict["layer_3.weight"].shape[0])
                actor = TD3Actor(state_dim=state_dim, action_dim=action_dim).to(self.td3_device)
                self.policy_kind = "td3_mlp"
                self.rtd3_seq_len = 1
                self.rtd3_state_buffer = deque(maxlen=1)

            self.policy_state_dim = state_dim
            self.policy_sector_count = max(4, self.policy_state_dim - 4)
            if self.policy_sector_count != self.sector_count:
                self.get_logger().warn(
                    f"Policy expects {self.policy_sector_count} scan sectors (state_dim={self.policy_state_dim}), "
                    f"while config sector_count is {self.sector_count}. Using policy sector count for inference."
                )

            actor.load_state_dict(state_dict, strict=True)
            actor.eval()
            self.td3_actor = actor
            self.loaded_model_path = actor_file
            self.get_logger().info(
                f"Loaded {self.policy_kind} actor: {self.loaded_model_path} "
                f"(state_dim={self.policy_state_dim}, seq_len={self.rtd3_seq_len})"
            )
        except Exception as exc:
            self.get_logger().warn(
                f"Failed to load TD3 actor ({exc}); falling back to heuristic local planner."
            )
            self.td3_actor = None
            self.policy_kind = "none"
            self.local_planner_mode = "heuristic"

    def goal_callback(self, msg: PoseStamped) -> None:
        previous_goal = self.goal
        jump_distance = float("inf")
        if previous_goal is not None:
            jump_distance = math.hypot(
                msg.pose.position.x - previous_goal.pose.position.x,
                msg.pose.position.y - previous_goal.pose.position.y,
            )

        # In mouse-tracking mode the goal can be streamed at high rate.
        # Ignore near-identical updates to avoid resetting policy state.
        if previous_goal is not None and jump_distance < 0.03:
            self.goal = msg
            return

        self.goal = msg
        self.goal_reached = False
        # Only hard-reset planning/policy context for large jumps.
        if jump_distance > 0.5:
            self.last_plan_time = -1e9
            self.local_path_world = []
            self.rtd3_state_buffer.clear()

        now = self.now_sec()
        if now - self.last_goal_log_time > 0.8:
            self.last_goal_log_time = now
            jump_text = "new" if previous_goal is None else f"{jump_distance:.2f} m"
            self.get_logger().info(
                f"Received goal: ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f}) "
                f"frame='{msg.header.frame_id}', jump={jump_text}"
            )

    def odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.odom_pose = (p.x, p.y, yaw_from_quaternion(msg.pose.pose.orientation))

    def localization_pose_callback(self, msg: PoseWithCovarianceStamped) -> None:
        p = msg.pose.pose.position
        self.localization_pose = (p.x, p.y, yaw_from_quaternion(msg.pose.pose.orientation))
        self.localization_pose_time = self.now_sec()

    def scan_callback(self, msg: LaserScan) -> None:
        self.latest_scan = msg
        self.latest_scan_time = self.now_sec()

    def planning_map_callback(self, msg: OccupancyGrid) -> None:
        width = int(msg.info.width)
        height = int(msg.info.height)
        if width <= 0 or height <= 0:
            return
        data = np.array(msg.data, dtype=np.int16)
        if data.size != width * height:
            self.get_logger().warn(
                f"Invalid planning map size: expected {width*height}, got {data.size}",
                throttle_duration_sec=2.0,
            )
            return

        resolution = float(msg.info.resolution)
        origin_x = float(msg.info.origin.position.x)
        origin_y = float(msg.info.origin.position.y)
        signature = (width, height, resolution, origin_x, origin_y, hash(data.tobytes()))
        if self.external_map_ready and signature == self.last_planning_map_signature:
            self.last_map_update_time = self.now_sec()
            return

        grid = data.reshape((height, width))
        occupied = grid >= self.planning_map_occupied_threshold
        if self.planning_map_unknown_is_occupied:
            occupied |= grid < 0

        self.map_frame = msg.header.frame_id or self.map_frame
        self.resolution = resolution
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.width = width
        self.height = height
        self.occupied = occupied.astype(bool)
        self.inflated = self.inflate_obstacles(self.occupied, self.inflation_radius)
        self.clearance_cost = self.compute_clearance_cost(self.occupied)
        self.map_data = np.where(self.occupied, 100, 0).astype(np.int8)
        self.external_map_ready = True
        self.last_planning_map_signature = signature
        self.last_map_update_time = self.now_sec()
        self.last_plan_time = -1e9

    def current_robot_pose(self) -> Optional[Tuple[float, float, float]]:
        now = self.now_sec()
        if self.use_localization_pose and self.localization_pose is not None:
            if now - self.localization_pose_time <= self.localization_pose_timeout:
                self.active_pose_source = "amcl"
                return self.localization_pose
        if self.odom_pose is not None and (not self.use_localization_pose or self.fallback_to_odom):
            self.active_pose_source = "odom"
            return self.odom_pose
        self.active_pose_source = "none"
        return None

    def control_callback(self) -> None:
        self.publish_map()
        now = self.now_sec()
        if self.use_global_planner and self.planning_map_source == "topic":
            if (not self.external_map_ready) or (now - self.last_map_update_time > self.planning_map_timeout):
                self.path_cells = []
                self.path_world = []
                self.publish_cmd(0.0, 0.0, 1.0)
                self.publish_td3_status()
                return
        robot_pose = self.current_robot_pose()
        if robot_pose is None or self.goal is None:
            self.publish_cmd(0.0, 0.0, 1.0)
            self.publish_td3_status()
            return

        robot_x, robot_y, robot_yaw = robot_pose
        goal_x = self.goal.pose.position.x
        goal_y = self.goal.pose.position.y
        goal_distance = math.hypot(goal_x - robot_x, goal_y - robot_y)
        if goal_distance <= self.goal_tolerance:
            if not self.goal_reached:
                self.get_logger().info("Goal reached.")
            self.goal_reached = True
            self.path_cells = []
            self.path_world = []
            self.rtd3_state_buffer.clear()
            self.publish_cmd(0.0, 0.0, 1.0)
            self.publish_path()
            self.publish_local_path()
            self.publish_markers()
            self.publish_local_markers(None)
            self.publish_realtime_scan_markers()
            self.publish_td3_status(force=True)
            return

        if self.use_global_planner:
            if not self.path_world or now - self.last_plan_time >= self.replan_period:
                self.plan_to_goal(robot_x, robot_y, goal_x, goal_y)

            if not self.path_world:
                heading = math.atan2(goal_y - robot_y, goal_x - robot_x)
                angular = np.clip(self.heading_gain * wrap_angle(heading - robot_yaw), -0.45, 0.45)
                self.publish_cmd(0.0, float(angular), 0.2)
                self.publish_local_markers((goal_x, goal_y))
                return

            target_x, target_y = self.select_lookahead(robot_x, robot_y)
        else:
            # A*-free mode: TD3/heuristic directly tracks the user goal.
            self.path_cells = []
            self.path_world = []
            target_x, target_y = goal_x, goal_y

        if self.local_planner_mode == "td3_torch" and self.td3_actor is not None:
            linear, angular, confidence = self.td3_policy_action(
                robot_x=robot_x,
                robot_y=robot_y,
                robot_yaw=robot_yaw,
                target_x=target_x,
                target_y=target_y,
                goal_x=goal_x,
                goal_y=goal_y,
            )
            self.publish_cmd(linear, angular, confidence)
            self.update_local_path(robot_x, robot_y)
            self.publish_path()
            self.publish_local_path()
            self.publish_markers()
            self.publish_local_markers((target_x, target_y))
            self.publish_realtime_scan_markers()
            self.publish_td3_status()
            return

        desired_heading = math.atan2(target_y - robot_y, target_x - robot_x)
        heading_error = wrap_angle(desired_heading - robot_yaw)
        sectors = self.scan_sectors()
        front_min, left_min, right_min = self.scan_clearances(sectors)

        angular = self.heading_gain * heading_error
        confidence = 0.85

        if front_min < self.stop_distance:
            turn = 1.0 if left_min >= right_min else -1.0
            self.publish_cmd(0.0, turn * self.max_angular_velocity * 0.75, 0.25)
            return

        if front_min < self.warning_distance:
            turn = 1.0 if left_min >= right_min else -1.0
            proximity = 1.0 - (front_min - self.stop_distance) / max(
                self.warning_distance - self.stop_distance, 1e-3
            )
            angular += turn * 0.75 * float(np.clip(proximity, 0.0, 1.0))
            confidence = 0.5

        angular = float(np.clip(angular, -self.max_angular_velocity, self.max_angular_velocity))
        abs_error = abs(heading_error)
        if abs_error > self.rotate_in_place_angle:
            linear = 0.0
        else:
            angle_scale = max(0.15, 1.0 - abs_error / self.rotate_in_place_angle)
            obstacle_scale = float(
                np.clip((front_min - self.stop_distance) / max(self.warning_distance, 1e-3), 0.15, 1.0)
            )
            linear = self.max_linear_velocity * angle_scale * obstacle_scale
            if goal_distance > self.goal_tolerance * 2.0 and front_min > self.warning_distance:
                linear = max(linear, self.min_linear_velocity)

        self.publish_cmd(float(linear), angular, confidence)
        self.update_local_path(robot_x, robot_y)
        self.publish_path()
        self.publish_local_path()
        self.publish_markers()
        self.publish_local_markers((target_x, target_y))
        self.publish_realtime_scan_markers()
        self.publish_td3_status()

    def plan_to_goal(self, start_x: float, start_y: float, goal_x: float, goal_y: float) -> None:
        raw_start = self.world_to_map(start_x, start_y)
        raw_goal = self.world_to_map(goal_x, goal_y)
        start = self.nearest_free_cell(raw_start, 20)
        goal = self.nearest_free_cell(raw_goal, 20)
        self.last_plan_time = self.now_sec()
        if start is None or goal is None:
            self.path_cells = []
            self.path_world = []
            self.get_logger().warn(
                f"Cannot plan: raw_start={raw_start}, start={start}, raw_goal={raw_goal}, goal={goal}"
            )
            return
        cells = self.astar(start, goal)
        if not cells:
            self.path_cells = []
            self.path_world = []
            self.get_logger().warn(
                f"A* failed for current goal. start={start}, goal={goal}",
                throttle_duration_sec=2.0,
            )
            return
        self.path_cells = self.simplify_path(cells)
        self.path_world = [self.map_to_world(mx, my) for mx, my in self.path_cells]
        self.get_logger().info(f"Planned path with {len(self.path_world)} waypoints.")

    def astar(self, start: Cell, goal: Cell) -> List[Cell]:
        open_heap = [(self.cell_distance(start, goal), 0.0, start)]
        came_from: Dict[Cell, Cell] = {}
        cost_so_far: Dict[Cell, float] = {start: 0.0}
        visited = set()

        while open_heap:
            _, current_cost, current = heapq.heappop(open_heap)
            if current in visited:
                continue
            visited.add(current)
            if current == goal:
                return self.reconstruct_path(came_from, current)

            for nx, ny in self.neighbors8(current[0], current[1]):
                if not self.in_bounds(nx, ny) or self.inflated[ny, nx]:
                    continue
                step = math.sqrt(2.0) if nx != current[0] and ny != current[1] else 1.0
                clearance_penalty = self.clearance_cost_weight * float(self.clearance_cost[ny, nx])
                new_cost = current_cost + step * (1.0 + clearance_penalty)
                neighbor = (nx, ny)
                if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                    cost_so_far[neighbor] = new_cost
                    priority = new_cost + self.cell_distance(neighbor, goal)
                    heapq.heappush(open_heap, (priority, new_cost, neighbor))
                    came_from[neighbor] = current
        return []

    def simplify_path(self, cells: List[Cell]) -> List[Cell]:
        if len(cells) <= 2:
            return cells
        simplified = [cells[0]]
        last_dir = None
        for previous, current in zip(cells, cells[1:]):
            direction = (current[0] - previous[0], current[1] - previous[1])
            if last_dir is not None and direction != last_dir:
                simplified.append(previous)
            last_dir = direction
        simplified.append(cells[-1])
        return simplified

    def select_lookahead(self, robot_x: float, robot_y: float) -> Tuple[float, float]:
        if not self.path_world:
            return robot_x, robot_y
        distances = [math.hypot(x - robot_x, y - robot_y) for x, y in self.path_world]
        nearest = int(np.argmin(distances))
        for x, y in self.path_world[nearest:]:
            if math.hypot(x - robot_x, y - robot_y) >= self.lookahead_distance:
                return x, y
        return self.path_world[-1]

    def td3_policy_action(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        target_x: float,
        target_y: float,
        goal_x: float,
        goal_y: float,
    ) -> Tuple[float, float, float]:
        sectors = self.scan_sectors(
            cap_range=self.td3_state_scan_cap, count=self.policy_sector_count
        )
        front_min, left_min, right_min = self.scan_clearances(sectors)

        use_x, use_y = (target_x, target_y) if self.td3_use_path_subgoal else (goal_x, goal_y)
        rel_x = use_x - robot_x
        rel_y = use_y - robot_y
        distance = math.hypot(rel_x, rel_y)
        theta = wrap_angle(math.atan2(rel_y, rel_x) - robot_yaw)

        prev_linear = float(np.clip(self.previous_cmd.linear.x / max(self.max_linear_velocity, 1e-6), 0.0, 1.0))
        prev_angular = float(
            np.clip(self.previous_cmd.angular.z / max(self.max_angular_velocity, 1e-6), -1.0, 1.0)
        )
        state = np.concatenate(
            [
                sectors.astype(np.float32),
                np.array(
                    [
                        float(min(distance, self.td3_goal_distance_scale)),
                        float(theta),
                        prev_linear,
                        prev_angular,
                    ],
                    dtype=np.float32,
                ),
            ]
        )
        self.last_td3_state = state

        with torch.no_grad():
            if self.policy_kind == "rtd3_lstm":
                self.rtd3_state_buffer.append(state.copy())
                seq = list(self.rtd3_state_buffer)
                if len(seq) < self.rtd3_seq_len:
                    pad = [seq[0].copy()] * (self.rtd3_seq_len - len(seq))
                    seq = pad + seq
                seq_np = np.stack(seq, axis=0).astype(np.float32)  # [T, state_dim]
                tensor = (
                    torch.tensor(seq_np, dtype=torch.float32, device=self.td3_device)
                    .unsqueeze(0)
                )  # [1, T, state_dim]
            else:
                tensor = torch.tensor(state, dtype=torch.float32, device=self.td3_device).unsqueeze(0)
            action = self.td3_actor(tensor).detach().cpu().numpy().reshape(-1)

        raw_linear = float(np.clip((action[0] + 1.0) * 0.5, 0.0, 1.0))
        linear = raw_linear * self.max_linear_velocity
        td3_angular = float(np.clip(action[1], -1.0, 1.0)) * self.max_angular_velocity
        heading_error = wrap_angle(math.atan2(rel_y, rel_x) - robot_yaw)
        heading_angular = float(
            np.clip(self.heading_gain * heading_error, -self.max_angular_velocity, self.max_angular_velocity)
        )
        blend = float(np.clip(self.td3_heading_blend, 0.0, 1.0))
        angular = blend * td3_angular + (1.0 - blend) * heading_angular
        confidence = 0.85

        if front_min < self.stop_distance:
            linear = 0.0
            angular = (1.0 if left_min >= right_min else -1.0) * self.max_angular_velocity * 0.8
            confidence = 0.2
        elif front_min < self.warning_distance:
            scale = float(
                np.clip(
                    (front_min - self.stop_distance) / max(self.warning_distance - self.stop_distance, 1e-3),
                    0.05,
                    1.0,
                )
            )
            linear *= scale
            confidence = 0.5
        else:
            # Keep TD3 in the loop while preventing endless in-place spin in this
            # RealSense-adapted setup.
            linear = max(linear, min(self.td3_linear_floor, self.max_linear_velocity))
            if abs(angular) < 0.05 and distance > self.goal_tolerance * 2.0:
                angular = heading_angular
            if abs(heading_error) > 1.4:
                linear *= 0.25

        self.last_td3_action = (float(linear), float(angular))
        return float(linear), float(angular), float(confidence)

    def scan_sectors(self, cap_range: Optional[float] = None, count: Optional[int] = None) -> np.ndarray:
        cap = self.scan_max_range if cap_range is None else float(cap_range)
        sector_count = self.sector_count if count is None else max(3, int(count))
        sectors = np.full(sector_count, cap, dtype=np.float32)
        if self.latest_scan is None or self.now_sec() - self.latest_scan_time > self.scan_timeout:
            return sectors

        msg = self.latest_scan
        left_edge = -math.pi / 2 - self.scan_edge_padding_rad
        right_edge = math.pi / 2 + self.scan_edge_padding_rad
        bins = np.linspace(left_edge, right_edge, sector_count + 1, dtype=np.float32)
        angle = float(msg.angle_min)
        for raw_distance in msg.ranges:
            if math.isnan(raw_distance) or raw_distance < msg.range_min:
                angle += msg.angle_increment
                continue
            if not (left_edge <= angle <= right_edge):
                angle += msg.angle_increment
                continue
            distance = cap if math.isinf(raw_distance) else min(float(raw_distance), cap)
            index = int(np.searchsorted(bins, angle, side="right") - 1)
            index = max(0, min(sector_count - 1, index))
            sectors[index] = min(sectors[index], distance)
            angle += msg.angle_increment
        return sectors

    def scan_clearances(self, sectors: np.ndarray) -> Tuple[float, float, float]:
        sector_count = int(len(sectors))
        center_width = max(2, sector_count // 5)
        start = (sector_count - center_width) // 2
        front = sectors[start : start + center_width]
        left = sectors[sector_count // 2 :]
        right = sectors[: sector_count // 2]
        return float(np.min(front)), float(np.min(left)), float(np.min(right))

    def publish_cmd(self, linear: float, angular: float, confidence: float) -> None:
        cmd = Twist()
        cmd.linear.x = float(np.clip(linear, 0.0, self.max_linear_velocity))
        cmd.angular.z = float(np.clip(angular, -self.max_angular_velocity, self.max_angular_velocity))
        self.previous_cmd = cmd
        self.cmd_pub.publish(cmd)

        state = Float32MultiArray()
        if self.last_td3_state is not None:
            state.data = self.last_td3_state.astype(np.float32).tolist() + [float(confidence)]
            self.policy_state_pub.publish(state)
            return

        distance = 0.0
        angle = 0.0
        if self.odom_pose is not None and self.goal is not None:
            pose = self.current_robot_pose()
            if pose is not None:
                rx, ry, yaw = pose
            else:
                rx, ry, yaw = self.odom_pose
            gx = self.goal.pose.position.x
            gy = self.goal.pose.position.y
            distance = math.hypot(gx - rx, gy - ry)
            angle = wrap_angle(math.atan2(gy - ry, gx - rx) - yaw)
        sectors = self.scan_sectors()
        state.data = [
            float(confidence),
            0.0,
            float(min(distance / 10.0, 1.0)),
            float(angle / math.pi),
            float(np.min(sectors) / max(self.scan_max_range, 1e-3)),
        ]
        self.policy_state_pub.publish(state)

    def publish_map(self) -> None:
        if not self.publish_planner_map:
            return
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.info.resolution = self.resolution
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = self.map_data.reshape(-1).tolist()
        self.map_pub.publish(msg)

    def publish_path(self) -> None:
        now = self.now_sec()
        if now - self.last_path_publish_time < self.path_publish_period:
            return
        self.last_path_publish_time = now
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = self.map_frame
        for x, y in self.path_world:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        self.path_pub.publish(path)

    def publish_local_path(self) -> None:
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = self.map_frame
        for x, y in self.local_path_world:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        self.local_path_pub.publish(path)

    def publish_markers(self) -> None:
        markers: List[Marker] = []
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.append(clear)

        if self.goal is not None:
            goal = Marker()
            goal.header.stamp = self.get_clock().now().to_msg()
            goal.header.frame_id = self.map_frame
            goal.ns = "drl_goal"
            goal.id = 1
            goal.type = Marker.CYLINDER
            goal.action = Marker.ADD
            goal.pose.position.x = float(self.goal.pose.position.x)
            goal.pose.position.y = float(self.goal.pose.position.y)
            goal.pose.position.z = 0.04
            goal.pose.orientation.w = 1.0
            goal.scale.x = self.goal_tolerance * 2.0
            goal.scale.y = self.goal_tolerance * 2.0
            goal.scale.z = 0.04
            goal.color = ColorRGBA(r=0.0, g=0.9, b=0.25, a=0.75)
            markers.append(goal)

        robot_pose = self.current_robot_pose()
        if robot_pose is not None and self.path_world:
            target_x, target_y = self.select_lookahead(robot_pose[0], robot_pose[1])
            target = Marker()
            target.header.stamp = self.get_clock().now().to_msg()
            target.header.frame_id = self.map_frame
            target.ns = "drl_lookahead"
            target.id = 2
            target.type = Marker.SPHERE
            target.action = Marker.ADD
            target.pose.position.x = float(target_x)
            target.pose.position.y = float(target_y)
            target.pose.position.z = 0.15
            target.pose.orientation.w = 1.0
            target.scale.x = 0.22
            target.scale.y = 0.22
            target.scale.z = 0.22
            target.color = ColorRGBA(r=0.0, g=0.7, b=1.0, a=0.95)
            markers.append(target)

        self.marker_pub.publish(MarkerArray(markers=markers))

    def publish_realtime_scan_markers(self) -> None:
        clear = Marker()
        clear.header.stamp = self.get_clock().now().to_msg()
        clear.header.frame_id = self.map_frame
        clear.action = Marker.DELETEALL

        robot_pose = self.current_robot_pose()
        if self.latest_scan is None or robot_pose is None:
            self.realtime_marker_pub.publish(MarkerArray(markers=[clear]))
            return

        robot_x, robot_y, robot_yaw = robot_pose
        msg = self.latest_scan
        now = self.get_clock().now().to_msg()

        rays = Marker()
        rays.header.stamp = now
        rays.header.frame_id = self.map_frame
        rays.ns = "realtime_scan_rays"
        rays.id = 1
        rays.type = Marker.LINE_LIST
        rays.action = Marker.ADD
        rays.pose.orientation.w = 1.0
        rays.scale.x = 0.012
        rays.color = ColorRGBA(r=1.0, g=0.18, b=0.12, a=0.75)

        hits = Marker()
        hits.header.stamp = now
        hits.header.frame_id = self.map_frame
        hits.ns = "realtime_scan_hits"
        hits.id = 2
        hits.type = Marker.POINTS
        hits.action = Marker.ADD
        hits.pose.orientation.w = 1.0
        hits.scale.x = 0.04
        hits.scale.y = 0.04
        hits.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.95)

        origin = Point(x=float(robot_x), y=float(robot_y), z=0.08)
        angle = float(msg.angle_min)
        for idx, raw in enumerate(msg.ranges):
            if idx % self.scan_marker_stride != 0:
                angle += msg.angle_increment
                continue
            if math.isnan(raw) or raw < msg.range_min:
                angle += msg.angle_increment
                continue
            distance = min(float(raw), self.scan_max_range) if math.isfinite(raw) else self.scan_max_range
            ray_world = robot_yaw + angle
            hit = Point()
            hit.x = float(robot_x + distance * math.cos(ray_world))
            hit.y = float(robot_y + distance * math.sin(ray_world))
            hit.z = 0.08
            normalized = float(np.clip(distance / max(self.scan_max_range, 1e-3), 0.0, 1.0))
            color = ColorRGBA(
                r=float(1.0 - normalized),
                g=float(0.2 + 0.7 * normalized),
                b=float(normalized),
                a=0.92,
            )
            rays.points.append(origin)
            rays.points.append(hit)
            rays.colors.append(color)
            rays.colors.append(color)
            hits.points.append(hit)
            hits.colors.append(color)
            angle += msg.angle_increment

        self.realtime_marker_pub.publish(MarkerArray(markers=[clear, rays, hits]))

    def update_local_path(self, robot_x: float, robot_y: float) -> None:
        if not self.local_path_world:
            self.local_path_world.append((robot_x, robot_y))
        else:
            last_x, last_y = self.local_path_world[-1]
            if math.hypot(robot_x - last_x, robot_y - last_y) > 0.06:
                self.local_path_world.append((robot_x, robot_y))
        if len(self.local_path_world) > self.local_path_max_points:
            self.local_path_world = self.local_path_world[-self.local_path_max_points :]

    def publish_td3_status(self, force: bool = False) -> None:
        now = self.now_sec()
        if not force and now - self.last_status_publish_time < 0.5:
            return
        self.last_status_publish_time = now
        msg = String()
        msg.data = (
            f"mode={self.local_planner_mode};"
            f"policy_kind={self.policy_kind};"
            f"use_global_planner={self.use_global_planner};"
            f"td3_heading_blend={self.td3_heading_blend:.2f};"
            f"clearance_cost_weight={self.clearance_cost_weight:.2f};"
            f"td3_loaded={self.td3_actor is not None};"
            f"goal_set={self.goal is not None};"
            f"path_points={len(self.path_world)};"
            f"local_path_points={len(self.local_path_world)};"
            f"pose_source={self.active_pose_source};"
            f"model={os.path.basename(self.loaded_model_path)};"
            f"last_action=({self.last_td3_action[0]:.3f},{self.last_td3_action[1]:.3f})"
        )
        self.td3_status_pub.publish(msg)

    def publish_local_markers(self, target: Optional[Tuple[float, float]]) -> None:
        clear = Marker()
        clear.header.stamp = self.get_clock().now().to_msg()
        clear.header.frame_id = self.map_frame
        clear.action = Marker.DELETEALL

        robot_pose = self.current_robot_pose()
        if robot_pose is None or target is None:
            self.local_marker_pub.publish(MarkerArray(markers=[clear]))
            return

        robot_x, robot_y, robot_yaw = robot_pose
        target_x, target_y = target
        now = self.get_clock().now().to_msg()

        lookahead_line = Marker()
        lookahead_line.header.stamp = now
        lookahead_line.header.frame_id = self.map_frame
        lookahead_line.ns = "td3_local_target"
        lookahead_line.id = 1
        lookahead_line.type = Marker.LINE_STRIP
        lookahead_line.action = Marker.ADD
        lookahead_line.pose.orientation.w = 1.0
        lookahead_line.scale.x = 0.045
        lookahead_line.color = ColorRGBA(r=1.0, g=0.5, b=0.0, a=0.95)
        lookahead_line.points = [
            Point(x=float(robot_x), y=float(robot_y), z=0.08),
            Point(x=float(target_x), y=float(target_y), z=0.08),
        ]

        cmd_arrow = Marker()
        cmd_arrow.header.stamp = now
        cmd_arrow.header.frame_id = self.map_frame
        cmd_arrow.ns = "td3_cmd"
        cmd_arrow.id = 2
        cmd_arrow.type = Marker.ARROW
        cmd_arrow.action = Marker.ADD
        cmd_arrow.pose.position.x = float(robot_x)
        cmd_arrow.pose.position.y = float(robot_y)
        cmd_arrow.pose.position.z = 0.14
        cmd_arrow.pose.orientation.z = float(math.sin(robot_yaw * 0.5))
        cmd_arrow.pose.orientation.w = float(math.cos(robot_yaw * 0.5))
        cmd_arrow.scale.x = 0.40 + 0.60 * max(0.0, min(self.previous_cmd.linear.x, self.max_linear_velocity))
        cmd_arrow.scale.y = 0.08
        cmd_arrow.scale.z = 0.08
        cmd_arrow.color = ColorRGBA(r=1.0, g=0.15, b=0.1, a=0.95)

        self.local_marker_pub.publish(MarkerArray(markers=[clear, lookahead_line, cmd_arrow]))

    def world_to_map(self, x: float, y: float) -> Optional[Cell]:
        mx = int(math.floor((x - self.origin_x) / self.resolution))
        my = int(math.floor((y - self.origin_y) / self.resolution))
        if self.in_bounds(mx, my):
            return mx, my
        return None

    def world_to_map_raw(self, x: float, y: float) -> Optional[Cell]:
        mx = int(math.floor((x - self.origin_x) / self.resolution))
        my = int(math.floor((y - self.origin_y) / self.resolution))
        return max(0, min(self.width - 1, mx)), max(0, min(self.height - 1, my))

    def map_to_world(self, mx: int, my: int) -> Tuple[float, float]:
        return (
            self.origin_x + (mx + 0.5) * self.resolution,
            self.origin_y + (my + 0.5) * self.resolution,
        )

    def nearest_free_cell(self, cell: Optional[Cell], max_radius: int) -> Optional[Cell]:
        if cell is None:
            return None
        mx, my = cell
        if self.in_bounds(mx, my) and not self.inflated[my, mx]:
            return cell
        for radius in range(1, max_radius + 1):
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    nx, ny = mx + dx, my + dy
                    if self.in_bounds(nx, ny) and not self.inflated[ny, nx]:
                        return nx, ny
        return None

    def in_bounds(self, mx: int, my: int) -> bool:
        return 0 <= mx < self.width and 0 <= my < self.height

    @staticmethod
    def neighbors8(mx: int, my: int) -> Iterable[Cell]:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx != 0 or dy != 0:
                    yield mx + dx, my + dy

    @staticmethod
    def cell_distance(a: Cell, b: Cell) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @staticmethod
    def reconstruct_path(came_from: Dict[Cell, Cell], goal_node: Cell) -> List[Cell]:
        path = [goal_node]
        current = goal_node
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DRLGoalPlannerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
