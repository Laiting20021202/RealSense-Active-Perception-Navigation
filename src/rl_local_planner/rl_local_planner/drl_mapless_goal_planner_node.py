import json
import math
import os
import time
from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA, Float32MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class MaplessMode:
    GO_TO_GOAL = 0
    WALL_FOLLOW = 1
    BACKUP = 2
    TURN_AROUND = 3
    ARRIVED = 4


class DRLMaplessGoalPlannerNode(Node):
    """Mapless DRL-style goal navigation.

    The controller deliberately does not subscribe to /map or parse the Gazebo
    world.  Its policy state follows the DRL_robot_navigation_ros2 idea:
    RealSense-derived scan sectors + relative goal + previous action.

    The occupancy grid published by this node is only a visualization/logging
    map built from odom and depth_scan.  It is not used for planning.
    """

    def __init__(self) -> None:
        super().__init__("drl_mapless_goal_planner_node")

        self.declare_parameter("goal_topic", "/goal_pose")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("scan_topic", "/depth_scan")
        self.declare_parameter("cmd_topic", "/rl_cmd_vel")
        self.declare_parameter("map_topic", "/map")
        self.declare_parameter("path_topic", "/global_plan")
        self.declare_parameter("trail_topic", "/robot_trail")
        self.declare_parameter("marker_topic", "/drl_goal_markers")
        self.declare_parameter("realtime_scan_marker_topic", "/realtime_scan_markers")
        self.declare_parameter("policy_state_topic", "/rl_policy_state")
        self.declare_parameter("transition_topic", "/rl_training_transition")
        self.declare_parameter("metrics_topic", "/drl_navigation_metrics")
        self.declare_parameter("map_frame", "odom")

        self.declare_parameter("sector_count", 20)
        self.declare_parameter("scan_max_range", 5.0)
        self.declare_parameter("scan_timeout", 0.5)
        self.declare_parameter("control_rate", 10.0)
        self.declare_parameter("goal_tolerance", 0.35)
        self.declare_parameter("goal_distance_norm", 12.0)
        self.declare_parameter("max_linear_velocity", 0.35)
        self.declare_parameter("min_linear_velocity", 0.05)
        self.declare_parameter("max_angular_velocity", 1.0)
        self.declare_parameter("heading_gain", 1.7)
        self.declare_parameter("obstacle_balance_gain", 0.35)
        self.declare_parameter("stop_distance", 0.35)
        self.declare_parameter("warning_distance", 0.85)
        self.declare_parameter("critical_distance", 0.28)
        self.declare_parameter("front_angle_deg", 18.0)
        self.declare_parameter("wall_follow_distance", 0.65)
        self.declare_parameter("wall_follow_gain", 1.25)
        self.declare_parameter("wall_follow_speed", 0.18)
        self.declare_parameter("wall_leave_goal_angle", 0.45)
        self.declare_parameter("wall_leave_clearance", 1.25)
        self.declare_parameter("min_wall_follow_time", 1.2)
        self.declare_parameter("stuck_time_threshold", 2.5)
        self.declare_parameter("stuck_distance_threshold", 0.12)
        self.declare_parameter("backup_time", 1.0)
        self.declare_parameter("backup_speed", -0.12)
        self.declare_parameter("turn_around_angle", 3.05)
        self.declare_parameter("turn_speed", 0.75)

        self.declare_parameter("local_map_resolution", 0.10)
        self.declare_parameter("local_map_width", 520)
        self.declare_parameter("local_map_height", 520)
        self.declare_parameter("local_map_origin_x", -26.0)
        self.declare_parameter("local_map_origin_y", -26.0)
        self.declare_parameter("map_publish_rate", 2.0)
        self.declare_parameter("free_update", 3)
        self.declare_parameter("occupied_update", 12)
        self.declare_parameter("min_log_odds", -40)
        self.declare_parameter("max_log_odds", 60)
        self.declare_parameter("occupied_margin", 0.15)
        self.declare_parameter("integrate_ray_stride", 3)
        self.declare_parameter("realtime_marker_stride", 6)
        self.declare_parameter("trail_max_points", 2000)

        self.declare_parameter("policy_type", "heuristic")
        self.declare_parameter("model_path", "")
        self.declare_parameter("deterministic_policy", True)
        self.declare_parameter("record_transitions", True)
        self.declare_parameter(
            "transition_log_path",
            os.path.expanduser("~/.ros/mapless_drl_transitions.jsonl"),
        )

        self.map_frame = str(self.get_parameter("map_frame").value)
        self.sector_count = int(self.get_parameter("sector_count").value)
        self.scan_max_range = float(self.get_parameter("scan_max_range").value)
        self.scan_timeout = float(self.get_parameter("scan_timeout").value)
        self.goal_tolerance = float(self.get_parameter("goal_tolerance").value)
        self.goal_distance_norm = float(self.get_parameter("goal_distance_norm").value)
        self.max_linear_velocity = float(self.get_parameter("max_linear_velocity").value)
        self.min_linear_velocity = float(self.get_parameter("min_linear_velocity").value)
        self.max_angular_velocity = float(self.get_parameter("max_angular_velocity").value)
        self.heading_gain = float(self.get_parameter("heading_gain").value)
        self.obstacle_balance_gain = float(self.get_parameter("obstacle_balance_gain").value)
        self.stop_distance = float(self.get_parameter("stop_distance").value)
        self.warning_distance = float(self.get_parameter("warning_distance").value)
        self.critical_distance = float(self.get_parameter("critical_distance").value)
        self.front_angle = math.radians(float(self.get_parameter("front_angle_deg").value))
        self.wall_follow_distance = float(self.get_parameter("wall_follow_distance").value)
        self.wall_follow_gain = float(self.get_parameter("wall_follow_gain").value)
        self.wall_follow_speed = float(self.get_parameter("wall_follow_speed").value)
        self.wall_leave_goal_angle = float(self.get_parameter("wall_leave_goal_angle").value)
        self.wall_leave_clearance = float(self.get_parameter("wall_leave_clearance").value)
        self.min_wall_follow_time = float(self.get_parameter("min_wall_follow_time").value)
        self.stuck_time_threshold = float(self.get_parameter("stuck_time_threshold").value)
        self.stuck_distance_threshold = float(self.get_parameter("stuck_distance_threshold").value)
        self.backup_time = float(self.get_parameter("backup_time").value)
        self.backup_speed = float(self.get_parameter("backup_speed").value)
        self.turn_around_angle = float(self.get_parameter("turn_around_angle").value)
        self.turn_speed = float(self.get_parameter("turn_speed").value)

        self.resolution = float(self.get_parameter("local_map_resolution").value)
        self.width = int(self.get_parameter("local_map_width").value)
        self.height = int(self.get_parameter("local_map_height").value)
        self.origin_x = float(self.get_parameter("local_map_origin_x").value)
        self.origin_y = float(self.get_parameter("local_map_origin_y").value)
        self.free_update = int(self.get_parameter("free_update").value)
        self.occupied_update = int(self.get_parameter("occupied_update").value)
        self.min_log_odds = int(self.get_parameter("min_log_odds").value)
        self.max_log_odds = int(self.get_parameter("max_log_odds").value)
        self.occupied_margin = float(self.get_parameter("occupied_margin").value)
        self.integrate_ray_stride = max(1, int(self.get_parameter("integrate_ray_stride").value))
        self.realtime_marker_stride = max(1, int(self.get_parameter("realtime_marker_stride").value))
        self.trail_max_points = max(100, int(self.get_parameter("trail_max_points").value))

        self.policy_type = str(self.get_parameter("policy_type").value).lower()
        self.model_path = str(self.get_parameter("model_path").value)
        self.deterministic_policy = bool(self.get_parameter("deterministic_policy").value)
        self.record_transitions = bool(self.get_parameter("record_transitions").value)
        self.transition_log_path = os.path.expanduser(
            str(self.get_parameter("transition_log_path").value)
        )
        self.model = self.load_rl_model()

        self.odom_pose: Optional[Tuple[float, float, float]] = None
        self.goal: Optional[PoseStamped] = None
        self.goal_reached = False
        self.latest_scan: Optional[LaserScan] = None
        self.latest_scan_time = -1e9
        self.previous_cmd = Twist()
        self.previous_observation: Optional[np.ndarray] = None
        self.previous_goal_distance: Optional[float] = None
        self.last_reward = 0.0

        self.mode = MaplessMode.GO_TO_GOAL
        self.wall_side = 1.0
        self.mode_start_time = 0.0
        self.goal_start_time = 0.0
        self.recovery_start_time = 0.0
        self.turn_target_yaw = 0.0
        self.turn_direction = 1.0

        self.position_history: Deque[Tuple[float, float, float]] = deque(maxlen=200)
        self.trail: List[Tuple[float, float]] = []
        self.log_odds = np.zeros((self.height, self.width), dtype=np.int16)
        self.observed = np.zeros((self.height, self.width), dtype=bool)

        self.episode_steps = 0
        self.episode_reward = 0.0
        self.collision_risk_count = 0
        self.stuck_count = 0
        self.recovery_count = 0
        self.success_count = 0

        self.cmd_pub = self.create_publisher(Twist, str(self.get_parameter("cmd_topic").value), 10)
        self.map_pub = self.create_publisher(OccupancyGrid, str(self.get_parameter("map_topic").value), 1)
        self.path_pub = self.create_publisher(Path, str(self.get_parameter("path_topic").value), 10)
        self.trail_pub = self.create_publisher(Path, str(self.get_parameter("trail_topic").value), 10)
        self.marker_pub = self.create_publisher(MarkerArray, str(self.get_parameter("marker_topic").value), 10)
        self.realtime_marker_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter("realtime_scan_marker_topic").value), 10
        )
        self.policy_state_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("policy_state_topic").value), 10
        )
        self.transition_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("transition_topic").value), 10
        )
        self.metrics_pub = self.create_publisher(String, str(self.get_parameter("metrics_topic").value), 10)

        self.create_subscription(PoseStamped, str(self.get_parameter("goal_topic").value), self.goal_callback, 10)
        self.create_subscription(Odometry, str(self.get_parameter("odom_topic").value), self.odom_callback, 20)
        self.create_subscription(LaserScan, str(self.get_parameter("scan_topic").value), self.scan_callback, 20)

        control_rate = float(self.get_parameter("control_rate").value)
        self.create_timer(1.0 / max(control_rate, 1e-3), self.control_callback)
        map_rate = float(self.get_parameter("map_publish_rate").value)
        self.create_timer(1.0 / max(map_rate, 0.1), self.publish_visualization)

        if self.record_transitions:
            os.makedirs(os.path.dirname(self.transition_log_path), exist_ok=True)

        self.get_logger().info(
            "Mapless DRL goal planner ready. Controller inputs are only goal_pose, odom, depth_scan."
        )

    def load_rl_model(self):
        if self.policy_type == "heuristic":
            return None
        if not self.model_path:
            self.get_logger().warn("policy_type is not heuristic but model_path is empty; using heuristic.")
            self.policy_type = "heuristic"
            return None
        try:
            if self.policy_type == "ppo":
                from stable_baselines3 import PPO

                return PPO.load(self.model_path)
            if self.policy_type == "sac":
                from stable_baselines3 import SAC

                return SAC.load(self.model_path)
            if self.policy_type == "td3":
                from stable_baselines3 import TD3

                return TD3.load(self.model_path)
        except Exception as exc:
            self.get_logger().warn(f"Failed to load RL model '{self.model_path}': {exc}; using heuristic.")
        self.policy_type = "heuristic"
        return None

    def goal_callback(self, msg: PoseStamped) -> None:
        self.goal = msg
        self.goal_reached = False
        now = self.now_sec()
        self.mode = MaplessMode.GO_TO_GOAL
        self.mode_start_time = now
        self.goal_start_time = now
        self.previous_goal_distance = None
        self.previous_observation = None
        self.position_history.clear()
        if self.odom_pose is not None:
            self.position_history.append((now, self.odom_pose[0], self.odom_pose[1]))
        self.episode_steps = 0
        self.episode_reward = 0.0
        self.collision_risk_count = 0
        self.stuck_count = 0
        self.recovery_count = 0
        self.success_count = 0
        self.trail = []
        self.get_logger().info(
            f"Received mapless goal: ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})"
        )

    def odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        self.odom_pose = (float(p.x), float(p.y), float(yaw))
        now = self.now_sec()
        self.position_history.append((now, float(p.x), float(p.y)))
        if not self.trail or math.hypot(self.trail[-1][0] - p.x, self.trail[-1][1] - p.y) > 0.05:
            self.trail.append((float(p.x), float(p.y)))
            if len(self.trail) > self.trail_max_points:
                self.trail = self.trail[-self.trail_max_points :]

    def scan_callback(self, msg: LaserScan) -> None:
        self.latest_scan = msg
        self.latest_scan_time = self.now_sec()
        self.integrate_scan_to_display_map(msg)

    def control_callback(self) -> None:
        now = self.now_sec()
        if self.odom_pose is None or self.goal is None:
            self.publish_cmd(0.0, 0.0)
            return
        if self.latest_scan is None or now - self.latest_scan_time > self.scan_timeout:
            self.publish_cmd(0.0, 0.25)
            return

        robot_x, robot_y, robot_yaw = self.odom_pose
        goal_x = self.goal.pose.position.x
        goal_y = self.goal.pose.position.y
        goal_distance = math.hypot(goal_x - robot_x, goal_y - robot_y)
        goal_angle = wrap_angle(math.atan2(goal_y - robot_y, goal_x - robot_x) - robot_yaw)

        sectors, angles = self.scan_sectors()
        front_min, left_min, right_min, front_left, front_right = self.scan_clearances(sectors, angles)
        stuck = self.is_stuck(now)
        dead_end = (
            front_min < self.critical_distance
            and left_min < self.stop_distance
            and right_min < self.stop_distance
        )

        observation = self.build_observation(
            sectors, goal_distance, goal_angle, front_min, left_min, right_min, stuck
        )

        if goal_distance <= self.goal_tolerance:
            if not self.goal_reached:
                self.goal_reached = True
                self.success_count += 1
                self.get_logger().info("Mapless goal reached.")
            self.mode = MaplessMode.ARRIVED
            reward = self.compute_reward(goal_distance, front_min, stuck, 0.0, 0.0, done=True)
            self.publish_transition(observation, 0.0, 0.0, reward, True)
            self.publish_cmd(0.0, 0.0)
            self.publish_policy_state(observation)
            self.publish_metrics()
            return

        if stuck or dead_end:
            self.start_recovery(now, left_min, right_min)

        if self.mode == MaplessMode.BACKUP:
            linear, angular = self.backup_action(now)
        elif self.mode == MaplessMode.TURN_AROUND:
            linear, angular = self.turn_around_action(now, robot_yaw, front_min)
        elif self.policy_type != "heuristic" and self.model is not None:
            linear, angular = self.model_action(observation, front_min)
        elif self.mode == MaplessMode.WALL_FOLLOW:
            linear, angular = self.wall_follow_action(
                now, goal_distance, goal_angle, front_min, left_min, right_min
            )
        else:
            linear, angular = self.go_to_goal_action(goal_angle, front_min, front_left, front_right)

        reward = self.compute_reward(goal_distance, front_min, stuck, linear, angular, done=False)
        self.publish_transition(observation, linear, angular, reward, False)
        self.publish_cmd(linear, angular)
        self.publish_policy_state(observation)
        self.publish_metrics()

    def go_to_goal_action(
        self, goal_angle: float, front_min: float, front_left: float, front_right: float
    ) -> Tuple[float, float]:
        if front_min < self.warning_distance and abs(goal_angle) < 0.9:
            self.mode = MaplessMode.WALL_FOLLOW
            self.mode_start_time = self.now_sec()
            self.wall_side = 1.0 if front_left > front_right else -1.0
            return self.wall_follow_action(self.now_sec(), 999.0, goal_angle, front_min, front_left, front_right)

        angular = self.heading_gain * goal_angle
        if front_min < self.warning_distance:
            turn_away = 1.0 if front_left >= front_right else -1.0
            proximity = 1.0 - (front_min - self.stop_distance) / max(
                self.warning_distance - self.stop_distance, 1e-3
            )
            angular += turn_away * self.obstacle_balance_gain * float(np.clip(proximity, 0.0, 1.0))

        angular = float(np.clip(angular, -self.max_angular_velocity, self.max_angular_velocity))
        if abs(goal_angle) > 1.15:
            linear = 0.0
        elif front_min < self.stop_distance:
            linear = 0.0
        else:
            angle_scale = max(0.0, 1.0 - abs(goal_angle) / 1.15)
            clearance_scale = float(
                np.clip((front_min - self.stop_distance) / max(self.warning_distance - self.stop_distance, 1e-3), 0.15, 1.0)
            )
            linear = self.max_linear_velocity * angle_scale * clearance_scale
            if front_min > self.warning_distance and abs(goal_angle) < 0.55:
                linear = max(linear, self.min_linear_velocity)
        return float(linear), angular

    def wall_follow_action(
        self,
        now: float,
        goal_distance: float,
        goal_angle: float,
        front_min: float,
        left_min: float,
        right_min: float,
    ) -> Tuple[float, float]:
        elapsed = now - self.mode_start_time
        if (
            elapsed > self.min_wall_follow_time
            and abs(goal_angle) < self.wall_leave_goal_angle
            and front_min > self.wall_leave_clearance
        ):
            self.mode = MaplessMode.GO_TO_GOAL
            return self.go_to_goal_action(goal_angle, front_min, left_min, right_min)

        side_distance = left_min if self.wall_side > 0.0 else right_min
        if self.wall_side > 0.0:
            angular = self.wall_follow_gain * (side_distance - self.wall_follow_distance)
            if front_min < self.warning_distance:
                angular -= 0.85
        else:
            angular = -self.wall_follow_gain * (side_distance - self.wall_follow_distance)
            if front_min < self.warning_distance:
                angular += 0.85

        if abs(goal_angle) < 1.0 and front_min > self.warning_distance:
            angular += 0.25 * goal_angle

        angular = float(np.clip(angular, -self.max_angular_velocity, self.max_angular_velocity))
        if front_min < self.stop_distance:
            linear = 0.0
        else:
            linear = self.wall_follow_speed * float(np.clip(front_min / self.warning_distance, 0.35, 1.0))
        del goal_distance
        return float(linear), angular

    def start_recovery(self, now: float, left_min: float, right_min: float) -> None:
        if self.mode in (MaplessMode.BACKUP, MaplessMode.TURN_AROUND):
            return
        self.mode = MaplessMode.BACKUP
        self.recovery_start_time = now
        self.mode_start_time = now
        self.recovery_count += 1
        self.turn_direction = 1.0 if left_min >= right_min else -1.0
        if self.odom_pose is not None:
            self.turn_target_yaw = wrap_angle(self.odom_pose[2] + self.turn_direction * self.turn_around_angle)
        self.wall_side *= -1.0
        self.get_logger().info("Mapless recovery: backup then turn around.", throttle_duration_sec=2.0)

    def backup_action(self, now: float) -> Tuple[float, float]:
        if now - self.recovery_start_time < self.backup_time:
            return self.backup_speed, 0.0
        self.mode = MaplessMode.TURN_AROUND
        self.mode_start_time = now
        return 0.0, self.turn_direction * self.turn_speed

    def turn_around_action(self, now: float, robot_yaw: float, front_min: float) -> Tuple[float, float]:
        yaw_error = wrap_angle(self.turn_target_yaw - robot_yaw)
        if abs(yaw_error) < 0.25 or (now - self.mode_start_time > 1.4 and front_min > self.wall_leave_clearance):
            self.mode = MaplessMode.GO_TO_GOAL
            self.mode_start_time = now
            return 0.0, 0.0
        direction = 1.0 if yaw_error > 0.0 else -1.0
        return 0.0, direction * self.turn_speed

    def model_action(self, observation: np.ndarray, front_min: float) -> Tuple[float, float]:
        try:
            action, _ = self.model.predict(observation.astype(np.float32), deterministic=self.deterministic_policy)
        except Exception as exc:
            self.get_logger().warn(f"RL model prediction failed: {exc}; falling back to heuristic.")
            self.policy_type = "heuristic"
            return 0.0, 0.0
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size < 2:
            return 0.0, 0.0
        linear = float(np.clip(action[0], 0.0, 1.0) * self.max_linear_velocity)
        angular = float(np.clip(action[1], -1.0, 1.0) * self.max_angular_velocity)
        if front_min < self.stop_distance and linear > 0.0:
            linear = 0.0
        return linear, angular

    def scan_sectors(self) -> Tuple[np.ndarray, np.ndarray]:
        sectors = np.full(self.sector_count, self.scan_max_range, dtype=np.float32)
        angles = np.linspace(-math.pi / 2.0, math.pi / 2.0, self.sector_count, dtype=np.float32)
        if self.latest_scan is None:
            return sectors, angles
        msg = self.latest_scan
        if not msg.ranges:
            return sectors, angles

        span_min = max(float(msg.angle_min), -math.pi / 2.0)
        span_max = min(float(msg.angle_max), math.pi / 2.0)
        angles = np.linspace(span_min, span_max, self.sector_count, dtype=np.float32)
        raw_angle = float(msg.angle_min)
        span = max(span_max - span_min, 1e-6)
        for raw_distance in msg.ranges:
            if span_min <= raw_angle <= span_max:
                index = int((raw_angle - span_min) / span * self.sector_count)
                index = max(0, min(self.sector_count - 1, index))
                if math.isfinite(raw_distance) and msg.range_min <= raw_distance <= msg.range_max:
                    sectors[index] = min(sectors[index], float(raw_distance))
                elif math.isinf(raw_distance):
                    sectors[index] = min(sectors[index], self.scan_max_range)
            raw_angle += msg.angle_increment
        return sectors, angles

    def scan_clearances(self, sectors: np.ndarray, angles: np.ndarray) -> Tuple[float, float, float, float, float]:
        valid = np.isfinite(sectors)
        if not np.any(valid):
            return self.scan_max_range, self.scan_max_range, self.scan_max_range, self.scan_max_range, self.scan_max_range
        front_mask = np.abs(angles) <= self.front_angle
        left_mask = angles > self.front_angle
        right_mask = angles < -self.front_angle
        front_left_mask = (angles > 0.0) & (angles <= max(0.75, self.front_angle))
        front_right_mask = (angles < 0.0) & (angles >= -max(0.75, self.front_angle))
        front = sectors[front_mask] if np.any(front_mask) else sectors
        left = sectors[left_mask] if np.any(left_mask) else sectors
        right = sectors[right_mask] if np.any(right_mask) else sectors
        front_left = sectors[front_left_mask] if np.any(front_left_mask) else left
        front_right = sectors[front_right_mask] if np.any(front_right_mask) else right
        return (
            float(np.min(front)),
            float(np.min(left)),
            float(np.min(right)),
            float(np.min(front_left)),
            float(np.min(front_right)),
        )

    def build_observation(
        self,
        sectors: np.ndarray,
        goal_distance: float,
        goal_angle: float,
        front_min: float,
        left_min: float,
        right_min: float,
        stuck: bool,
    ) -> np.ndarray:
        previous_linear = self.previous_cmd.linear.x / max(self.max_linear_velocity, 1e-6)
        previous_angular = self.previous_cmd.angular.z / max(self.max_angular_velocity, 1e-6)
        progress_rate = 0.0
        if self.previous_goal_distance is not None:
            progress_rate = float(np.clip((self.previous_goal_distance - goal_distance) / 0.25, -1.0, 1.0))
        tail = np.array(
            [
                np.clip(goal_distance / max(self.goal_distance_norm, 1e-6), 0.0, 1.0),
                np.clip(goal_angle / math.pi, -1.0, 1.0),
                np.clip(previous_linear, -1.0, 1.0),
                np.clip(previous_angular, -1.0, 1.0),
                np.clip(front_min / self.scan_max_range, 0.0, 1.0),
                np.clip(left_min / self.scan_max_range, 0.0, 1.0),
                np.clip(right_min / self.scan_max_range, 0.0, 1.0),
                self.mode / 4.0,
                1.0 if stuck else 0.0,
                progress_rate,
            ],
            dtype=np.float32,
        )
        return np.concatenate([np.clip(sectors / self.scan_max_range, 0.0, 1.0), tail]).astype(np.float32)

    def compute_reward(
        self, goal_distance: float, front_min: float, stuck: bool, linear: float, angular: float, done: bool
    ) -> float:
        progress = 0.0
        if self.previous_goal_distance is not None:
            progress = self.previous_goal_distance - goal_distance
        unsafe = max(0.0, self.warning_distance - front_min) / max(self.warning_distance, 1e-6)
        collision_risk = front_min < self.critical_distance
        reward = 4.0 * progress - 0.02 - 0.08 * abs(angular) - 0.8 * unsafe
        if linear > 0.0:
            reward += 0.05 * linear / max(self.max_linear_velocity, 1e-6)
        if stuck:
            reward -= 2.0
            self.stuck_count += 1
        if collision_risk:
            reward -= 5.0
            self.collision_risk_count += 1
        if done:
            reward += 15.0
        self.previous_goal_distance = goal_distance
        self.episode_steps += 1
        self.episode_reward += reward
        self.last_reward = reward
        return float(reward)

    def publish_transition(
        self, observation: np.ndarray, linear: float, angular: float, reward: float, done: bool
    ) -> None:
        action = np.array(
            [
                np.clip(linear / max(self.max_linear_velocity, 1e-6), -1.0, 1.0),
                np.clip(angular / max(self.max_angular_velocity, 1e-6), -1.0, 1.0),
            ],
            dtype=np.float32,
        )
        msg = Float32MultiArray()
        msg.data = observation.tolist() + action.tolist() + [float(reward), 1.0 if done else 0.0]
        self.transition_pub.publish(msg)
        if self.record_transitions:
            record = {
                "time": self.now_sec(),
                "observation": observation.tolist(),
                "action": action.tolist(),
                "reward": float(reward),
                "done": bool(done),
                "mode": int(self.mode),
            }
            with open(self.transition_log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

    def publish_cmd(self, linear: float, angular: float) -> None:
        cmd = Twist()
        cmd.linear.x = float(np.clip(linear, -0.2, self.max_linear_velocity))
        cmd.angular.z = float(np.clip(angular, -self.max_angular_velocity, self.max_angular_velocity))
        self.previous_cmd = cmd
        self.cmd_pub.publish(cmd)

    def publish_policy_state(self, observation: np.ndarray) -> None:
        msg = Float32MultiArray()
        msg.data = observation.tolist()
        self.policy_state_pub.publish(msg)

    def publish_metrics(self) -> None:
        msg = String()
        msg.data = json.dumps(
            {
                "mode": int(self.mode),
                "episode_steps": int(self.episode_steps),
                "episode_reward": float(self.episode_reward),
                "last_reward": float(self.last_reward),
                "collision_risk_count": int(self.collision_risk_count),
                "stuck_count": int(self.stuck_count),
                "recovery_count": int(self.recovery_count),
                "success_count": int(self.success_count),
                "policy_type": self.policy_type,
            },
            sort_keys=True,
        )
        self.metrics_pub.publish(msg)

    def is_stuck(self, now: float) -> bool:
        if now - self.goal_start_time < self.stuck_time_threshold:
            return False
        if self.mode in (MaplessMode.BACKUP, MaplessMode.TURN_AROUND):
            return False
        if self.previous_cmd.linear.x <= 0.05:
            return False
        if len(self.position_history) < 2:
            return False
        oldest = None
        for item in self.position_history:
            if now - item[0] >= self.stuck_time_threshold:
                oldest = item
                break
        if oldest is None:
            return False
        latest = self.position_history[-1]
        moved = math.hypot(latest[1] - oldest[1], latest[2] - oldest[2])
        return moved < self.stuck_distance_threshold

    def integrate_scan_to_display_map(self, msg: LaserScan) -> None:
        if self.odom_pose is None:
            return
        robot_x, robot_y, robot_yaw = self.odom_pose
        start = self.world_to_map(robot_x, robot_y)
        if start is None:
            return
        self.clear_disc(robot_x, robot_y, 0.35)
        angle = float(msg.angle_min)
        for index, distance in enumerate(msg.ranges):
            if index % self.integrate_ray_stride != 0:
                angle += msg.angle_increment
                continue
            if math.isnan(distance) or distance < msg.range_min:
                angle += msg.angle_increment
                continue
            if math.isinf(distance):
                ray_len = min(msg.range_max, self.scan_max_range)
                hit = False
            elif math.isfinite(distance):
                ray_len = min(max(float(distance), msg.range_min), min(msg.range_max, self.scan_max_range))
                hit = distance < (msg.range_max - self.occupied_margin)
            else:
                angle += msg.angle_increment
                continue

            world_angle = robot_yaw + angle
            end = self.world_to_map(
                robot_x + ray_len * math.cos(world_angle),
                robot_y + ray_len * math.sin(world_angle),
            )
            if end is not None:
                self.integrate_ray(start, end, hit)
            angle += msg.angle_increment

    def integrate_ray(self, start, end, hit: bool) -> None:
        cells = self.bresenham(start, end)
        if not cells:
            return
        for mx, my in (cells[:-1] if hit else cells):
            self.update_cell(mx, my, -self.free_update)
        if hit:
            self.update_cell(end[0], end[1], self.occupied_update)

    def update_cell(self, mx: int, my: int, delta: int) -> None:
        if not self.in_bounds(mx, my):
            return
        self.observed[my, mx] = True
        self.log_odds[my, mx] = int(np.clip(self.log_odds[my, mx] + delta, self.min_log_odds, self.max_log_odds))

    def clear_disc(self, x: float, y: float, radius: float) -> None:
        center = self.world_to_map(x, y)
        if center is None:
            return
        cells = int(math.ceil(radius / max(self.resolution, 1e-6)))
        cx, cy = center
        for my in range(cy - cells, cy + cells + 1):
            for mx in range(cx - cells, cx + cells + 1):
                if (mx - cx) ** 2 + (my - cy) ** 2 <= cells * cells:
                    self.update_cell(mx, my, -self.free_update)

    def publish_visualization(self) -> None:
        self.publish_map()
        self.publish_intent_path()
        self.publish_trail()
        self.publish_markers()
        if self.latest_scan is not None and self.odom_pose is not None:
            self.publish_realtime_scan_markers(self.latest_scan)

    def publish_map(self) -> None:
        data = np.full((self.height, self.width), -1, dtype=np.int16)
        data[self.observed & (self.log_odds <= 0)] = 0
        data[self.observed & (self.log_odds > 0)] = np.clip(50 + self.log_odds[self.observed & (self.log_odds > 0)], 51, 100)
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.info.resolution = self.resolution
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = data.astype(np.int8).reshape(-1).tolist()
        self.map_pub.publish(msg)

    def publish_intent_path(self) -> None:
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = self.map_frame
        if self.odom_pose is not None and self.goal is not None:
            for x, y in [
                (self.odom_pose[0], self.odom_pose[1]),
                (float(self.goal.pose.position.x), float(self.goal.pose.position.y)),
            ]:
                pose = PoseStamped()
                pose.header = path.header
                pose.pose.position.x = x
                pose.pose.position.y = y
                pose.pose.orientation.w = 1.0
                path.poses.append(pose)
        self.path_pub.publish(path)

    def publish_trail(self) -> None:
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = self.map_frame
        for x, y in self.trail:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        self.trail_pub.publish(path)

    def publish_markers(self) -> None:
        markers: List[Marker] = []
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.append(clear)
        stamp = self.get_clock().now().to_msg()

        if self.goal is not None:
            goal = Marker()
            goal.header.stamp = stamp
            goal.header.frame_id = self.map_frame
            goal.ns = "mapless_goal"
            goal.id = 1
            goal.type = Marker.CYLINDER
            goal.action = Marker.ADD
            goal.pose.position.x = float(self.goal.pose.position.x)
            goal.pose.position.y = float(self.goal.pose.position.y)
            goal.pose.position.z = 0.05
            goal.pose.orientation.w = 1.0
            goal.scale.x = self.goal_tolerance * 2.0
            goal.scale.y = self.goal_tolerance * 2.0
            goal.scale.z = 0.05
            goal.color = ColorRGBA(r=0.0, g=0.95, b=0.25, a=0.8)
            markers.append(goal)

        if self.odom_pose is not None:
            mode_text = Marker()
            mode_text.header.stamp = stamp
            mode_text.header.frame_id = self.map_frame
            mode_text.ns = "mapless_policy_mode"
            mode_text.id = 2
            mode_text.type = Marker.TEXT_VIEW_FACING
            mode_text.action = Marker.ADD
            mode_text.pose.position.x = self.odom_pose[0]
            mode_text.pose.position.y = self.odom_pose[1]
            mode_text.pose.position.z = 0.7
            mode_text.pose.orientation.w = 1.0
            mode_text.scale.z = 0.28
            mode_text.color = ColorRGBA(r=0.0, g=0.85, b=1.0, a=0.95)
            mode_text.text = self.mode_name()
            markers.append(mode_text)

        self.marker_pub.publish(MarkerArray(markers=markers))

    def publish_realtime_scan_markers(self, msg: LaserScan) -> None:
        robot_x, robot_y, robot_yaw = self.odom_pose
        stamp = self.get_clock().now().to_msg()
        lifetime = Duration(sec=0, nanosec=350_000_000)
        clear = Marker()
        clear.header.stamp = stamp
        clear.header.frame_id = self.map_frame
        clear.action = Marker.DELETEALL

        rays = Marker()
        rays.header.stamp = stamp
        rays.header.frame_id = self.map_frame
        rays.ns = "mapless_realtime_rays"
        rays.id = 1
        rays.type = Marker.LINE_LIST
        rays.action = Marker.ADD
        rays.pose.orientation.w = 1.0
        rays.scale.x = 0.025
        rays.color = ColorRGBA(r=0.0, g=0.95, b=1.0, a=0.65)
        rays.lifetime = lifetime

        hits = Marker()
        hits.header.stamp = stamp
        hits.header.frame_id = self.map_frame
        hits.ns = "mapless_realtime_hits"
        hits.id = 2
        hits.type = Marker.POINTS
        hits.action = Marker.ADD
        hits.pose.orientation.w = 1.0
        hits.scale.x = 0.12
        hits.scale.y = 0.12
        hits.color = ColorRGBA(r=1.0, g=0.85, b=0.05, a=1.0)
        hits.lifetime = lifetime

        origin = Point(x=float(robot_x), y=float(robot_y), z=0.14)
        angle = float(msg.angle_min)
        for index, distance in enumerate(msg.ranges):
            if index % self.realtime_marker_stride != 0:
                angle += msg.angle_increment
                continue
            if math.isnan(distance) or distance < msg.range_min:
                angle += msg.angle_increment
                continue
            if math.isinf(distance):
                ray_len = min(msg.range_max, self.scan_max_range)
                hit = False
            elif math.isfinite(distance):
                ray_len = min(max(float(distance), msg.range_min), min(msg.range_max, self.scan_max_range))
                hit = distance < (msg.range_max - self.occupied_margin)
            else:
                angle += msg.angle_increment
                continue
            world_angle = robot_yaw + angle
            end = Point(
                x=float(robot_x + ray_len * math.cos(world_angle)),
                y=float(robot_y + ray_len * math.sin(world_angle)),
                z=0.14,
            )
            rays.points.append(origin)
            rays.points.append(end)
            if hit:
                hits.points.append(Point(x=end.x, y=end.y, z=0.18))
            angle += msg.angle_increment
        self.realtime_marker_pub.publish(MarkerArray(markers=[clear, rays, hits]))

    def mode_name(self) -> str:
        return {
            MaplessMode.GO_TO_GOAL: "GOAL",
            MaplessMode.WALL_FOLLOW: "WALL",
            MaplessMode.BACKUP: "BACKUP",
            MaplessMode.TURN_AROUND: "TURN",
            MaplessMode.ARRIVED: "ARRIVED",
        }.get(self.mode, "UNKNOWN")

    def world_to_map(self, x: float, y: float):
        mx = int(math.floor((x - self.origin_x) / self.resolution))
        my = int(math.floor((y - self.origin_y) / self.resolution))
        if self.in_bounds(mx, my):
            return mx, my
        return None

    def in_bounds(self, mx: int, my: int) -> bool:
        return 0 <= mx < self.width and 0 <= my < self.height

    @staticmethod
    def bresenham(start, end):
        x0, y0 = start
        x1, y1 = end
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        cells = []
        x, y = x0, y0
        while True:
            cells.append((x, y))
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
        return cells

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DRLMaplessGoalPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
