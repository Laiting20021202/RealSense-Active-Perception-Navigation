import math
from typing import Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.duration import Duration as RclpyDuration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32MultiArray

from rl_local_planner.policies import HeuristicPolicy, PolicyAction, RLPolicy

try:
    import tf2_ros
except ImportError:  # pragma: no cover - ROS install should provide tf2_ros.
    tf2_ros = None


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class RLLocalPlannerNode(Node):
    """Local planner that tracks frontier goals using heuristic or learned policy."""

    def __init__(self) -> None:
        super().__init__("rl_local_planner_node")

        self.declare_parameter("observation_topic", "/rl_observation")
        self.declare_parameter("frontier_goal_topic", "/frontier_goal")
        self.declare_parameter("user_goal_topic", "/goal_pose")
        self.declare_parameter("global_plan_topic", "/global_plan")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("scan_topic", "/depth_scan")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("tf_lookup_timeout", 0.05)
        self.declare_parameter("head_swing_state_topic", "/head_swing_state")
        self.declare_parameter("stuck_status_topic", "/stuck_status")
        self.declare_parameter("rl_cmd_vel_topic", "/rl_cmd_vel")
        self.declare_parameter("rl_policy_state_topic", "/rl_policy_state")
        self.declare_parameter("policy_type", "heuristic")
        self.declare_parameter("rl_algorithm", "ppo")
        self.declare_parameter("model_path", "")
        self.declare_parameter("sector_count", 36)
        self.declare_parameter("depth_min", 0.2)
        self.declare_parameter("depth_max", 5.0)
        self.declare_parameter("max_linear_velocity", 0.4)
        self.declare_parameter("max_angular_velocity", 1.0)
        self.declare_parameter("max_goal_distance", 10.0)
        self.declare_parameter("goal_stop_distance", 0.35)
        self.declare_parameter("path_following_enabled", True)
        self.declare_parameter("path_lookahead_distance", 0.9)
        self.declare_parameter("path_timeout", 3.0)
        self.declare_parameter("path_heading_gain", 1.6)
        self.declare_parameter("path_obstacle_turn_gain", 1.0)
        self.declare_parameter("path_min_linear_velocity", 0.08)
        self.declare_parameter("path_rotate_in_place_angle", 2.35)
        self.declare_parameter("path_full_speed_angle", 0.25)
        self.declare_parameter("path_slowdown_angle", 1.7)
        self.declare_parameter("warning_distance", 0.7)
        self.declare_parameter("stop_distance", 0.35)
        self.declare_parameter("goal_angle_gain", 1.2)
        self.declare_parameter("obstacle_avoidance_gain", 0.9)
        self.declare_parameter("control_rate", 10.0)
        self.declare_parameter("observation_timeout", 1.0)
        self.declare_parameter("scan_timeout", 0.5)
        self.declare_parameter("scan_front_angle_deg", 18.0)
        self.declare_parameter("scan_depth_percentile", 15.0)
        self.declare_parameter("scan_request_cooldown", 3.0)

        self.sector_count = int(self.get_parameter("sector_count").value)
        self.depth_min = float(self.get_parameter("depth_min").value)
        self.depth_max = float(self.get_parameter("depth_max").value)
        self.max_linear_velocity = float(self.get_parameter("max_linear_velocity").value)
        self.max_angular_velocity = float(self.get_parameter("max_angular_velocity").value)
        max_goal_distance = max(1e-3, float(self.get_parameter("max_goal_distance").value))
        goal_stop_distance = float(self.get_parameter("goal_stop_distance").value)
        self.goal_stop_distance = goal_stop_distance
        self.goal_stop_distance_norm = float(np.clip(goal_stop_distance / max_goal_distance, 0.0, 1.0))
        self.path_following_enabled = bool(self.get_parameter("path_following_enabled").value)
        self.path_lookahead_distance = float(self.get_parameter("path_lookahead_distance").value)
        self.path_timeout = float(self.get_parameter("path_timeout").value)
        self.path_heading_gain = float(self.get_parameter("path_heading_gain").value)
        self.path_obstacle_turn_gain = float(self.get_parameter("path_obstacle_turn_gain").value)
        self.path_min_linear_velocity = float(self.get_parameter("path_min_linear_velocity").value)
        self.path_rotate_in_place_angle = float(self.get_parameter("path_rotate_in_place_angle").value)
        self.path_full_speed_angle = float(self.get_parameter("path_full_speed_angle").value)
        self.path_slowdown_angle = float(self.get_parameter("path_slowdown_angle").value)
        self.base_frame = str(self.get_parameter("base_frame").value)
        self.tf_lookup_timeout = float(self.get_parameter("tf_lookup_timeout").value)
        self.warning_distance = float(self.get_parameter("warning_distance").value)
        self.stop_distance = float(self.get_parameter("stop_distance").value)
        self.observation_timeout = float(self.get_parameter("observation_timeout").value)
        self.scan_timeout = float(self.get_parameter("scan_timeout").value)
        self.scan_front_angle = np.deg2rad(float(self.get_parameter("scan_front_angle_deg").value))
        self.scan_depth_percentile = float(self.get_parameter("scan_depth_percentile").value)
        self.scan_request_cooldown = float(self.get_parameter("scan_request_cooldown").value)

        self.latest_observation: np.ndarray | None = None
        self.latest_observation_time = -1e9
        self.latest_goal: PoseStamped | None = None
        self.latest_path: Optional[Path] = None
        self.latest_path_time = -1e9
        self.odom_pose: Optional[Tuple[float, float, float]] = None
        self.latest_scan_clearance: Optional[Tuple[float, float, float, float]] = None
        self.latest_scan_time = -1e9
        self.stuck = False
        self.last_scan_request_sec = -1e9
        if tf2_ros is not None:
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        else:
            self.tf_buffer = None

        self.cmd_pub = self.create_publisher(
            Twist, str(self.get_parameter("rl_cmd_vel_topic").value), 10
        )
        self.policy_state_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("rl_policy_state_topic").value), 10
        )

        self.create_subscription(
            Float32MultiArray,
            str(self.get_parameter("observation_topic").value),
            self.observation_callback,
            10,
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("frontier_goal_topic").value),
            self.goal_callback,
            10,
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("user_goal_topic").value),
            self.goal_callback,
            10,
        )
        self.create_subscription(
            Path,
            str(self.get_parameter("global_plan_topic").value),
            self.path_callback,
            10,
        )
        self.create_subscription(
            Odometry,
            str(self.get_parameter("odom_topic").value),
            self.odom_callback,
            20,
        )
        self.create_subscription(
            LaserScan, str(self.get_parameter("scan_topic").value), self.scan_callback, 20
        )
        self.create_subscription(
            Float32MultiArray,
            str(self.get_parameter("head_swing_state_topic").value),
            self.head_state_callback,
            10,
        )
        self.create_subscription(
            Bool, str(self.get_parameter("stuck_status_topic").value), self.stuck_callback, 10
        )

        self.policy = self.create_policy()
        rate = float(self.get_parameter("control_rate").value)
        self.timer = self.create_timer(1.0 / max(rate, 1e-3), self.control_callback)
        self.get_logger().info(f"RL local planner ready with policy_type={self.get_parameter('policy_type').value}")

    def create_policy(self):
        policy_type = str(self.get_parameter("policy_type").value).lower()
        if policy_type == "rl":
            return RLPolicy(
                model_path=str(self.get_parameter("model_path").value),
                algorithm=str(self.get_parameter("rl_algorithm").value),
                sector_count=self.sector_count,
                max_linear_velocity=self.max_linear_velocity,
                max_angular_velocity=self.max_angular_velocity,
            )
        return HeuristicPolicy(
            sector_count=self.sector_count,
            depth_min=self.depth_min,
            depth_max=self.depth_max,
            max_linear_velocity=self.max_linear_velocity,
            max_angular_velocity=self.max_angular_velocity,
            warning_distance=float(self.get_parameter("warning_distance").value),
            stop_distance=float(self.get_parameter("stop_distance").value),
            goal_stop_distance_norm=self.goal_stop_distance_norm,
            goal_angle_gain=float(self.get_parameter("goal_angle_gain").value),
            obstacle_avoidance_gain=float(self.get_parameter("obstacle_avoidance_gain").value),
        )

    def observation_callback(self, msg: Float32MultiArray) -> None:
        self.latest_observation = np.array(msg.data, dtype=np.float32)
        self.latest_observation_time = self.now_sec()

    def goal_callback(self, msg: PoseStamped) -> None:
        self.latest_goal = msg

    def path_callback(self, msg: Path) -> None:
        self.latest_path = msg
        self.latest_path_time = self.now_sec()

    def odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.odom_pose = (p.x, p.y, yaw_from_quaternion(msg.pose.pose.orientation))

    def scan_callback(self, msg: LaserScan) -> None:
        angles = msg.angle_min + np.arange(len(msg.ranges), dtype=np.float32) * msg.angle_increment
        ranges = np.array(msg.ranges, dtype=np.float32)
        valid = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
        if not np.any(valid):
            return

        percentile = float(np.clip(self.scan_depth_percentile, 0.0, 50.0))
        front_mask = valid & (np.abs(angles) <= self.scan_front_angle)
        left_mask = valid & (angles > self.scan_front_angle)
        right_mask = valid & (angles < -self.scan_front_angle)
        front_min = (
            float(np.percentile(ranges[front_mask], percentile))
            if np.any(front_mask)
            else self.depth_max
        )
        left_clearance = (
            float(np.percentile(ranges[left_mask], percentile))
            if np.any(left_mask)
            else self.depth_max
        )
        right_clearance = (
            float(np.percentile(ranges[right_mask], percentile))
            if np.any(right_mask)
            else self.depth_max
        )
        front_region = np.abs(angles) <= self.scan_front_angle
        front_count = max(1, int(np.count_nonzero(front_region)))
        # LaserScan inf means "clear until range_max", not missing data. Only
        # NaN should lower confidence and request active perception.
        front_observed = front_region & ~np.isnan(ranges)
        front_valid_ratio = float(np.count_nonzero(front_observed) / front_count)
        self.latest_scan_clearance = (
            front_min,
            left_clearance,
            right_clearance,
            front_valid_ratio,
        )
        self.latest_scan_time = self.now_sec()

    def head_state_callback(self, msg: Float32MultiArray) -> None:
        del msg

    def stuck_callback(self, msg: Bool) -> None:
        self.stuck = bool(msg.data)

    def control_callback(self) -> None:
        now = self.now_sec()
        if (
            self.latest_observation is None
            or now - self.latest_observation_time > self.observation_timeout
            or self.latest_goal is None
        ):
            # Waiting for sensor data or a frontier goal is not a low-confidence
            # navigation state; do not ask active perception to scan while idle.
            self.publish_action(PolicyAction(0.0, 0.0, 0, 1.0))
            return

        if self.stuck:
            action = PolicyAction(0.0, 0.0, 3, 0.1)
        elif self.path_following_enabled and self.path_is_usable(now):
            action = self.path_following_action()
        else:
            action = self.policy.predict(self.latest_observation)

        if action.scan_action != 0 and now - self.last_scan_request_sec < self.scan_request_cooldown:
            action.scan_action = 0
        elif action.scan_action != 0:
            self.last_scan_request_sec = now

        self.publish_action(action)

    def publish_action(self, action: PolicyAction) -> None:
        cmd = Twist()
        cmd.linear.x = float(np.clip(action.linear_velocity, 0.0, self.max_linear_velocity))
        cmd.angular.z = float(np.clip(action.angular_velocity, -self.max_angular_velocity, self.max_angular_velocity))
        self.cmd_pub.publish(cmd)

        front_min_norm = 1.0
        goal_distance_norm = 1.0
        goal_angle_norm = 0.0
        if self.latest_observation is not None and self.latest_observation.size >= 3 * self.sector_count + 2:
            mins = self.latest_observation[: self.sector_count]
            center_width = max(2, self.sector_count // 5)
            start = (self.sector_count - center_width) // 2
            front_min_norm = float(np.min(mins[start : start + center_width]))
            goal_distance_norm = float(self.latest_observation[3 * self.sector_count])
            goal_angle_norm = float(self.latest_observation[3 * self.sector_count + 1])

        policy_state = Float32MultiArray()
        policy_state.data = [
            float(action.confidence),
            float(action.scan_action),
            goal_distance_norm,
            goal_angle_norm,
            front_min_norm,
        ]
        self.policy_state_pub.publish(policy_state)

    def path_is_usable(self, now: float) -> bool:
        return (
            self.latest_path is not None
            and self.robot_pose_in_path_frame() is not None
            and len(self.latest_path.poses) >= 2
            and now - self.latest_path_time <= self.path_timeout
        )

    def path_following_action(self) -> PolicyAction:
        assert self.latest_path is not None
        assert self.latest_observation is not None

        path_pose = self.robot_pose_in_path_frame()
        if path_pose is None:
            return PolicyAction(0.0, 0.0, 0, 0.2)
        robot_x, robot_y, robot_yaw = path_pose
        target = self.select_path_lookahead(robot_x, robot_y)
        if target is None:
            return PolicyAction(0.0, 0.0, 0, 0.8)

        goal_x, goal_y, final_x, final_y = target
        final_distance = math.hypot(final_x - robot_x, final_y - robot_y)
        if final_distance <= self.goal_stop_distance:
            return PolicyAction(0.0, 0.0, 0, 0.95)

        heading = math.atan2(goal_y - robot_y, goal_x - robot_x)
        heading_error = wrap_angle(heading - robot_yaw)
        min_front, left_clearance, right_clearance, front_valid_ratio = self.depth_clearance()

        angular = self.path_heading_gain * heading_error
        confidence = 0.85
        scan_action = 0

        if front_valid_ratio < 0.35:
            scan_action = 3
            confidence = 0.35

        if min_front < self.warning_distance:
            turn_direction = 1.0 if left_clearance >= right_clearance else -1.0
            proximity = 1.0 - (min_front - self.stop_distance) / max(
                self.warning_distance - self.stop_distance, 1e-3
            )
            angular += turn_direction * self.path_obstacle_turn_gain * float(np.clip(proximity, 0.0, 1.0))
            confidence = min(confidence, 0.5)

        angular = float(np.clip(angular, -self.max_angular_velocity, self.max_angular_velocity))

        if min_front < self.stop_distance:
            return PolicyAction(0.0, angular if abs(angular) > 0.1 else 0.5, scan_action, 0.25)

        abs_error = abs(heading_error)
        if abs_error >= self.path_rotate_in_place_angle:
            linear = 0.0
            return PolicyAction(linear, angular, scan_action, confidence)

        if abs_error <= self.path_full_speed_angle:
            angle_scale = 1.0
        else:
            angle_span = max(self.path_slowdown_angle - self.path_full_speed_angle, 1e-3)
            angle_scale = 1.0 - (abs_error - self.path_full_speed_angle) / angle_span
            angle_scale = float(np.clip(angle_scale, 0.20, 1.0))
        distance_scale = min(1.0, max(0.2, final_distance / max(self.path_lookahead_distance, 1e-3)))
        obstacle_scale = min(1.0, max(0.2, (min_front - self.stop_distance) / max(self.warning_distance, 1e-3)))
        linear = self.max_linear_velocity * angle_scale * distance_scale * obstacle_scale
        if final_distance > self.goal_stop_distance * 1.5 and min_front > self.warning_distance:
            linear = max(linear, self.path_min_linear_velocity)
        return PolicyAction(float(linear), angular, scan_action, confidence)

    def robot_pose_in_path_frame(self) -> Optional[Tuple[float, float, float]]:
        if self.latest_path is None:
            return None
        frame = self.latest_path.header.frame_id
        if not frame and self.latest_path.poses:
            frame = self.latest_path.poses[0].header.frame_id
        if not frame:
            frame = "odom"

        if self.tf_buffer is not None:
            try:
                tf = self.tf_buffer.lookup_transform(
                    frame,
                    self.base_frame,
                    Time(),
                    timeout=RclpyDuration(seconds=self.tf_lookup_timeout),
                )
                t = tf.transform.translation
                yaw = yaw_from_quaternion(tf.transform.rotation)
                return (t.x, t.y, yaw)
            except Exception as exc:
                self.get_logger().warn(
                    f"Waiting for TF {frame}->{self.base_frame} before following global plan: {exc}",
                    throttle_duration_sec=2.0,
                )

        if frame == "odom":
            return self.odom_pose
        return None

    def select_path_lookahead(self, robot_x: float, robot_y: float) -> Optional[Tuple[float, float, float, float]]:
        if self.latest_path is None or not self.latest_path.poses:
            return None
        poses = self.latest_path.poses
        distances = [
            math.hypot(pose.pose.position.x - robot_x, pose.pose.position.y - robot_y)
            for pose in poses
        ]
        nearest = int(np.argmin(distances))
        target_index = nearest
        for index in range(nearest, len(poses)):
            p = poses[index].pose.position
            if math.hypot(p.x - robot_x, p.y - robot_y) >= self.path_lookahead_distance:
                target_index = index
                break
        else:
            target_index = len(poses) - 1

        target_p = poses[target_index].pose.position
        final_p = poses[-1].pose.position
        return target_p.x, target_p.y, final_p.x, final_p.y

    def depth_clearance(self) -> Tuple[float, float, float, float]:
        if (
            self.latest_scan_clearance is not None
            and self.now_sec() - self.latest_scan_time <= self.scan_timeout
        ):
            return self.latest_scan_clearance

        assert self.latest_observation is not None
        mins_norm = self.latest_observation[: self.sector_count]
        valid = self.latest_observation[2 * self.sector_count : 3 * self.sector_count]
        depths = self.depth_min + np.clip(mins_norm, 0.0, 1.0) * (self.depth_max - self.depth_min)
        center_width = max(2, self.sector_count // 5)
        center_start = (self.sector_count - center_width) // 2
        center_end = center_start + center_width
        front = depths[center_start:center_end]
        left = depths[: self.sector_count // 2]
        right = depths[self.sector_count // 2 :]
        front_valid = valid[center_start:center_end]
        return (
            float(np.min(front)) if front.size else self.depth_max,
            float(np.mean(left)) if left.size else self.depth_max,
            float(np.mean(right)) if right.size else self.depth_max,
            float(np.mean(front_valid)) if front_valid.size else 1.0,
        )

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RLLocalPlannerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
