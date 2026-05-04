import math
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32MultiArray, String
from std_srvs.srv import Trigger


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class RecoveryManagerNode(Node):
    """Detect stuck conditions and run a conservative recovery state machine."""

    NORMAL = "NORMAL"
    STUCK_DETECTED = "STUCK_DETECTED"
    STOP = "STOP"
    BACKUP = "BACKUP"
    ROTATE_SCAN = "ROTATE_SCAN"
    REQUEST_NEW_FRONTIER = "REQUEST_NEW_FRONTIER"

    def __init__(self) -> None:
        super().__init__("recovery_manager_node")

        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("rl_cmd_vel_topic", "/rl_cmd_vel")
        self.declare_parameter("observation_topic", "/rl_observation")
        self.declare_parameter("scan_topic", "/depth_scan")
        self.declare_parameter("frontier_goal_topic", "/frontier_goal")
        self.declare_parameter("stuck_status_topic", "/stuck_status")
        self.declare_parameter("recovery_state_topic", "/recovery_state")
        self.declare_parameter("recovery_cmd_vel_topic", "/recovery_cmd_vel")
        self.declare_parameter("blacklist_frontier_topic", "/blacklist_frontier")
        self.declare_parameter("request_new_frontier_service", "/request_new_frontier")
        self.declare_parameter("sector_count", 36)
        self.declare_parameter("depth_min", 0.2)
        self.declare_parameter("depth_max", 5.0)
        self.declare_parameter("blocked_distance", 0.32)
        self.declare_parameter("side_blocked_distance", 0.55)
        self.declare_parameter("blocked_time_threshold", 1.0)
        self.declare_parameter("stuck_time_threshold", 4.0)
        self.declare_parameter("stuck_distance_threshold", 0.08)
        self.declare_parameter("min_command_velocity", 0.05)
        self.declare_parameter("max_angular_for_stuck_check", 0.35)
        self.declare_parameter("scan_timeout", 0.5)
        self.declare_parameter("scan_front_angle_deg", 18.0)
        self.declare_parameter("scan_depth_percentile", 15.0)
        self.declare_parameter("stop_duration", 0.5)
        self.declare_parameter("backup_duration", 1.2)
        self.declare_parameter("backup_velocity", -0.12)
        self.declare_parameter("rotate_scan_duration", 2.4)
        self.declare_parameter("rotate_scan_velocity", 0.55)
        self.declare_parameter("cooldown_duration", 2.0)
        self.declare_parameter("timer_period", 0.1)

        self.sector_count = int(self.get_parameter("sector_count").value)
        self.depth_min = float(self.get_parameter("depth_min").value)
        self.depth_max = float(self.get_parameter("depth_max").value)
        self.blocked_distance = float(self.get_parameter("blocked_distance").value)
        self.side_blocked_distance = float(self.get_parameter("side_blocked_distance").value)
        self.blocked_time_threshold = float(self.get_parameter("blocked_time_threshold").value)
        self.stuck_time_threshold = float(self.get_parameter("stuck_time_threshold").value)
        self.stuck_distance_threshold = float(self.get_parameter("stuck_distance_threshold").value)
        self.min_command_velocity = float(self.get_parameter("min_command_velocity").value)
        self.max_angular_for_stuck_check = float(self.get_parameter("max_angular_for_stuck_check").value)
        self.scan_timeout = float(self.get_parameter("scan_timeout").value)
        self.scan_front_angle = np.deg2rad(float(self.get_parameter("scan_front_angle_deg").value))
        self.scan_depth_percentile = float(self.get_parameter("scan_depth_percentile").value)
        self.stop_duration = float(self.get_parameter("stop_duration").value)
        self.backup_duration = float(self.get_parameter("backup_duration").value)
        self.backup_velocity = float(self.get_parameter("backup_velocity").value)
        self.rotate_scan_duration = float(self.get_parameter("rotate_scan_duration").value)
        self.rotate_scan_velocity = float(self.get_parameter("rotate_scan_velocity").value)
        self.cooldown_duration = float(self.get_parameter("cooldown_duration").value)

        self.stuck_pub = self.create_publisher(
            Bool, str(self.get_parameter("stuck_status_topic").value), 10
        )
        self.state_pub = self.create_publisher(
            String, str(self.get_parameter("recovery_state_topic").value), 10
        )
        self.cmd_pub = self.create_publisher(
            Twist, str(self.get_parameter("recovery_cmd_vel_topic").value), 10
        )
        self.blacklist_pub = self.create_publisher(
            PoseStamped, str(self.get_parameter("blacklist_frontier_topic").value), 10
        )

        self.create_subscription(
            Odometry, str(self.get_parameter("odom_topic").value), self.odom_callback, 20
        )
        self.create_subscription(
            Twist, str(self.get_parameter("rl_cmd_vel_topic").value), self.cmd_callback, 20
        )
        self.create_subscription(
            Float32MultiArray,
            str(self.get_parameter("observation_topic").value),
            self.observation_callback,
            20,
        )
        self.create_subscription(
            LaserScan, str(self.get_parameter("scan_topic").value), self.scan_callback, 20
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("frontier_goal_topic").value),
            self.frontier_goal_callback,
            10,
        )

        self.request_client = self.create_client(
            Trigger, str(self.get_parameter("request_new_frontier_service").value)
        )

        self.pose_history: Deque[Tuple[float, float, float]] = deque()
        self.latest_pose: Optional[Tuple[float, float, float]] = None
        self.latest_cmd = Twist()
        self.latest_cmd_time = -1e9
        self.latest_frontier_goal: Optional[PoseStamped] = None
        self.front_min_depth = self.depth_max
        self.left_min_depth = self.depth_max
        self.right_min_depth = self.depth_max
        self.scan_depth_time = -1e9
        self.blocked_since_sec: Optional[float] = None
        self.recovery_turn_direction = 1.0
        self.state = self.NORMAL
        self.state_start_sec = self.now_sec()
        self.last_recovery_end_sec = -1e9
        self.request_sent = False

        period = float(self.get_parameter("timer_period").value)
        self.timer = self.create_timer(period, self.timer_callback)
        self.get_logger().info("Recovery manager ready.")

    def odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        now = self.now_sec()
        self.latest_pose = (p.x, p.y, yaw)
        self.pose_history.append((now, p.x, p.y))
        while self.pose_history and now - self.pose_history[0][0] > self.stuck_time_threshold:
            self.pose_history.popleft()

    def cmd_callback(self, msg: Twist) -> None:
        self.latest_cmd = msg
        self.latest_cmd_time = self.now_sec()

    def observation_callback(self, msg: Float32MultiArray) -> None:
        if self.now_sec() - self.scan_depth_time <= self.scan_timeout:
            return
        data = np.array(msg.data, dtype=np.float32)
        if data.size < self.sector_count:
            return
        mins_norm = data[: self.sector_count]
        center_width = max(2, self.sector_count // 5)
        start = (self.sector_count - center_width) // 2
        min_norm = float(np.min(mins_norm[start : start + center_width]))
        depths = self.depth_min + np.clip(mins_norm, 0.0, 1.0) * (self.depth_max - self.depth_min)
        self.front_min_depth = self.depth_min + min_norm * (self.depth_max - self.depth_min)
        self.left_min_depth = float(np.min(depths[: self.sector_count // 2]))
        self.right_min_depth = float(np.min(depths[self.sector_count // 2 :]))

    def scan_callback(self, msg: LaserScan) -> None:
        angles = msg.angle_min + np.arange(len(msg.ranges), dtype=np.float32) * msg.angle_increment
        ranges = np.array(msg.ranges, dtype=np.float32)
        valid = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
        if not np.any(valid):
            return

        percentile = float(np.clip(self.scan_depth_percentile, 0.0, 50.0))
        front = valid & (np.abs(angles) <= self.scan_front_angle)
        left = valid & (angles > self.scan_front_angle)
        right = valid & (angles < -self.scan_front_angle)
        if np.any(front):
            self.front_min_depth = float(np.percentile(ranges[front], percentile))
        else:
            self.front_min_depth = self.depth_max
        self.left_min_depth = float(np.percentile(ranges[left], percentile)) if np.any(left) else self.depth_max
        self.right_min_depth = float(np.percentile(ranges[right], percentile)) if np.any(right) else self.depth_max
        self.scan_depth_time = self.now_sec()

    def frontier_goal_callback(self, msg: PoseStamped) -> None:
        self.latest_frontier_goal = msg

    def timer_callback(self) -> None:
        if self.state == self.NORMAL:
            if self.in_cooldown():
                self.publish_status(False, self.NORMAL, Twist())
                return
            if self.detect_stuck_or_blocked():
                self.transition(self.STUCK_DETECTED)
            else:
                self.publish_status(False, self.NORMAL, Twist())
                return

        if self.state == self.STUCK_DETECTED:
            self.transition(self.STOP)

        elapsed = self.now_sec() - self.state_start_sec
        cmd = Twist()
        if self.state == self.STOP:
            if elapsed >= self.stop_duration:
                self.transition(self.BACKUP)
        elif self.state == self.BACKUP:
            cmd.linear.x = self.backup_velocity
            if elapsed >= self.backup_duration:
                self.transition(self.ROTATE_SCAN)
        elif self.state == self.ROTATE_SCAN:
            cmd.angular.z = self.recovery_turn_direction * self.rotate_scan_velocity
            if elapsed >= self.rotate_scan_duration:
                self.transition(self.REQUEST_NEW_FRONTIER)
        elif self.state == self.REQUEST_NEW_FRONTIER:
            self.publish_blacklist()
            self.call_request_new_frontier_once()
            self.transition(self.NORMAL)
            self.last_recovery_end_sec = self.now_sec()
            cmd = Twist()

        self.publish_status(True, self.state, cmd)

    def detect_stuck_or_blocked(self) -> bool:
        now = self.now_sec()
        cmd_recent = now - self.latest_cmd_time < 1.0
        cmd_forward = cmd_recent and self.latest_cmd.linear.x > self.min_command_velocity
        front_blocked = self.front_min_depth < self.blocked_distance
        dead_end_like = (
            front_blocked
            and self.left_min_depth < self.side_blocked_distance
            and self.right_min_depth < self.side_blocked_distance
        )
        if front_blocked and cmd_forward:
            if self.blocked_since_sec is None:
                self.blocked_since_sec = now
            blocked_duration = now - self.blocked_since_sec
            if dead_end_like or blocked_duration >= self.blocked_time_threshold:
                self.get_logger().warn(
                    "Blocked/dead-end recovery: "
                    f"front={self.front_min_depth:.2f} left={self.left_min_depth:.2f} "
                    f"right={self.right_min_depth:.2f} duration={blocked_duration:.1f}s",
                    throttle_duration_sec=1.0,
                )
                return True
        else:
            self.blocked_since_sec = None

        cmd_active = (
            cmd_recent
            and self.latest_cmd.linear.x > self.min_command_velocity
            and abs(self.latest_cmd.angular.z) < self.max_angular_for_stuck_check
        )
        blocked = cmd_active and self.front_min_depth < self.blocked_distance
        if blocked:
            self.get_logger().warn(
                f"Blocked by depth obstacle: front_min={self.front_min_depth:.2f} m",
                throttle_duration_sec=1.0,
            )
            return True

        if not cmd_active or len(self.pose_history) < 2:
            self.reset_pose_history_to_latest()
            return False
        duration = self.pose_history[-1][0] - self.pose_history[0][0]
        if duration < self.stuck_time_threshold * 0.8:
            return False
        distance = math.hypot(
            self.pose_history[-1][1] - self.pose_history[0][1],
            self.pose_history[-1][2] - self.pose_history[0][2],
        )
        if distance < self.stuck_distance_threshold:
            self.get_logger().warn(
                f"Stuck detected: moved {distance:.3f} m in {duration:.1f} s",
                throttle_duration_sec=1.0,
            )
            return True
        return False

    def reset_pose_history_to_latest(self) -> None:
        if self.latest_pose is None:
            self.pose_history.clear()
            return
        now = self.now_sec()
        x, y, _ = self.latest_pose
        self.pose_history.clear()
        self.pose_history.append((now, x, y))

    def transition(self, new_state: str) -> None:
        if new_state == self.STUCK_DETECTED:
            self.recovery_turn_direction = 1.0 if self.left_min_depth >= self.right_min_depth else -1.0
        self.state = new_state
        self.state_start_sec = self.now_sec()
        if new_state == self.REQUEST_NEW_FRONTIER:
            self.request_sent = False
        if new_state == self.NORMAL:
            self.blocked_since_sec = None
        self.get_logger().info(f"Recovery state -> {new_state}")

    def publish_blacklist(self) -> None:
        if self.latest_frontier_goal is not None:
            self.blacklist_pub.publish(self.latest_frontier_goal)

    def call_request_new_frontier_once(self) -> None:
        if self.request_sent:
            return
        self.request_sent = True
        if not self.request_client.service_is_ready():
            self.get_logger().warn("Frontier request service is not ready.")
            return
        future = self.request_client.call_async(Trigger.Request())
        future.add_done_callback(lambda _: None)

    def publish_status(self, stuck: bool, state: str, cmd: Twist) -> None:
        stuck_msg = Bool()
        stuck_msg.data = bool(stuck)
        self.stuck_pub.publish(stuck_msg)
        state_msg = String()
        state_msg.data = state
        self.state_pub.publish(state_msg)
        self.cmd_pub.publish(cmd)

    def in_cooldown(self) -> bool:
        return self.now_sec() - self.last_recovery_end_sec < self.cooldown_duration

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RecoveryManagerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
