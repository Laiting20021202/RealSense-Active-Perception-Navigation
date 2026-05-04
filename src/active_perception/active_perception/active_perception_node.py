import math
from typing import List, Optional, Tuple

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.node import Node
from std_msgs.msg import Bool, Float64, Float32MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


ScanStep = Tuple[str, float]


class ActivePerceptionNode(Node):
    """Control head swing or base micro-rotation for RealSense active perception."""

    def __init__(self) -> None:
        super().__init__("active_perception_node")

        self.declare_parameter("mode", "base_scan")
        self.declare_parameter("head_swing_state_topic", "/head_swing_state")
        self.declare_parameter("scan_cmd_vel_topic", "/scan_cmd_vel")
        self.declare_parameter("camera_pan_cmd_topic", "/camera_pan_cmd")
        self.declare_parameter("camera_pan_trajectory_topic", "/camera_pan_joint_trajectory")
        self.declare_parameter("stuck_status_topic", "/stuck_status")
        self.declare_parameter("frontier_goal_topic", "/frontier_goal")
        self.declare_parameter("user_goal_topic", "/goal_pose")
        self.declare_parameter("rl_policy_state_topic", "/rl_policy_state")
        self.declare_parameter("observation_topic", "/rl_observation")
        self.declare_parameter("pan_joint_name", "camera_pan_joint")
        self.declare_parameter("scan_angle_limit_deg", 45.0)
        self.declare_parameter("base_scan_angle_deg", 15.0)
        self.declare_parameter("scan_speed", 0.45)
        self.declare_parameter("pan_scan_speed", 0.8)
        self.declare_parameter("scan_pause_time", 0.45)
        self.declare_parameter("periodic_scan_interval", 8.0)
        self.declare_parameter("scan_trigger_cooldown", 7.0)
        self.declare_parameter("enable_idle_periodic_scan", False)
        self.declare_parameter("require_goal_for_scan", True)
        self.declare_parameter("trigger_scan_on_stuck", False)
        self.declare_parameter("goal_timeout", 4.0)
        self.declare_parameter("startup_silence_time", 2.0)
        self.declare_parameter("low_confidence_threshold", 0.35)
        self.declare_parameter("front_uncertain_valid_ratio", 0.35)
        self.declare_parameter("front_sector_fraction", 0.25)
        self.declare_parameter("sector_count", 36)
        self.declare_parameter("timer_period", 0.05)

        self.mode = str(self.get_parameter("mode").value)
        self.pan_joint_name = str(self.get_parameter("pan_joint_name").value)
        self.scan_angle_limit = math.radians(float(self.get_parameter("scan_angle_limit_deg").value))
        self.base_scan_angle = math.radians(float(self.get_parameter("base_scan_angle_deg").value))
        self.scan_speed = abs(float(self.get_parameter("scan_speed").value))
        self.pan_scan_speed = abs(float(self.get_parameter("pan_scan_speed").value))
        self.scan_pause_time = float(self.get_parameter("scan_pause_time").value)
        self.periodic_scan_interval = float(self.get_parameter("periodic_scan_interval").value)
        self.scan_trigger_cooldown = float(self.get_parameter("scan_trigger_cooldown").value)
        self.enable_idle_periodic_scan = bool(self.get_parameter("enable_idle_periodic_scan").value)
        self.require_goal_for_scan = bool(self.get_parameter("require_goal_for_scan").value)
        self.trigger_scan_on_stuck = bool(self.get_parameter("trigger_scan_on_stuck").value)
        self.goal_timeout = float(self.get_parameter("goal_timeout").value)
        self.startup_silence_time = float(self.get_parameter("startup_silence_time").value)
        self.low_confidence_threshold = float(self.get_parameter("low_confidence_threshold").value)
        self.front_uncertain_valid_ratio = float(self.get_parameter("front_uncertain_valid_ratio").value)
        self.front_sector_fraction = float(self.get_parameter("front_sector_fraction").value)
        self.sector_count = max(1, int(self.get_parameter("sector_count").value))
        self.timer_period = float(self.get_parameter("timer_period").value)

        self.state_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("head_swing_state_topic").value), 10
        )
        self.scan_cmd_pub = self.create_publisher(
            Twist, str(self.get_parameter("scan_cmd_vel_topic").value), 10
        )
        self.pan_float_pub = self.create_publisher(
            Float64, str(self.get_parameter("camera_pan_cmd_topic").value), 10
        )
        self.pan_traj_pub = self.create_publisher(
            JointTrajectory, str(self.get_parameter("camera_pan_trajectory_topic").value), 10
        )

        self.create_subscription(
            Bool, str(self.get_parameter("stuck_status_topic").value), self.stuck_callback, 10
        )
        self.create_subscription(
            PoseStamped, str(self.get_parameter("frontier_goal_topic").value), self.goal_callback, 10
        )
        self.create_subscription(
            PoseStamped, str(self.get_parameter("user_goal_topic").value), self.goal_callback, 10
        )
        self.create_subscription(
            Float32MultiArray,
            str(self.get_parameter("rl_policy_state_topic").value),
            self.policy_state_callback,
            10,
        )
        self.create_subscription(
            Float32MultiArray,
            str(self.get_parameter("observation_topic").value),
            self.observation_callback,
            10,
        )

        self.is_scanning = False
        self.current_angle = 0.0
        self.scan_direction = 0.0
        self.sequence: List[ScanStep] = []
        self.phase_index = 0
        self.pause_remaining = 0.0
        self.last_tick = self.get_clock().now()
        self.startup_time_sec = self.now_sec()
        self.last_scan_start_sec = self.startup_time_sec
        self.scan_start_validity: Optional[float] = None
        self.information_gain_score = 0.0
        self.latest_front_valid_ratio = 1.0
        self.latest_average_validity = 1.0
        self.latest_policy_confidence = 1.0
        self.latest_scan_action = 0
        self.stuck = False
        self.latest_goal_stamp_sec = 0.0

        self.timer = self.create_timer(self.timer_period, self.timer_callback)
        self.get_logger().info(f"Active perception ready in mode='{self.mode}'")

    def stuck_callback(self, msg: Bool) -> None:
        self.stuck = bool(msg.data)
        if self.trigger_scan_on_stuck and self.stuck and not self.is_scanning:
            self.start_scan("both", "stuck")

    def goal_callback(self, msg: PoseStamped) -> None:
        self.latest_goal_stamp_sec = self.now_sec()

    def policy_state_callback(self, msg: Float32MultiArray) -> None:
        data = list(msg.data)
        if data:
            self.latest_policy_confidence = float(data[0])
        if len(data) > 1:
            self.latest_scan_action = int(round(float(data[1])))
        if not self.is_scanning and self.scan_allowed():
            if self.latest_scan_action == 1:
                self.start_scan("left", "policy_action")
            elif self.latest_scan_action == 2:
                self.start_scan("right", "policy_action")
            elif self.latest_scan_action == 3:
                self.start_scan("both", "policy_action")

    def observation_callback(self, msg: Float32MultiArray) -> None:
        data = np.array(msg.data, dtype=np.float32)
        expected = 3 * self.sector_count
        if data.size < expected:
            return
        valid = data[2 * self.sector_count : 3 * self.sector_count]
        center = max(1, int(round(self.sector_count * self.front_sector_fraction)))
        start = max(0, (self.sector_count - center) // 2)
        end = min(self.sector_count, start + center)
        self.latest_front_valid_ratio = float(np.mean(valid[start:end]))
        self.latest_average_validity = float(np.mean(valid))

        if self.is_scanning and self.scan_start_validity is not None:
            gain = self.latest_average_validity - self.scan_start_validity
            self.information_gain_score = float(np.clip(gain * 3.0, 0.0, 1.0))

    def timer_callback(self) -> None:
        now = self.get_clock().now()
        dt = max(0.0, (now - self.last_tick).nanoseconds * 1e-9)
        self.last_tick = now

        if not self.is_scanning:
            self.maybe_trigger_scan()
            self.publish_zero_scan_cmd()
            self.publish_state()
            return

        self.advance_sequence(dt)
        self.publish_state()

    def maybe_trigger_scan(self) -> None:
        now = self.now_sec()
        if now - self.startup_time_sec < self.startup_silence_time:
            return
        if not self.scan_allowed():
            return
        if self.latest_front_valid_ratio < self.front_uncertain_valid_ratio:
            self.start_scan("both", "uncertain_depth")
        elif self.latest_policy_confidence < self.low_confidence_threshold:
            self.start_scan("both", "low_policy_confidence")
        elif (
            self.periodic_scan_interval > 0.0
            and now - self.last_scan_start_sec > self.periodic_scan_interval
        ):
            self.start_scan("both", "periodic")

    def scan_allowed(self) -> bool:
        if self.stuck:
            return True
        if self.now_sec() - self.last_scan_start_sec < self.scan_trigger_cooldown:
            return False
        if not self.require_goal_for_scan:
            return True
        if self.has_recent_goal():
            return True
        return self.enable_idle_periodic_scan

    def has_recent_goal(self) -> bool:
        return self.latest_goal_stamp_sec > 0.0 and (
            self.now_sec() - self.latest_goal_stamp_sec
        ) <= self.goal_timeout

    def start_scan(self, direction: str, reason: str) -> None:
        if self.is_scanning:
            return
        limit = self.scan_angle_limit if self.mode == "pan_joint" else self.base_scan_angle
        self.sequence = self.build_sequence(direction, limit)
        self.phase_index = 0
        self.pause_remaining = 0.0
        self.current_angle = 0.0
        self.scan_direction = 0.0
        self.is_scanning = True
        self.scan_start_validity = self.latest_average_validity
        self.information_gain_score = 0.0
        self.last_scan_start_sec = self.now_sec()
        self.get_logger().info(f"Starting active perception scan: direction={direction}, reason={reason}")

    def build_sequence(self, direction: str, limit: float) -> List[ScanStep]:
        if direction == "left":
            return [("move", limit), ("pause", limit), ("move", 0.0)]
        if direction == "right":
            return [("move", -limit), ("pause", -limit), ("move", 0.0)]
        return [
            ("move", limit),
            ("pause", limit),
            ("move", -limit),
            ("pause", -limit),
            ("move", 0.0),
        ]

    def advance_sequence(self, dt: float) -> None:
        if self.phase_index >= len(self.sequence):
            self.finish_scan()
            return

        phase, target = self.sequence[self.phase_index]
        if phase == "pause":
            self.publish_motion_command(0.0)
            self.pause_remaining += dt
            if self.pause_remaining >= self.scan_pause_time:
                self.pause_remaining = 0.0
                self.phase_index += 1
            return

        speed = self.pan_scan_speed if self.mode == "pan_joint" else self.scan_speed
        error = target - self.current_angle
        if abs(error) < 0.02:
            self.current_angle = target
            self.publish_motion_command(0.0)
            self.phase_index += 1
            return

        direction = 1.0 if error > 0.0 else -1.0
        delta = direction * speed * dt
        if abs(delta) > abs(error):
            delta = error
        self.current_angle += delta
        self.scan_direction = direction
        self.publish_motion_command(direction * speed)

    def publish_motion_command(self, angular_velocity: float) -> None:
        if self.mode == "pan_joint":
            self.publish_zero_scan_cmd()
            self.publish_pan_command(self.current_angle)
            return

        msg = Twist()
        msg.angular.z = float(angular_velocity)
        self.scan_cmd_pub.publish(msg)

    def publish_pan_command(self, angle: float) -> None:
        cmd = Float64()
        cmd.data = float(angle)
        self.pan_float_pub.publish(cmd)

        traj = JointTrajectory()
        traj.header.stamp = self.get_clock().now().to_msg()
        traj.joint_names = [self.pan_joint_name]
        point = JointTrajectoryPoint()
        point.positions = [float(angle)]
        point.velocities = [self.pan_scan_speed]
        point.time_from_start = Duration(sec=0, nanosec=int(2.0e8))
        traj.points = [point]
        self.pan_traj_pub.publish(traj)

    def publish_zero_scan_cmd(self) -> None:
        self.scan_cmd_pub.publish(Twist())

    def finish_scan(self) -> None:
        self.is_scanning = False
        self.current_angle = 0.0
        self.scan_direction = 0.0
        self.sequence = []
        self.phase_index = 0
        self.pause_remaining = 0.0
        self.publish_zero_scan_cmd()
        if self.mode == "pan_joint":
            self.publish_pan_command(0.0)

    def publish_state(self) -> None:
        msg = Float32MultiArray()
        msg.data = [
            float(self.current_angle),
            float(self.scan_direction),
            1.0 if self.is_scanning else 0.0,
            float(self.phase_index),
            float(np.clip(self.information_gain_score, 0.0, 1.0)),
        ]
        self.state_pub.publish(msg)

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ActivePerceptionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
