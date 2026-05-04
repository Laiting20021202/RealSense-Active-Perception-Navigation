import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray, String


class SafetyFilterNode(Node):
    """Command arbiter and depth-based safety filter."""

    def __init__(self) -> None:
        super().__init__("safety_filter_node")

        self.declare_parameter("rl_cmd_vel_topic", "/rl_cmd_vel")
        self.declare_parameter("scan_cmd_vel_topic", "/scan_cmd_vel")
        self.declare_parameter("recovery_cmd_vel_topic", "/recovery_cmd_vel")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("observation_topic", "/rl_observation")
        self.declare_parameter("scan_topic", "/depth_scan")
        self.declare_parameter("head_swing_state_topic", "/head_swing_state")
        self.declare_parameter("recovery_state_topic", "/recovery_state")
        self.declare_parameter("safety_state_topic", "/safety_filter_state")
        self.declare_parameter("sector_count", 36)
        self.declare_parameter("depth_min", 0.2)
        self.declare_parameter("depth_max", 5.0)
        self.declare_parameter("stop_distance", 0.35)
        self.declare_parameter("warning_distance", 0.7)
        self.declare_parameter("hard_stop_distance", 0.28)
        self.declare_parameter("side_warning_distance", 0.42)
        self.declare_parameter("max_linear_velocity", 0.4)
        self.declare_parameter("max_angular_velocity", 1.0)
        self.declare_parameter("command_timeout", 0.5)
        self.declare_parameter("scan_timeout", 0.5)
        self.declare_parameter("scan_front_angle_deg", 18.0)
        self.declare_parameter("scan_side_angle_deg", 80.0)
        self.declare_parameter("scan_depth_percentile", 15.0)
        self.declare_parameter("emergency_turn_speed", 0.9)
        self.declare_parameter("control_rate", 20.0)

        self.sector_count = int(self.get_parameter("sector_count").value)
        self.depth_min = float(self.get_parameter("depth_min").value)
        self.depth_max = float(self.get_parameter("depth_max").value)
        self.stop_distance = float(self.get_parameter("stop_distance").value)
        self.warning_distance = float(self.get_parameter("warning_distance").value)
        self.hard_stop_distance = float(self.get_parameter("hard_stop_distance").value)
        self.side_warning_distance = float(self.get_parameter("side_warning_distance").value)
        self.max_linear_velocity = float(self.get_parameter("max_linear_velocity").value)
        self.max_angular_velocity = float(self.get_parameter("max_angular_velocity").value)
        self.command_timeout = float(self.get_parameter("command_timeout").value)
        self.scan_timeout = float(self.get_parameter("scan_timeout").value)
        self.scan_front_angle = np.deg2rad(float(self.get_parameter("scan_front_angle_deg").value))
        self.scan_side_angle = np.deg2rad(float(self.get_parameter("scan_side_angle_deg").value))
        self.scan_depth_percentile = float(self.get_parameter("scan_depth_percentile").value)
        self.emergency_turn_speed = float(self.get_parameter("emergency_turn_speed").value)

        self.cmd_pub = self.create_publisher(Twist, str(self.get_parameter("cmd_vel_topic").value), 10)
        self.state_pub = self.create_publisher(
            String, str(self.get_parameter("safety_state_topic").value), 10
        )

        self.create_subscription(Twist, str(self.get_parameter("rl_cmd_vel_topic").value), self.rl_cmd_callback, 10)
        self.create_subscription(
            Twist, str(self.get_parameter("scan_cmd_vel_topic").value), self.scan_cmd_callback, 10
        )
        self.create_subscription(
            Twist,
            str(self.get_parameter("recovery_cmd_vel_topic").value),
            self.recovery_cmd_callback,
            10,
        )
        self.create_subscription(
            Float32MultiArray,
            str(self.get_parameter("observation_topic").value),
            self.observation_callback,
            10,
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
            String,
            str(self.get_parameter("recovery_state_topic").value),
            self.recovery_state_callback,
            10,
        )

        self.rl_cmd = Twist()
        self.scan_cmd = Twist()
        self.recovery_cmd = Twist()
        self.rl_time = -1e9
        self.scan_time = -1e9
        self.recovery_time = -1e9
        self.front_min_depth = self.depth_max
        self.left_min_depth = self.depth_max
        self.right_min_depth = self.depth_max
        self.overall_min_depth = self.depth_max
        self.scan_depth_time = -1e9
        self.is_scanning = False
        self.recovery_state = "NORMAL"

        rate = float(self.get_parameter("control_rate").value)
        self.timer = self.create_timer(1.0 / max(rate, 1e-3), self.timer_callback)
        self.get_logger().info("Safety filter ready.")

    def rl_cmd_callback(self, msg: Twist) -> None:
        self.rl_cmd = msg
        self.rl_time = self.now_sec()

    def scan_cmd_callback(self, msg: Twist) -> None:
        self.scan_cmd = msg
        self.scan_time = self.now_sec()

    def recovery_cmd_callback(self, msg: Twist) -> None:
        self.recovery_cmd = msg
        self.recovery_time = self.now_sec()

    def observation_callback(self, msg: Float32MultiArray) -> None:
        if self.now_sec() - self.scan_depth_time <= self.scan_timeout:
            return
        data = np.array(msg.data, dtype=np.float32)
        if data.size < self.sector_count:
            return
        center_width = max(2, self.sector_count // 5)
        start = (self.sector_count - center_width) // 2
        min_norm = float(np.min(data[start : start + center_width]))
        self.front_min_depth = self.depth_min + min_norm * (self.depth_max - self.depth_min)

    def scan_callback(self, msg: LaserScan) -> None:
        angles = msg.angle_min + np.arange(len(msg.ranges), dtype=np.float32) * msg.angle_increment
        ranges = np.array(msg.ranges, dtype=np.float32)
        valid = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
        front = valid & (np.abs(angles) <= self.scan_front_angle)
        if np.any(front):
            percentile = float(np.clip(self.scan_depth_percentile, 0.0, 50.0))
            self.front_min_depth = float(np.percentile(ranges[front], percentile))
        else:
            self.front_min_depth = self.depth_max
        left = valid & (angles > self.scan_front_angle) & (angles <= self.scan_side_angle)
        right = valid & (angles < -self.scan_front_angle) & (angles >= -self.scan_side_angle)
        self.left_min_depth = float(np.min(ranges[left])) if np.any(left) else self.depth_max
        self.right_min_depth = float(np.min(ranges[right])) if np.any(right) else self.depth_max
        self.overall_min_depth = float(np.min(ranges[valid])) if np.any(valid) else self.depth_max
        self.scan_depth_time = self.now_sec()

    def head_state_callback(self, msg: Float32MultiArray) -> None:
        data = list(msg.data)
        self.is_scanning = len(data) > 2 and data[2] > 0.5

    def recovery_state_callback(self, msg: String) -> None:
        self.recovery_state = msg.data

    def timer_callback(self) -> None:
        now = self.now_sec()
        source = "rl"
        cmd = self.rl_cmd if now - self.rl_time < self.command_timeout else Twist()

        if self.recovery_state != "NORMAL" and now - self.recovery_time < self.command_timeout:
            cmd = self.recovery_cmd
            source = "recovery"
        elif self.is_scanning and now - self.scan_time < self.command_timeout:
            cmd = self.scan_cmd
            source = "active_scan"

        filtered, safety_state = self.apply_depth_filter(cmd)
        filtered.linear.x = float(np.clip(filtered.linear.x, -0.2, self.max_linear_velocity))
        filtered.angular.z = float(np.clip(filtered.angular.z, -self.max_angular_velocity, self.max_angular_velocity))
        self.cmd_pub.publish(filtered)

        state = String()
        state.data = (
            f"{source}:{safety_state}:front={self.front_min_depth:.2f}:"
            f"left={self.left_min_depth:.2f}:right={self.right_min_depth:.2f}:"
            f"min={self.overall_min_depth:.2f}"
        )
        self.state_pub.publish(state)

    def apply_depth_filter(self, cmd: Twist) -> tuple[Twist, str]:
        filtered = Twist()
        filtered.linear.x = cmd.linear.x
        filtered.linear.y = cmd.linear.y
        filtered.linear.z = cmd.linear.z
        filtered.angular.x = cmd.angular.x
        filtered.angular.y = cmd.angular.y
        filtered.angular.z = cmd.angular.z

        if self.overall_min_depth < self.hard_stop_distance:
            filtered.linear.x = 0.0
            turn = 1.0 if self.left_min_depth >= self.right_min_depth else -1.0
            filtered.angular.z = turn * max(abs(filtered.angular.z), self.emergency_turn_speed)
            return filtered, "emergency_turn"

        if self.front_min_depth < self.stop_distance and filtered.linear.x > 0.0:
            filtered.linear.x = 0.0
            if abs(filtered.angular.z) < 0.1:
                turn = 1.0 if self.left_min_depth >= self.right_min_depth else -1.0
                filtered.angular.z = turn * self.emergency_turn_speed
            return filtered, "stop_front"

        if self.front_min_depth < self.warning_distance and filtered.linear.x > 0.0:
            scale = (self.front_min_depth - self.stop_distance) / max(
                self.warning_distance - self.stop_distance, 1e-3
            )
            filtered.linear.x *= float(np.clip(scale, 0.0, 1.0))
            if abs(filtered.angular.z) < 0.05:
                turn = 1.0 if self.left_min_depth >= self.right_min_depth else -1.0
                filtered.angular.z = turn * 0.35
            return filtered, "slow_front"

        if filtered.angular.z > 0.0 and self.left_min_depth < self.side_warning_distance:
            filtered.linear.x = min(filtered.linear.x, 0.05)
            filtered.angular.z = min(filtered.angular.z, 0.2)
            return filtered, "slow_left_clearance"

        if filtered.angular.z < 0.0 and self.right_min_depth < self.side_warning_distance:
            filtered.linear.x = min(filtered.linear.x, 0.05)
            filtered.angular.z = max(filtered.angular.z, -0.2)
            return filtered, "slow_right_clearance"

        return filtered, "pass"

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SafetyFilterNode()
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
