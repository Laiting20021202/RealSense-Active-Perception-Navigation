import math
from typing import Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, String


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class ObservationDebugger(Node):
    """Publish compact debug values from the custom navigation observation."""

    def __init__(self) -> None:
        super().__init__("observation_debugger")
        self.declare_parameter("observation_topic", "/rl_observation")
        self.declare_parameter("goal_topic", "/goal_pose")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("sector_count", 36)
        self.declare_parameter("depth_min", 0.2)
        self.declare_parameter("depth_max", 8.0)
        self.declare_parameter("output_prefix", "/custom_nav")

        self.sector_count = int(self.get_parameter("sector_count").value)
        self.depth_min = float(self.get_parameter("depth_min").value)
        self.depth_max = float(self.get_parameter("depth_max").value)
        prefix = str(self.get_parameter("output_prefix").value).rstrip("/")

        self.min_depth_pub = self.create_publisher(Float32, f"{prefix}/min_depth", 10)
        self.front_depth_pub = self.create_publisher(Float32, f"{prefix}/front_min_depth", 10)
        self.goal_distance_pub = self.create_publisher(Float32, f"{prefix}/goal_distance", 10)
        self.goal_heading_pub = self.create_publisher(Float32, f"{prefix}/goal_heading", 10)
        self.summary_pub = self.create_publisher(String, f"{prefix}/observation_summary", 10)

        self.odom_pose: Optional[Tuple[float, float, float]] = None
        self.goal: Optional[PoseStamped] = None
        self.create_subscription(
            Float32MultiArray,
            str(self.get_parameter("observation_topic").value),
            self.observation_callback,
            10,
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("goal_topic").value),
            self.goal_callback,
            10,
        )
        self.create_subscription(
            Odometry,
            str(self.get_parameter("odom_topic").value),
            self.odom_callback,
            20,
        )
        self.create_timer(0.2, self.timer_callback)
        self.get_logger().info(f"Observation debugger publishing under {prefix}.")

    def observation_callback(self, msg: Float32MultiArray) -> None:
        data = np.array(msg.data, dtype=np.float32)
        if data.size < self.sector_count:
            return
        sectors = data[: self.sector_count]
        depths = self.depth_min + np.clip(sectors, 0.0, 1.0) * (self.depth_max - self.depth_min)
        center = max(2, self.sector_count // 5)
        start = max(0, (self.sector_count - center) // 2)
        front = depths[start : start + center]
        self.publish_float(self.min_depth_pub, float(np.min(depths)))
        self.publish_float(self.front_depth_pub, float(np.min(front)))
        summary = String()
        summary.data = f"min={float(np.min(depths)):.2f};front={float(np.min(front)):.2f};sectors={self.sector_count}"
        self.summary_pub.publish(summary)

    def goal_callback(self, msg: PoseStamped) -> None:
        self.goal = msg

    def odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.odom_pose = (p.x, p.y, yaw_from_quaternion(msg.pose.pose.orientation))

    def timer_callback(self) -> None:
        if self.odom_pose is None or self.goal is None:
            return
        rx, ry, yaw = self.odom_pose
        gx = self.goal.pose.position.x
        gy = self.goal.pose.position.y
        distance = math.hypot(gx - rx, gy - ry)
        heading = wrap_angle(math.atan2(gy - ry, gx - rx) - yaw)
        self.publish_float(self.goal_distance_pub, distance)
        self.publish_float(self.goal_heading_pub, heading)

    @staticmethod
    def publish_float(pub, value: float) -> None:
        msg = Float32()
        msg.data = float(value)
        pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ObservationDebugger()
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
