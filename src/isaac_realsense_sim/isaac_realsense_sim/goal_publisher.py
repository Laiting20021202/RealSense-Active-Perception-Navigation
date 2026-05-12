import argparse
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from rclpy.utilities import remove_ros_args


def yaw_to_quaternion(yaw: float):
    qz = math.sin(yaw * 0.5)
    qw = math.cos(yaw * 0.5)
    return (0.0, 0.0, qz, qw)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Publish a PoseStamped goal to /goal_pose.")
    parser.add_argument("--x", type=float, required=True)
    parser.add_argument("--y", type=float, required=True)
    parser.add_argument("--z", type=float, default=0.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--frame-id", default="odom")
    parser.add_argument("--topic", default="/goal_pose")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--rate", type=float, default=5.0)
    return parser


def main(args=None) -> None:
    rclpy.init(args=args)
    cli_args = remove_ros_args(args=args)
    parsed = build_parser().parse_args(cli_args[1:] if cli_args and cli_args[0].endswith("goal_publisher") else cli_args)

    node = rclpy.create_node("goal_publisher")
    qos = QoSProfile(depth=1)
    qos.reliability = QoSReliabilityPolicy.RELIABLE
    qos.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
    pub = node.create_publisher(PoseStamped, parsed.topic, qos)

    msg = PoseStamped()
    msg.header.frame_id = parsed.frame_id
    msg.pose.position.x = parsed.x
    msg.pose.position.y = parsed.y
    msg.pose.position.z = parsed.z
    qx, qy, qz, qw = yaw_to_quaternion(parsed.yaw)
    msg.pose.orientation.x = qx
    msg.pose.orientation.y = qy
    msg.pose.orientation.z = qz
    msg.pose.orientation.w = qw

    period = 1.0 / max(parsed.rate, 0.1)
    count = max(1, parsed.repeat)
    for _ in range(count):
        msg.header.stamp = node.get_clock().now().to_msg()
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.01)
        time.sleep(period)

    node.get_logger().info(
        f"Published goal on {parsed.topic}: frame={parsed.frame_id}, "
        f"x={parsed.x:.2f}, y={parsed.y:.2f}, yaw={parsed.yaw:.2f}"
    )
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
