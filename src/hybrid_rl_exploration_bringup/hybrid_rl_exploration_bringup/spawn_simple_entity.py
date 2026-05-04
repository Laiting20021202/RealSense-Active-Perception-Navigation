import argparse
import math
import sys
from pathlib import Path

import rclpy
from gazebo_msgs.srv import SpawnEntity
from geometry_msgs.msg import Pose
from rclpy.node import Node
from rclpy.utilities import remove_ros_args


def quaternion_from_yaw(yaw: float):
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


class SimpleEntitySpawner(Node):
    """Small SpawnEntity client that avoids gazebo_ros/spawn_entity.py's lxml dependency."""

    def __init__(self, args) -> None:
        super().__init__("spawn_simple_entity")
        self.args = args
        self.client = self.create_client(SpawnEntity, "/spawn_entity")

    def run(self) -> int:
        if not self.client.wait_for_service(timeout_sec=self.args.timeout):
            self.get_logger().error("/spawn_entity service is not available.")
            return 1

        xml = Path(self.args.file).read_text(encoding="utf-8")
        pose = Pose()
        pose.position.x = self.args.x
        pose.position.y = self.args.y
        pose.position.z = self.args.z
        qx, qy, qz, qw = quaternion_from_yaw(self.args.yaw)
        pose.orientation.x = qx
        pose.orientation.y = qy
        pose.orientation.z = qz
        pose.orientation.w = qw

        request = SpawnEntity.Request()
        request.name = self.args.entity
        request.xml = xml
        request.robot_namespace = self.args.robot_namespace
        request.initial_pose = pose
        request.reference_frame = self.args.reference_frame

        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.args.timeout)
        if not future.done():
            self.get_logger().error("Timed out while calling /spawn_entity.")
            return 1
        response = future.result()
        if not response.success:
            self.get_logger().error(response.status_message)
            return 1
        self.get_logger().info(response.status_message)
        return 0


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Spawn a URDF/SDF entity in Gazebo.")
    parser.add_argument("--file", required=True)
    parser.add_argument("--entity", default="realsense_diffbot")
    parser.add_argument("--robot-namespace", default="")
    parser.add_argument("--reference-frame", default="world")
    parser.add_argument("--x", type=float, default=0.0)
    parser.add_argument("--y", type=float, default=0.0)
    parser.add_argument("--z", type=float, default=0.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser.parse_args(argv)


def main() -> None:
    argv = remove_ros_args(sys.argv)[1:]
    args = parse_args(argv)
    rclpy.init(args=sys.argv)
    node = SimpleEntitySpawner(args)
    try:
        raise SystemExit(node.run())
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
