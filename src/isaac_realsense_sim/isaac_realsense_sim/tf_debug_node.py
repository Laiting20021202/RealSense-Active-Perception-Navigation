import math
from typing import Tuple

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster


def quat_from_rpy(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


class TFDebugNode(Node):
    """Publish the static transforms expected by the RealSense navigation stack."""

    def __init__(self) -> None:
        super().__init__("tf_debug_node")
        self.declare_parameter("publish_map_to_odom", True)
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("base_footprint_frame", "base_footprint")
        self.declare_parameter("camera_frame", "camera_link")
        self.declare_parameter("color_optical_frame", "camera_color_optical_frame")
        self.declare_parameter("depth_optical_frame", "camera_depth_optical_frame")
        self.declare_parameter("base_footprint_z", -0.06)
        self.declare_parameter("camera_x", 0.28)
        self.declare_parameter("camera_y", 0.0)
        self.declare_parameter("camera_z", 0.38)
        self.declare_parameter("camera_pitch_deg", -7.0)

        self.broadcaster = StaticTransformBroadcaster(self)
        self.publish_static_tree()
        self.create_timer(5.0, self.status_timer)

    def make_transform(
        self,
        parent: str,
        child: str,
        xyz: Tuple[float, float, float],
        rpy: Tuple[float, float, float],
    ) -> TransformStamped:
        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = parent
        msg.child_frame_id = child
        msg.transform.translation.x = float(xyz[0])
        msg.transform.translation.y = float(xyz[1])
        msg.transform.translation.z = float(xyz[2])
        qx, qy, qz, qw = quat_from_rpy(*rpy)
        msg.transform.rotation.x = qx
        msg.transform.rotation.y = qy
        msg.transform.rotation.z = qz
        msg.transform.rotation.w = qw
        return msg

    def publish_static_tree(self) -> None:
        map_frame = str(self.get_parameter("map_frame").value)
        odom_frame = str(self.get_parameter("odom_frame").value)
        base_frame = str(self.get_parameter("base_frame").value)
        base_footprint_frame = str(self.get_parameter("base_footprint_frame").value)
        camera_frame = str(self.get_parameter("camera_frame").value)
        color_frame = str(self.get_parameter("color_optical_frame").value)
        depth_frame = str(self.get_parameter("depth_optical_frame").value)
        pitch = math.radians(float(self.get_parameter("camera_pitch_deg").value))

        transforms = []
        if bool(self.get_parameter("publish_map_to_odom").value):
            transforms.append(self.make_transform(map_frame, odom_frame, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
        transforms.extend(
            [
                self.make_transform(
                    base_frame,
                    base_footprint_frame,
                    (0.0, 0.0, float(self.get_parameter("base_footprint_z").value)),
                    (0.0, 0.0, 0.0),
                ),
                self.make_transform(
                    base_frame,
                    camera_frame,
                    (
                        float(self.get_parameter("camera_x").value),
                        float(self.get_parameter("camera_y").value),
                        float(self.get_parameter("camera_z").value),
                    ),
                    (0.0, pitch, 0.0),
                ),
                self.make_transform(
                    camera_frame,
                    color_frame,
                    (0.0, 0.0, 0.0),
                    (-math.pi / 2.0, 0.0, -math.pi / 2.0),
                ),
                self.make_transform(
                    camera_frame,
                    depth_frame,
                    (0.0, 0.0, 0.0),
                    (-math.pi / 2.0, 0.0, -math.pi / 2.0),
                ),
            ]
        )
        self.broadcaster.sendTransform(transforms)
        self.get_logger().info("Published static map/odom/base/camera transforms.")

    def status_timer(self) -> None:
        self.publish_static_tree()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TFDebugNode()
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
