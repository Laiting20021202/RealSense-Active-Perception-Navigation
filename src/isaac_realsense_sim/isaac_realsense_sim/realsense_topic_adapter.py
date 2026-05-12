import copy
from dataclasses import dataclass
from typing import Type

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2


@dataclass
class RelaySpec:
    name: str
    msg_type: Type
    input_param: str
    output_param: str
    frame_param: str


class RealSenseTopicAdapter(Node):
    """Relay Isaac camera topics to RealSense ROS wrapper-style names.

    The node is intentionally a relay, not a processor. It fixes common Isaac
    bridge integration issues: topic naming, sensor-data QoS, and frame_id
    mismatch. If input and output are identical, that relay is skipped.
    """

    SPECS = [
        RelaySpec("color_image", Image, "color_image_in", "color_image_out", "color_frame_id"),
        RelaySpec("color_info", CameraInfo, "color_info_in", "color_info_out", "color_frame_id"),
        RelaySpec("depth_image", Image, "depth_image_in", "depth_image_out", "depth_frame_id"),
        RelaySpec("depth_info", CameraInfo, "depth_info_in", "depth_info_out", "depth_frame_id"),
        RelaySpec("points", PointCloud2, "points_in", "points_out", "points_frame_id"),
        RelaySpec(
            "aligned_depth",
            Image,
            "aligned_depth_in",
            "aligned_depth_out",
            "color_frame_id",
        ),
        RelaySpec(
            "aligned_depth_info",
            CameraInfo,
            "aligned_depth_info_in",
            "aligned_depth_info_out",
            "color_frame_id",
        ),
    ]

    def __init__(self) -> None:
        super().__init__("realsense_topic_adapter")
        defaults = {
            "color_image_in": "/isaac/camera/color/image_raw",
            "color_image_out": "/camera/color/image_raw",
            "color_info_in": "/isaac/camera/color/camera_info",
            "color_info_out": "/camera/color/camera_info",
            "depth_image_in": "/isaac/camera/depth/image_rect_raw",
            "depth_image_out": "/camera/depth/image_rect_raw",
            "depth_info_in": "/isaac/camera/depth/camera_info",
            "depth_info_out": "/camera/depth/camera_info",
            "points_in": "/isaac/camera/depth/color/points",
            "points_out": "/camera/depth/color/points",
            "aligned_depth_in": "/camera/depth/image_rect_raw",
            "aligned_depth_out": "/camera/aligned_depth_to_color/image_raw",
            "aligned_depth_info_in": "/camera/color/camera_info",
            "aligned_depth_info_out": "/camera/aligned_depth_to_color/camera_info",
            "color_frame_id": "camera_color_optical_frame",
            "depth_frame_id": "camera_depth_optical_frame",
            "points_frame_id": "camera_depth_optical_frame",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        sensor_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        self.publishers = {}
        for spec in self.SPECS:
            input_topic = str(self.get_parameter(spec.input_param).value)
            output_topic = str(self.get_parameter(spec.output_param).value)
            frame_id = str(self.get_parameter(spec.frame_param).value)
            if not input_topic or not output_topic or input_topic == output_topic:
                continue
            pub = self.create_publisher(spec.msg_type, output_topic, sensor_qos)
            self.publishers[spec.name] = (pub, frame_id)
            self.create_subscription(
                spec.msg_type,
                input_topic,
                lambda msg, relay_name=spec.name: self.relay_callback(relay_name, msg),
                sensor_qos,
            )
            self.get_logger().info(f"Relaying {input_topic} -> {output_topic} ({frame_id})")

    def relay_callback(self, relay_name: str, msg) -> None:
        pub, frame_id = self.publishers[relay_name]
        out = copy.copy(msg)
        out.header = copy.copy(msg.header)
        if frame_id:
            out.header.frame_id = frame_id
        pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RealSenseTopicAdapter()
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
