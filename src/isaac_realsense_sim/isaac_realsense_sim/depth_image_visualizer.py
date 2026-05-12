import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image


class DepthImageVisualizer(Node):
    """Publish an RViz-friendly 8-bit depth preview from a raw depth image."""

    def __init__(self) -> None:
        super().__init__("depth_image_visualizer")
        self.declare_parameter("input_topic", "/camera/depth/image_rect_raw")
        self.declare_parameter("output_topic", "/camera/depth/image_rect_vis")
        self.declare_parameter("range_min", 0.2)
        self.declare_parameter("range_max", 8.0)
        self.declare_parameter("invert", True)

        self.range_min = float(self.get_parameter("range_min").value)
        self.range_max = float(self.get_parameter("range_max").value)
        self.invert = bool(self.get_parameter("invert").value)
        self.output_topic = str(self.get_parameter("output_topic").value)

        sensor_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=3,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self.pub = self.create_publisher(Image, self.output_topic, 3)
        self.create_subscription(
            Image,
            str(self.get_parameter("input_topic").value),
            self.depth_callback,
            sensor_qos,
        )
        self.get_logger().info(
            f"Depth visualizer ready: {self.get_parameter('input_topic').value} -> {self.output_topic}"
        )

    def depth_callback(self, msg: Image) -> None:
        try:
            depth_m = self.depth_to_meters(msg)
        except Exception as exc:
            self.get_logger().warn(f"Failed to convert depth image: {exc}", throttle_duration_sec=5.0)
            return

        valid = np.isfinite(depth_m) & (depth_m >= self.range_min) & (depth_m <= self.range_max)
        span = max(self.range_max - self.range_min, 1e-6)
        normalized = np.clip((depth_m - self.range_min) / span, 0.0, 1.0)
        if self.invert:
            normalized = 1.0 - normalized
        image = np.zeros(depth_m.shape, dtype=np.uint8)
        image[valid] = (normalized[valid] * 255.0).astype(np.uint8)

        out = Image()
        out.header = msg.header
        out.height = msg.height
        out.width = msg.width
        out.encoding = "mono8"
        out.is_bigendian = 0
        out.step = int(msg.width)
        out.data = image.tobytes()
        self.pub.publish(out)

    @staticmethod
    def depth_to_meters(msg: Image) -> np.ndarray:
        encoding = msg.encoding.upper()
        endian = ">" if msg.is_bigendian else "<"

        if encoding in ("32FC1", "TYPE_32FC1"):
            return np.frombuffer(msg.data, dtype=endian + "f4").reshape((msg.height, msg.width)).astype(np.float32)
        if encoding in ("16UC1", "TYPE_16UC1"):
            depth_mm = np.frombuffer(msg.data, dtype=endian + "u2").reshape((msg.height, msg.width))
            return depth_mm.astype(np.float32) * 0.001
        if encoding in ("8UC1", "MONO8"):
            depth_u8 = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width))
            return depth_u8.astype(np.float32)

        raise ValueError(f"unsupported depth encoding '{msg.encoding}'")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DepthImageVisualizer()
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
