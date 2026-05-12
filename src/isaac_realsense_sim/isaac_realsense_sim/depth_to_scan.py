import math
import sys
from typing import Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, LaserScan


def decode_depth_image(msg: Image) -> Optional[np.ndarray]:
    encoding = msg.encoding.upper()
    if encoding in ("16UC1", "MONO16"):
        dtype = np.uint16
        scale = 0.001
    elif encoding in ("32FC1", "TYPE_32FC1"):
        dtype = np.float32
        scale = 1.0
    else:
        return None

    itemsize = np.dtype(dtype).itemsize
    row_stride = int(msg.step // itemsize)
    expected = row_stride * int(msg.height)
    raw = np.frombuffer(msg.data, dtype=dtype, count=expected)
    if raw.size < expected:
        return None

    image = raw.reshape((msg.height, row_stride))[:, : msg.width]
    host_big_endian = sys.byteorder == "big"
    if bool(msg.is_bigendian) != host_big_endian:
        image = image.byteswap().view(image.dtype.newbyteorder())
    return image.astype(np.float32) * scale


class DepthToScanNode(Node):
    """Project the central band of a depth image into a planar LaserScan.

    This is intentionally small and dependency-light so the Isaac Sim bridge can
    feed the existing planner even when the system package
    depthimage_to_laserscan is not installed.
    """

    def __init__(self) -> None:
        super().__init__("depth_to_scan")
        self.declare_parameter("depth_image_topic", "/camera/depth/image_rect_raw")
        self.declare_parameter("camera_info_topic", "/camera/depth/camera_info")
        self.declare_parameter("scan_topic", "/depth_scan")
        self.declare_parameter("output_frame", "base_link")
        self.declare_parameter("scan_height", 12)
        self.declare_parameter("range_min", 0.2)
        self.declare_parameter("range_max", 8.0)
        self.declare_parameter("scan_time", 1.0 / 30.0)
        self.declare_parameter("depth_percentile", 10.0)
        self.declare_parameter("use_depth_as_range", False)
        self.declare_parameter("horizontal_fov_deg", 86.0)
        self.declare_parameter("publish_inf_for_clear", True)

        self.output_frame = str(self.get_parameter("output_frame").value)
        self.scan_height = max(1, int(self.get_parameter("scan_height").value))
        self.range_min = float(self.get_parameter("range_min").value)
        self.range_max = float(self.get_parameter("range_max").value)
        self.scan_time = float(self.get_parameter("scan_time").value)
        self.depth_percentile = float(np.clip(self.get_parameter("depth_percentile").value, 0.0, 50.0))
        self.use_depth_as_range = bool(self.get_parameter("use_depth_as_range").value)
        self.horizontal_fov = math.radians(float(self.get_parameter("horizontal_fov_deg").value))
        self.publish_inf_for_clear = bool(self.get_parameter("publish_inf_for_clear").value)

        sensor_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self.scan_pub = self.create_publisher(
            LaserScan, str(self.get_parameter("scan_topic").value), 10
        )
        self.create_subscription(
            CameraInfo,
            str(self.get_parameter("camera_info_topic").value),
            self.camera_info_callback,
            sensor_qos,
        )
        self.create_subscription(
            Image,
            str(self.get_parameter("depth_image_topic").value),
            self.depth_callback,
            sensor_qos,
        )
        self.camera_info: Optional[CameraInfo] = None
        self.get_logger().info(
            f"Depth-to-scan ready: depth={self.get_parameter('depth_image_topic').value}, "
            f"scan={self.get_parameter('scan_topic').value}, frame={self.output_frame}"
        )

    def camera_info_callback(self, msg: CameraInfo) -> None:
        self.camera_info = msg

    def intrinsics(self, width: int) -> Tuple[float, float]:
        if self.camera_info is not None and self.camera_info.k[0] > 0.0:
            fx = float(self.camera_info.k[0])
            cx = float(self.camera_info.k[2])
            return fx, cx
        fx = (width * 0.5) / math.tan(self.horizontal_fov * 0.5)
        cx = (width - 1) * 0.5
        return fx, cx

    def depth_callback(self, msg: Image) -> None:
        depth = decode_depth_image(msg)
        if depth is None:
            self.get_logger().warn(
                f"Unsupported or malformed depth image encoding '{msg.encoding}'.",
                throttle_duration_sec=5.0,
            )
            return

        height, width = depth.shape
        fx, cx = self.intrinsics(width)
        center = height // 2
        half = max(1, self.scan_height // 2)
        band = depth[max(0, center - half) : min(height, center + half + 1), :]

        valid = np.isfinite(band) & (band >= self.range_min) & (band <= self.range_max)
        ranges = np.full(width, np.inf if self.publish_inf_for_clear else self.range_max, dtype=np.float32)
        raw_ranges = np.full(width, np.inf if self.publish_inf_for_clear else self.range_max, dtype=np.float32)
        if np.any(valid):
            for column in range(width):
                column_depth = band[:, column]
                column_valid = valid[:, column]
                if not np.any(column_valid):
                    continue
                z = float(np.percentile(column_depth[column_valid], self.depth_percentile))
                angle = math.atan2((column - cx), fx)
                projected = z if self.use_depth_as_range else z / max(math.cos(angle), 1e-6)
                raw_ranges[column] = float(np.clip(projected, self.range_min, self.range_max))

        # LaserScan expects angle 0 on +X and positive angles to the left in
        # the published frame. Image columns increase left-to-right, so reverse
        # the columns and negate the optical horizontal angle for base_link.
        ordered_columns = np.arange(width - 1, -1, -1, dtype=np.int32)
        angles = np.arctan2((cx - ordered_columns.astype(np.float32)), fx)
        ranges = raw_ranges[ordered_columns]
        scan = LaserScan()
        scan.header.stamp = msg.header.stamp
        scan.header.frame_id = self.output_frame
        scan.angle_min = float(angles[0])
        scan.angle_max = float(angles[-1])
        scan.angle_increment = float((scan.angle_max - scan.angle_min) / max(width - 1, 1))
        scan.time_increment = 0.0
        scan.scan_time = self.scan_time
        scan.range_min = self.range_min
        scan.range_max = self.range_max
        scan.ranges = ranges.tolist()
        self.scan_pub.publish(scan)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DepthToScanNode()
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
