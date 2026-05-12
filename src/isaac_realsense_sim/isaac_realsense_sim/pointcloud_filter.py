import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header

try:
    from sensor_msgs_py import point_cloud2
except ImportError:  # pragma: no cover - depends on ROS installation.
    point_cloud2 = None


class PointCloudFilterNode(Node):
    """Filter a RealSense-like PointCloud2 for obstacle visualization/debugging."""

    def __init__(self) -> None:
        super().__init__("pointcloud_filter")
        self.declare_parameter("input_topic", "/camera/depth/color/points")
        self.declare_parameter("output_topic", "/filtered_points")
        self.declare_parameter("output_frame", "")
        self.declare_parameter("camera_height", 0.38)
        self.declare_parameter("min_forward", 0.2)
        self.declare_parameter("max_forward", 8.0)
        self.declare_parameter("max_lateral", 4.0)
        self.declare_parameter("min_height", 0.03)
        self.declare_parameter("max_height", 1.40)
        self.declare_parameter("stride", 2)

        self.camera_height = float(self.get_parameter("camera_height").value)
        self.min_forward = float(self.get_parameter("min_forward").value)
        self.max_forward = float(self.get_parameter("max_forward").value)
        self.max_lateral = float(self.get_parameter("max_lateral").value)
        self.min_height = float(self.get_parameter("min_height").value)
        self.max_height = float(self.get_parameter("max_height").value)
        self.stride = max(1, int(self.get_parameter("stride").value))
        self.output_frame = str(self.get_parameter("output_frame").value)

        sensor_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=3,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self.pub = self.create_publisher(PointCloud2, str(self.get_parameter("output_topic").value), 3)
        self.create_subscription(
            PointCloud2,
            str(self.get_parameter("input_topic").value),
            self.cloud_callback,
            sensor_qos,
        )
        if point_cloud2 is None:
            self.get_logger().error("sensor_msgs_py.point_cloud2 is not available; pointcloud_filter cannot run.")
        else:
            self.get_logger().info(
                f"PointCloud filter ready: {self.get_parameter('input_topic').value} -> "
                f"{self.get_parameter('output_topic').value}"
            )

    def cloud_callback(self, msg: PointCloud2) -> None:
        if point_cloud2 is None:
            return
        try:
            raw_points = point_cloud2.read_points(
                msg,
                field_names=("x", "y", "z"),
                skip_nans=True,
            )
            points = self._points_to_xyz_array(raw_points)
        except Exception as exc:
            self.get_logger().warn(f"Failed to read PointCloud2: {exc}", throttle_duration_sec=5.0)
            return

        if points.size == 0:
            return
        points = points.reshape((-1, 3))
        if self.stride > 1:
            points = points[:: self.stride]

        x_right = points[:, 0]
        y_down = points[:, 1]
        z_forward = points[:, 2]
        height = self.camera_height - y_down
        mask = (
            np.isfinite(points).all(axis=1)
            & (z_forward >= self.min_forward)
            & (z_forward <= self.max_forward)
            & (np.abs(x_right) <= self.max_lateral)
            & (height >= self.min_height)
            & (height <= self.max_height)
        )
        filtered = points[mask]
        header = Header()
        header.stamp = msg.header.stamp
        header.frame_id = msg.header.frame_id
        if self.output_frame:
            header.frame_id = self.output_frame
        out = point_cloud2.create_cloud_xyz32(header, filtered.tolist())
        self.pub.publish(out)

    @staticmethod
    def _points_to_xyz_array(raw_points) -> np.ndarray:
        if isinstance(raw_points, np.ndarray):
            if raw_points.dtype.fields:
                return np.column_stack(
                    (
                        raw_points["x"].astype(np.float32, copy=False),
                        raw_points["y"].astype(np.float32, copy=False),
                        raw_points["z"].astype(np.float32, copy=False),
                    )
                )
            return np.asarray(raw_points, dtype=np.float32).reshape((-1, 3))

        return np.asarray([(p[0], p[1], p[2]) for p in raw_points], dtype=np.float32)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PointCloudFilterNode()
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
