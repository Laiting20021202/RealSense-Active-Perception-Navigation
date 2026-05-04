import math
import sys
from typing import Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Bool, ColorRGBA, Float32MultiArray, MultiArrayDimension
from geometry_msgs.msg import PoseStamped, Twist
from visualization_msgs.msg import Marker, MarkerArray


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class RealSenseObservationNode(Node):
    """Convert RealSense depth images into RL sectors and a pseudo LaserScan."""

    def __init__(self) -> None:
        super().__init__("realsense_observation_node")

        self.declare_parameter("depth_image_topic", "/camera/depth/image_rect_raw")
        self.declare_parameter("camera_info_topic", "/camera/depth/camera_info")
        self.declare_parameter("observation_topic", "/rl_observation")
        self.declare_parameter("debug_marker_topic", "/depth_sectors_debug")
        self.declare_parameter("debug_depth_image_topic", "/depth_image_debug")
        self.declare_parameter("scan_topic", "/depth_scan")
        self.declare_parameter("frontier_goal_topic", "/frontier_goal")
        self.declare_parameter("user_goal_topic", "/goal_pose")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("previous_cmd_topic", "/rl_cmd_vel")
        self.declare_parameter("head_swing_state_topic", "/head_swing_state")
        self.declare_parameter("stuck_status_topic", "/stuck_status")
        self.declare_parameter("sector_count", 36)
        self.declare_parameter("scan_ray_count", 72)
        self.declare_parameter("depth_min", 0.2)
        self.declare_parameter("depth_max", 5.0)
        self.declare_parameter("camera_fov_deg", 86.0)
        self.declare_parameter("crop_top_ratio", 0.35)
        self.declare_parameter("crop_bottom_ratio", 0.80)
        self.declare_parameter("sector_min_percentile", 0.0)
        self.declare_parameter("use_projected_obstacle_filter", True)
        self.declare_parameter("camera_height", 0.28)
        self.declare_parameter("obstacle_min_height", 0.06)
        self.declare_parameter("obstacle_max_height", 1.35)
        self.declare_parameter("projection_pixel_stride", 4)
        self.declare_parameter("projection_top_ratio", 0.05)
        self.declare_parameter("projection_bottom_ratio", 0.95)
        self.declare_parameter("max_goal_distance", 10.0)
        self.declare_parameter("max_linear_velocity", 0.4)
        self.declare_parameter("max_angular_velocity", 1.0)
        self.declare_parameter("scan_frame_id", "camera_link")
        self.declare_parameter("publish_laserscan", True)
        self.declare_parameter("publish_debug_markers", True)
        self.declare_parameter("debug_line_width", 0.006)
        self.declare_parameter("debug_max_visual_depth", 3.0)

        self.sector_count = max(1, int(self.get_parameter("sector_count").value))
        self.scan_ray_count = max(3, int(self.get_parameter("scan_ray_count").value))
        self.depth_min = float(self.get_parameter("depth_min").value)
        self.depth_max = float(self.get_parameter("depth_max").value)
        self.camera_fov = math.radians(float(self.get_parameter("camera_fov_deg").value))
        self.crop_top_ratio = float(self.get_parameter("crop_top_ratio").value)
        self.crop_bottom_ratio = float(self.get_parameter("crop_bottom_ratio").value)
        self.sector_min_percentile = float(self.get_parameter("sector_min_percentile").value)
        self.use_projected_obstacle_filter = bool(
            self.get_parameter("use_projected_obstacle_filter").value
        )
        self.camera_height = float(self.get_parameter("camera_height").value)
        self.obstacle_min_height = float(self.get_parameter("obstacle_min_height").value)
        self.obstacle_max_height = float(self.get_parameter("obstacle_max_height").value)
        self.projection_pixel_stride = max(1, int(self.get_parameter("projection_pixel_stride").value))
        self.projection_top_ratio = float(self.get_parameter("projection_top_ratio").value)
        self.projection_bottom_ratio = float(self.get_parameter("projection_bottom_ratio").value)
        self.max_goal_distance = float(self.get_parameter("max_goal_distance").value)
        self.max_linear_velocity = max(1e-3, float(self.get_parameter("max_linear_velocity").value))
        self.max_angular_velocity = max(1e-3, float(self.get_parameter("max_angular_velocity").value))
        self.scan_frame_id = str(self.get_parameter("scan_frame_id").value)
        self.publish_laserscan = bool(self.get_parameter("publish_laserscan").value)
        self.publish_debug_markers = bool(self.get_parameter("publish_debug_markers").value)
        self.debug_line_width = float(self.get_parameter("debug_line_width").value)
        self.debug_max_visual_depth = float(self.get_parameter("debug_max_visual_depth").value)

        sensor_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        default_qos = QoSProfile(depth=10)

        self.observation_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("observation_topic").value), 10
        )
        self.debug_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter("debug_marker_topic").value), 10
        )
        self.debug_depth_pub = self.create_publisher(
            Image, str(self.get_parameter("debug_depth_image_topic").value), 10
        )
        self.scan_pub = self.create_publisher(
            LaserScan, str(self.get_parameter("scan_topic").value), default_qos
        )

        self.create_subscription(
            Image,
            str(self.get_parameter("depth_image_topic").value),
            self.depth_callback,
            sensor_qos,
        )
        self.create_subscription(
            CameraInfo,
            str(self.get_parameter("camera_info_topic").value),
            self.camera_info_callback,
            sensor_qos,
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("frontier_goal_topic").value),
            self.goal_callback,
            default_qos,
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("user_goal_topic").value),
            self.goal_callback,
            default_qos,
        )
        self.create_subscription(
            Odometry,
            str(self.get_parameter("odom_topic").value),
            self.odom_callback,
            default_qos,
        )
        self.create_subscription(
            Twist,
            str(self.get_parameter("previous_cmd_topic").value),
            self.previous_cmd_callback,
            default_qos,
        )
        self.create_subscription(
            Float32MultiArray,
            str(self.get_parameter("head_swing_state_topic").value),
            self.head_state_callback,
            default_qos,
        )
        self.create_subscription(
            Bool,
            str(self.get_parameter("stuck_status_topic").value),
            self.stuck_callback,
            default_qos,
        )

        self.camera_info: Optional[CameraInfo] = None
        self.goal: Optional[PoseStamped] = None
        self.pose_xy_yaw: Optional[Tuple[float, float, float]] = None
        self.previous_cmd = (0.0, 0.0)
        self.head_state = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.stuck = False
        self.latest_sector_min = np.full(self.sector_count, self.depth_max, dtype=np.float32)

        self.get_logger().info(
            f"RealSense observation ready: sectors={self.sector_count}, "
            f"depth=[{self.depth_min:.2f}, {self.depth_max:.2f}] m"
        )

    def camera_info_callback(self, msg: CameraInfo) -> None:
        self.camera_info = msg

    def goal_callback(self, msg: PoseStamped) -> None:
        self.goal = msg

    def odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        self.pose_xy_yaw = (p.x, p.y, yaw)

    def previous_cmd_callback(self, msg: Twist) -> None:
        self.previous_cmd = (msg.linear.x, msg.angular.z)

    def head_state_callback(self, msg: Float32MultiArray) -> None:
        data = list(msg.data)
        padded = data[:5] + [0.0] * max(0, 5 - len(data))
        self.head_state = padded[:5]

    def stuck_callback(self, msg: Bool) -> None:
        self.stuck = bool(msg.data)

    def depth_callback(self, msg: Image) -> None:
        depth = self.decode_depth_image(msg)
        if depth is None:
            return

        band = self.crop_depth_band(depth)
        projected_stats = self.compute_projected_sector_stats(depth, self.sector_count)
        if projected_stats is not None:
            sector_min, sector_mean, sector_valid = projected_stats
        else:
            sector_min, sector_mean, sector_valid = self.compute_sector_stats(
                band, self.sector_count
            )
        self.latest_sector_min = sector_min

        obs = self.build_observation(sector_min, sector_mean, sector_valid)
        self.publish_observation(obs)

        if self.publish_laserscan:
            self.publish_scan(msg, depth, band)
        if self.publish_debug_markers:
            self.publish_debug(msg.header.stamp, sector_min, sector_valid)
        self.publish_depth_debug_image(msg, depth)

    def decode_depth_image(self, msg: Image) -> Optional[np.ndarray]:
        encoding = msg.encoding.upper()
        if encoding in ("16UC1", "MONO16"):
            dtype = np.uint16
            scale = 0.001
        elif encoding in ("32FC1", "TYPE_32FC1"):
            dtype = np.float32
            scale = 1.0
        else:
            self.get_logger().warn(
                f"Unsupported depth encoding '{msg.encoding}'. Expected 16UC1 or 32FC1.",
                throttle_duration_sec=5.0,
            )
            return None

        itemsize = np.dtype(dtype).itemsize
        row_stride = int(msg.step // itemsize)
        expected = row_stride * msg.height
        raw = np.frombuffer(msg.data, dtype=dtype, count=expected)
        if raw.size < expected:
            self.get_logger().warn("Depth image buffer is smaller than expected.", throttle_duration_sec=5.0)
            return None

        image = raw.reshape((msg.height, row_stride))[:, : msg.width]
        host_big_endian = sys.byteorder == "big"
        if bool(msg.is_bigendian) != host_big_endian:
            image = image.byteswap().view(image.dtype.newbyteorder())

        depth = image.astype(np.float32) * scale
        return depth

    def crop_depth_band(self, depth: np.ndarray) -> np.ndarray:
        h = depth.shape[0]
        top = int(np.clip(self.crop_top_ratio, 0.0, 0.95) * h)
        bottom = int(np.clip(self.crop_bottom_ratio, 0.05, 1.0) * h)
        if bottom <= top:
            top = int(0.35 * h)
            bottom = int(0.80 * h)
        return depth[top:bottom, :]

    def compute_sector_stats(
        self, band: np.ndarray, count: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sectors = np.array_split(band, count, axis=1)
        mins = np.empty(count, dtype=np.float32)
        means = np.empty(count, dtype=np.float32)
        ratios = np.empty(count, dtype=np.float32)

        for index, sector in enumerate(sectors):
            finite = np.isfinite(sector) & (sector > 0.0)
            ratios[index] = float(np.count_nonzero(finite)) / float(sector.size) if sector.size else 0.0
            if np.any(finite):
                clipped = np.clip(sector[finite], self.depth_min, self.depth_max)
                if self.sector_min_percentile > 0.0:
                    percentile = float(np.clip(self.sector_min_percentile, 0.0, 50.0))
                    mins[index] = float(np.percentile(clipped, percentile))
                else:
                    mins[index] = float(np.min(clipped))
                means[index] = float(np.mean(clipped))
            else:
                mins[index] = self.depth_max
                means[index] = self.depth_max
        return mins, means, ratios

    def compute_projected_sector_stats(
        self, depth: np.ndarray, count: int
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Project depth pixels and keep only obstacle-height returns.

        RealSense depth images include floor and ceiling pixels. Treating the
        nearest pixel in each column as a 2D obstacle makes the map noisy and
        causes false stops. This projection follows the same practical idea as
        depth-to-scan pipelines, but adds a height gate so the pseudo scan
        represents navigable 2D obstacles instead of raw image minima.
        """
        if not self.use_projected_obstacle_filter or self.camera_info is None:
            return None
        if count <= 0 or depth.size == 0:
            return None

        k = self.camera_info.k
        fx = float(k[0])
        fy = float(k[4])
        cx = float(k[2])
        cy = float(k[5])
        if fx <= 1e-6 or fy <= 1e-6:
            return None

        height, width = depth.shape
        top = int(np.clip(self.projection_top_ratio, 0.0, 0.95) * height)
        bottom = int(np.clip(self.projection_bottom_ratio, 0.05, 1.0) * height)
        if bottom <= top:
            top, bottom = 0, height

        stride = self.projection_pixel_stride
        v_indices = np.arange(top, bottom, stride, dtype=np.float32)
        u_indices = np.arange(0, width, stride, dtype=np.float32)
        if v_indices.size == 0 or u_indices.size == 0:
            return None

        uu, vv = np.meshgrid(u_indices, v_indices)
        sampled = depth[v_indices.astype(np.int32)[:, None], u_indices.astype(np.int32)[None, :]]

        angles = np.arctan2((uu - cx) / fx, 1.0)
        bin_float = (angles + 0.5 * self.camera_fov) / max(self.camera_fov, 1e-6) * count
        bins = np.floor(bin_float).astype(np.int32)
        in_fov = (bins >= 0) & (bins < count)

        total_counts = np.bincount(bins[in_fov].reshape(-1), minlength=count).astype(np.float32)
        finite = np.isfinite(sampled) & (sampled >= self.depth_min) & (sampled <= self.depth_max) & in_fov
        valid_counts = np.bincount(bins[finite].reshape(-1), minlength=count).astype(np.float32)

        z_forward = sampled[finite]
        u_valid = uu[finite]
        v_valid = vv[finite]
        x_right = (u_valid - cx) * z_forward / fx
        y_down = (v_valid - cy) * z_forward / fy
        point_height = self.camera_height - y_down
        horizontal_range = np.sqrt(x_right * x_right + z_forward * z_forward)

        obstacle = (
            (point_height >= self.obstacle_min_height)
            & (point_height <= self.obstacle_max_height)
            & (horizontal_range >= self.depth_min)
            & (horizontal_range <= self.depth_max)
        )
        obstacle_bins = bins[finite][obstacle].reshape(-1)
        obstacle_ranges = horizontal_range[obstacle].astype(np.float32)

        mins = np.full(count, self.depth_max, dtype=np.float32)
        means = np.full(count, self.depth_max, dtype=np.float32)
        if obstacle_ranges.size:
            np.minimum.at(mins, obstacle_bins, obstacle_ranges)
            sums = np.bincount(obstacle_bins, weights=obstacle_ranges, minlength=count).astype(np.float32)
            counts = np.bincount(obstacle_bins, minlength=count).astype(np.float32)
            has_obstacle = counts > 0.0
            means[has_obstacle] = sums[has_obstacle] / counts[has_obstacle]

        ratios = np.zeros(count, dtype=np.float32)
        valid_total = total_counts > 0.0
        ratios[valid_total] = valid_counts[valid_total] / total_counts[valid_total]
        return mins, means, np.clip(ratios, 0.0, 1.0).astype(np.float32)

    def build_observation(
        self, sector_min: np.ndarray, sector_mean: np.ndarray, sector_valid: np.ndarray
    ) -> np.ndarray:
        denom = max(1e-6, self.depth_max - self.depth_min)
        min_norm = np.clip((sector_min - self.depth_min) / denom, 0.0, 1.0)
        mean_norm = np.clip((sector_mean - self.depth_min) / denom, 0.0, 1.0)
        valid_norm = np.clip(sector_valid, 0.0, 1.0)

        goal_distance_norm, goal_angle_norm = self.relative_goal_features()
        prev_linear_norm = float(np.clip(self.previous_cmd[0] / self.max_linear_velocity, -1.0, 1.0))
        prev_angular_norm = float(np.clip(self.previous_cmd[1] / self.max_angular_velocity, -1.0, 1.0))

        head_angle_norm = float(np.clip(self.head_state[0] / math.pi, -1.0, 1.0))
        scan_direction = float(np.clip(self.head_state[1], -1.0, 1.0))
        is_scanning = float(np.clip(self.head_state[2], 0.0, 1.0))
        scan_phase_norm = float(np.clip(self.head_state[3] / 4.0, 0.0, 1.0))
        info_gain_norm = float(np.clip(self.head_state[4], 0.0, 1.0))
        stuck_flag = 1.0 if self.stuck else 0.0

        return np.concatenate(
            [
                min_norm,
                mean_norm,
                valid_norm,
                np.array(
                    [
                        goal_distance_norm,
                        goal_angle_norm,
                        prev_linear_norm,
                        prev_angular_norm,
                        head_angle_norm,
                        scan_direction,
                        is_scanning,
                        scan_phase_norm,
                        info_gain_norm,
                        stuck_flag,
                    ],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)

    def relative_goal_features(self) -> Tuple[float, float]:
        if self.goal is None or self.pose_xy_yaw is None:
            return 1.0, 0.0
        robot_x, robot_y, robot_yaw = self.pose_xy_yaw
        goal_x = self.goal.pose.position.x
        goal_y = self.goal.pose.position.y
        dx = goal_x - robot_x
        dy = goal_y - robot_y
        distance = math.hypot(dx, dy)
        angle = wrap_angle(math.atan2(dy, dx) - robot_yaw)
        return (
            float(np.clip(distance / max(self.max_goal_distance, 1e-3), 0.0, 1.0)),
            float(np.clip(angle / math.pi, -1.0, 1.0)),
        )

    def publish_observation(self, obs: np.ndarray) -> None:
        msg = Float32MultiArray()
        msg.layout.dim = [
            MultiArrayDimension(label="features", size=int(obs.size), stride=int(obs.size))
        ]
        msg.data = obs.astype(float).tolist()
        self.observation_pub.publish(msg)

    def publish_scan(self, image_msg: Image, depth: np.ndarray, band: np.ndarray) -> None:
        projected_stats = self.compute_projected_sector_stats(depth, self.scan_ray_count)
        if projected_stats is not None:
            scan_min, _, valid = projected_stats
        else:
            scan_min, _, valid = self.compute_sector_stats(band, self.scan_ray_count)
        ranges = []
        for value, ratio in zip(scan_min, valid):
            if ratio <= 0.01 or value >= self.depth_max - 1e-3:
                ranges.append(float("inf"))
            else:
                ranges.append(float(np.clip(value, self.depth_min, self.depth_max)))

        msg = LaserScan()
        msg.header.stamp = image_msg.header.stamp
        msg.header.frame_id = self.scan_frame_id
        msg.angle_min = -0.5 * self.camera_fov
        msg.angle_max = 0.5 * self.camera_fov
        msg.angle_increment = self.camera_fov / float(max(1, self.scan_ray_count - 1))
        msg.time_increment = 0.0
        msg.scan_time = 0.1
        msg.range_min = self.depth_min
        msg.range_max = self.depth_max
        msg.ranges = ranges
        self.scan_pub.publish(msg)

    def publish_debug(self, stamp, sector_min: np.ndarray, sector_valid: np.ndarray) -> None:
        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = self.scan_frame_id
        marker.ns = "depth_sectors"
        marker.id = 0
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.scale.x = self.debug_line_width
        marker.pose.orientation.w = 1.0
        marker.lifetime.sec = 1

        for index, depth in enumerate(sector_min):
            frac = (index + 0.5) / float(self.sector_count)
            angle = -0.5 * self.camera_fov + frac * self.camera_fov
            length = float(np.clip(depth, self.depth_min, min(self.depth_max, self.debug_max_visual_depth)))
            end = Point(x=length * math.cos(angle), y=length * math.sin(angle), z=0.05)
            marker.points.append(Point(x=0.0, y=0.0, z=0.05))
            marker.points.append(end)

            closeness = 1.0 - np.clip((length - self.depth_min) / (self.depth_max - self.depth_min), 0.0, 1.0)
            alpha = 0.08 + 0.45 * float(np.clip(sector_valid[index], 0.0, 1.0))
            color = ColorRGBA(r=float(closeness), g=float(1.0 - closeness), b=0.1, a=alpha)
            marker.colors.append(color)
            marker.colors.append(color)

        self.debug_pub.publish(MarkerArray(markers=[marker]))

    def publish_depth_debug_image(self, source_msg: Image, depth: np.ndarray) -> None:
        finite = np.isfinite(depth) & (depth > 0.0)
        clipped = np.clip(depth, self.depth_min, self.depth_max)
        norm = (clipped - self.depth_min) / max(self.depth_max - self.depth_min, 1e-6)
        norm = np.clip(norm, 0.0, 1.0)

        rgb = np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)
        rgb[..., 0] = np.where(finite, (255.0 * (1.0 - norm)).astype(np.uint8), 0)
        rgb[..., 1] = np.where(
            finite,
            (255.0 * (1.0 - np.abs(norm - 0.5) * 2.0)).astype(np.uint8),
            0,
        )
        rgb[..., 2] = np.where(finite, (255.0 * norm).astype(np.uint8), 0)

        msg = Image()
        msg.header = source_msg.header
        msg.height = int(rgb.shape[0])
        msg.width = int(rgb.shape[1])
        msg.encoding = "rgb8"
        msg.is_bigendian = 0
        msg.step = int(rgb.shape[1] * 3)
        msg.data = rgb.tobytes()
        self.debug_depth_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RealSenseObservationNode()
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
