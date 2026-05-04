import math
from typing import Optional, Tuple

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.duration import Duration as RclpyDuration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

try:
    import tf2_ros
except ImportError:  # pragma: no cover - ROS install should provide tf2_ros.
    tf2_ros = None


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class DepthSectorMapperNode(Node):
    """Small odom-frame occupancy mapper from RealSense-derived depth_scan.

    This is deliberately simpler than SLAM Toolbox. It gives the exploration
    stack a stable MVP map from RealSense-only data, so the robot can move and
    RViz can show map growth before a full visual/depth SLAM backend is added.
    """

    def __init__(self) -> None:
        super().__init__("depth_sector_mapper_node")
        self.declare_parameter("scan_topic", "/depth_scan")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("map_topic", "/map")
        self.declare_parameter("display_map_topic", "/map_display")
        self.declare_parameter("obstacle_marker_topic", "/local_map_markers")
        self.declare_parameter("realtime_scan_marker_topic", "/realtime_scan_markers")
        self.declare_parameter("use_tf_scan_pose", True)
        self.declare_parameter("tf_lookup_timeout", 0.04)
        self.declare_parameter("publish_free_space_markers", False)
        self.declare_parameter("display_free_space", False)
        self.declare_parameter("publish_display_map", True)
        self.declare_parameter("publish_obstacle_markers", True)
        self.declare_parameter("publish_realtime_scan_markers", True)
        self.declare_parameter("marker_stride", 2)
        self.declare_parameter("realtime_marker_stride", 2)
        self.declare_parameter("max_marker_points", 8000)
        self.declare_parameter("map_frame", "odom")
        self.declare_parameter("resolution", 0.10)
        self.declare_parameter("width", 400)
        self.declare_parameter("height", 400)
        self.declare_parameter("origin_x", -20.0)
        self.declare_parameter("origin_y", -20.0)
        self.declare_parameter("publish_rate", 2.0)
        self.declare_parameter("occupied_margin", 0.15)
        self.declare_parameter("robot_clear_radius", 0.35)
        self.declare_parameter("free_update", 3)
        self.declare_parameter("occupied_update", 12)
        self.declare_parameter("min_log_odds", -40)
        self.declare_parameter("max_log_odds", 60)

        self.map_frame = str(self.get_parameter("map_frame").value)
        self.resolution = float(self.get_parameter("resolution").value)
        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.origin_x = float(self.get_parameter("origin_x").value)
        self.origin_y = float(self.get_parameter("origin_y").value)
        self.use_tf_scan_pose = bool(self.get_parameter("use_tf_scan_pose").value)
        self.tf_lookup_timeout = float(self.get_parameter("tf_lookup_timeout").value)
        self.publish_free_space_markers = bool(self.get_parameter("publish_free_space_markers").value)
        self.display_free_space = bool(self.get_parameter("display_free_space").value)
        self.occupied_margin = float(self.get_parameter("occupied_margin").value)
        self.robot_clear_radius = float(self.get_parameter("robot_clear_radius").value)
        self.free_update = int(self.get_parameter("free_update").value)
        self.occupied_update = int(self.get_parameter("occupied_update").value)
        self.min_log_odds = int(self.get_parameter("min_log_odds").value)
        self.max_log_odds = int(self.get_parameter("max_log_odds").value)
        self.publish_display_map_enabled = bool(self.get_parameter("publish_display_map").value)
        self.publish_obstacle_markers_enabled = bool(
            self.get_parameter("publish_obstacle_markers").value
        )
        self.publish_realtime_scan_markers_enabled = bool(
            self.get_parameter("publish_realtime_scan_markers").value
        )
        self.marker_stride = max(1, int(self.get_parameter("marker_stride").value))
        self.realtime_marker_stride = max(1, int(self.get_parameter("realtime_marker_stride").value))
        self.max_marker_points = max(100, int(self.get_parameter("max_marker_points").value))

        self.log_odds = np.zeros((self.height, self.width), dtype=np.int16)
        self.observed = np.zeros((self.height, self.width), dtype=bool)
        self.pose: Optional[Tuple[float, float, float]] = None
        if self.use_tf_scan_pose and tf2_ros is not None:
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        else:
            self.tf_buffer = None

        self.map_pub = self.create_publisher(OccupancyGrid, str(self.get_parameter("map_topic").value), 1)
        self.display_map_pub = self.create_publisher(
            OccupancyGrid, str(self.get_parameter("display_map_topic").value), 1
        )
        self.obstacle_marker_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter("obstacle_marker_topic").value), 1
        )
        self.realtime_marker_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter("realtime_scan_marker_topic").value), 1
        )
        self.create_subscription(Odometry, str(self.get_parameter("odom_topic").value), self.odom_callback, 20)
        self.create_subscription(LaserScan, str(self.get_parameter("scan_topic").value), self.scan_callback, 20)
        self.create_timer(1.0 / max(float(self.get_parameter("publish_rate").value), 0.1), self.publish_map)
        self.get_logger().info(
            f"Depth sector mapper publishing {self.width}x{self.height} map in frame '{self.map_frame}'."
        )

    def odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.pose = (p.x, p.y, yaw_from_quaternion(msg.pose.pose.orientation))

    def scan_callback(self, msg: LaserScan) -> None:
        scan_pose = self.lookup_scan_pose(msg)
        if scan_pose is None:
            return
        scan_x, scan_y, scan_yaw = scan_pose
        start = self.world_to_map(scan_x, scan_y)
        if start is None:
            return
        if self.pose is not None:
            self.clear_disc(self.pose[0], self.pose[1], self.robot_clear_radius)
        else:
            self.clear_disc(scan_x, scan_y, self.robot_clear_radius)

        if self.publish_realtime_scan_markers_enabled:
            self.publish_realtime_scan_markers(msg, scan_x, scan_y, scan_yaw)

        angle = msg.angle_min
        for distance in msg.ranges:
            if math.isnan(distance) or distance < msg.range_min:
                angle += msg.angle_increment
                continue

            if math.isinf(distance):
                ray_len = msg.range_max
                hit = False
            elif math.isfinite(distance):
                ray_len = min(max(distance, msg.range_min), msg.range_max)
                hit = distance < (msg.range_max - self.occupied_margin)
            else:
                angle += msg.angle_increment
                continue

            world_angle = scan_yaw + angle
            end_x = scan_x + ray_len * math.cos(world_angle)
            end_y = scan_y + ray_len * math.sin(world_angle)
            end = self.world_to_map(end_x, end_y)
            if end is not None:
                self.integrate_ray(start, end, hit)
            angle += msg.angle_increment

    def lookup_scan_pose(self, msg: LaserScan) -> Optional[Tuple[float, float, float]]:
        if self.tf_buffer is not None:
            try:
                stamp = Time.from_msg(msg.header.stamp)
                tf = self.tf_buffer.lookup_transform(
                    self.map_frame,
                    msg.header.frame_id,
                    stamp,
                    timeout=RclpyDuration(seconds=self.tf_lookup_timeout),
                )
                t = tf.transform.translation
                yaw = yaw_from_quaternion(tf.transform.rotation)
                return (t.x, t.y, yaw)
            except Exception as exc:
                try:
                    tf = self.tf_buffer.lookup_transform(
                        self.map_frame,
                        msg.header.frame_id,
                        Time(),
                        timeout=RclpyDuration(seconds=self.tf_lookup_timeout),
                    )
                    t = tf.transform.translation
                    yaw = yaw_from_quaternion(tf.transform.rotation)
                    self.get_logger().debug(
                        f"Using latest TF for scan integration; stamped TF {self.map_frame}->{msg.header.frame_id} unavailable: {exc}",
                        throttle_duration_sec=10.0,
                    )
                    return (t.x, t.y, yaw)
                except Exception as latest_exc:
                    self.get_logger().warn(
                        f"Falling back to odom pose for scan integration; TF {self.map_frame}->{msg.header.frame_id} unavailable: {latest_exc}",
                        throttle_duration_sec=3.0,
                    )
        return self.pose

    def integrate_ray(self, start, end, hit: bool) -> None:
        cells = self.bresenham(start, end)
        if not cells:
            return
        free_cells = cells[:-1] if hit else cells
        for mx, my in free_cells:
            self.update_cell(mx, my, -self.free_update)
        if hit:
            self.update_cell(end[0], end[1], self.occupied_update)

    def clear_disc(self, x: float, y: float, radius: float) -> None:
        center = self.world_to_map(x, y)
        if center is None or radius <= 0.0:
            return
        cells = max(1, int(math.ceil(radius / max(self.resolution, 1e-6))))
        cx, cy = center
        radius_sq = cells * cells
        for my in range(cy - cells, cy + cells + 1):
            for mx in range(cx - cells, cx + cells + 1):
                if (mx - cx) * (mx - cx) + (my - cy) * (my - cy) <= radius_sq:
                    self.update_cell(mx, my, -self.free_update)

    def update_cell(self, mx: int, my: int, delta: int) -> None:
        if not self.in_bounds(mx, my):
            return
        self.observed[my, mx] = True
        self.log_odds[my, mx] = int(np.clip(self.log_odds[my, mx] + delta, self.min_log_odds, self.max_log_odds))

    def publish_map(self) -> None:
        planning_data = self.build_planning_map_data()
        self.map_pub.publish(self.make_map_msg(planning_data))

        if self.publish_display_map_enabled:
            display_data = self.build_display_map_data()
            self.display_map_pub.publish(self.make_map_msg(display_data))
        if self.publish_obstacle_markers_enabled:
            self.publish_obstacle_markers()
        else:
            self.clear_obstacle_markers()

    def build_planning_map_data(self) -> np.ndarray:
        data = np.full((self.height, self.width), -1, dtype=np.int16)
        known = self.observed
        odds = self.log_odds
        data[known & (odds <= 0)] = 0
        data[known & (odds > 0)] = np.clip(50 + odds[known & (odds > 0)], 51, 100)
        return data

    def build_display_map_data(self) -> np.ndarray:
        data = np.full((self.height, self.width), -1, dtype=np.int16)
        free = self.observed & (self.log_odds <= 0)
        occupied = self.observed & (self.log_odds > 0)
        if self.display_free_space:
            data[free] = 0
        data[occupied] = np.clip(50 + self.log_odds[occupied], 51, 100)
        return data

    def make_map_msg(self, data: np.ndarray) -> OccupancyGrid:
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.info.resolution = self.resolution
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = data.astype(np.int8).reshape(-1).tolist()
        return msg

    def publish_obstacle_markers(self) -> None:
        stamp = self.get_clock().now().to_msg()
        clear = Marker()
        clear.header.stamp = stamp
        clear.header.frame_id = self.map_frame
        clear.action = Marker.DELETEALL

        markers = [clear]
        if self.publish_free_space_markers:
            free = self.make_points_marker(
                stamp=stamp,
                marker_id=1,
                namespace="realsense_scanned_free",
                mask=self.observed & (self.log_odds <= 0),
                color=ColorRGBA(r=0.25, g=0.55, b=0.85, a=0.22),
                z=0.035,
                scale=max(0.030, self.resolution * 0.75),
            )
            markers.append(free)
        occupied = self.make_points_marker(
            stamp=stamp,
            marker_id=2,
            namespace="realsense_obstacles",
            mask=self.observed & (self.log_odds > 0),
            color=ColorRGBA(r=1.0, g=0.10, b=0.02, a=0.95),
            z=0.075,
            scale=max(0.060, self.resolution * 1.10),
        )
        markers.append(occupied)
        self.obstacle_marker_pub.publish(MarkerArray(markers=markers))

    def publish_realtime_scan_markers(
        self, msg: LaserScan, robot_x: float, robot_y: float, robot_yaw: float
    ) -> None:
        stamp = self.get_clock().now().to_msg()
        lifetime = Duration(sec=0, nanosec=450_000_000)

        clear = Marker()
        clear.header.stamp = stamp
        clear.header.frame_id = self.map_frame
        clear.action = Marker.DELETEALL

        rays = Marker()
        rays.header.stamp = stamp
        rays.header.frame_id = self.map_frame
        rays.ns = "realsense_realtime_rays"
        rays.id = 1
        rays.type = Marker.LINE_LIST
        rays.action = Marker.ADD
        rays.pose.orientation.w = 1.0
        rays.scale.x = 0.025
        rays.color = ColorRGBA(r=0.0, g=0.95, b=1.0, a=0.65)
        rays.lifetime = lifetime

        hits = Marker()
        hits.header.stamp = stamp
        hits.header.frame_id = self.map_frame
        hits.ns = "realsense_realtime_hits"
        hits.id = 2
        hits.type = Marker.POINTS
        hits.action = Marker.ADD
        hits.pose.orientation.w = 1.0
        hits.scale.x = max(0.10, self.resolution * 1.5)
        hits.scale.y = max(0.10, self.resolution * 1.5)
        hits.color = ColorRGBA(r=1.0, g=0.85, b=0.05, a=1.0)
        hits.lifetime = lifetime

        origin = Point(x=float(robot_x), y=float(robot_y), z=0.12)
        angle = msg.angle_min
        for index, distance in enumerate(msg.ranges):
            if index % self.realtime_marker_stride != 0:
                angle += msg.angle_increment
                continue
            if math.isnan(distance) or distance < msg.range_min:
                angle += msg.angle_increment
                continue
            if math.isinf(distance):
                ray_len = msg.range_max
                hit = False
            elif math.isfinite(distance):
                ray_len = min(max(distance, msg.range_min), msg.range_max)
                hit = distance < (msg.range_max - self.occupied_margin)
            else:
                angle += msg.angle_increment
                continue

            world_angle = robot_yaw + angle
            end = Point(
                x=float(robot_x + ray_len * math.cos(world_angle)),
                y=float(robot_y + ray_len * math.sin(world_angle)),
                z=0.12,
            )
            rays.points.append(origin)
            rays.points.append(end)
            if hit:
                hit_point = Point(x=end.x, y=end.y, z=0.18)
                hits.points.append(hit_point)
            angle += msg.angle_increment

        self.realtime_marker_pub.publish(MarkerArray(markers=[clear, rays, hits]))

    def make_points_marker(
        self,
        stamp,
        marker_id: int,
        namespace: str,
        mask: np.ndarray,
        color: ColorRGBA,
        z: float,
        scale: float,
    ) -> Marker:
        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = self.map_frame
        marker.ns = namespace
        marker.id = marker_id
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = scale
        marker.scale.y = scale
        marker.color = color

        ys, xs = np.nonzero(mask)
        if xs.size > self.max_marker_points:
            step = int(math.ceil(xs.size / self.max_marker_points))
        else:
            step = self.marker_stride
        for mx, my in zip(xs[::step].tolist(), ys[::step].tolist()):
            wx = self.origin_x + (mx + 0.5) * self.resolution
            wy = self.origin_y + (my + 0.5) * self.resolution
            marker.points.append(Point(x=float(wx), y=float(wy), z=float(z)))
        return marker

    def clear_obstacle_markers(self) -> None:
        marker = Marker()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = self.map_frame
        marker.ns = "realsense_local_map"
        marker.id = 0
        marker.action = Marker.DELETEALL
        self.obstacle_marker_pub.publish(MarkerArray(markers=[marker]))

    def world_to_map(self, x: float, y: float):
        mx = int(math.floor((x - self.origin_x) / self.resolution))
        my = int(math.floor((y - self.origin_y) / self.resolution))
        if self.in_bounds(mx, my):
            return (mx, my)
        return None

    def in_bounds(self, mx: int, my: int) -> bool:
        return 0 <= mx < self.width and 0 <= my < self.height

    @staticmethod
    def bresenham(start, end):
        x0, y0 = start
        x1, y1 = end
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        cells = []
        x, y = x0, y0
        while True:
            cells.append((x, y))
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
        return cells


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DepthSectorMapperNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
