import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node


@dataclass
class BoxObstacle:
    x: float
    y: float
    yaw: float
    sx: float
    sy: float


@dataclass
class CylinderObstacle:
    x: float
    y: float
    radius: float


def parse_pose(text: Optional[str]) -> Tuple[float, float, float, float, float, float]:
    values = [float(v) for v in (text or "").split()]
    while len(values) < 6:
        values.append(0.0)
    return tuple(values[:6])


class ReferenceMapPublisherNode(Node):
    """Publishes a Gazebo-world reference map for RViz only.

    The mapless controller must not subscribe to this topic.  It exists so users
    can click reasonable goal poses in RViz while the robot still navigates from
    odom + RealSense scan only.
    """

    def __init__(self) -> None:
        super().__init__("reference_map_publisher_node")
        self.declare_parameter("world_file", "")
        self.declare_parameter("map_topic", "/reference_map")
        self.declare_parameter("map_frame", "odom")
        self.declare_parameter("resolution", 0.10)
        self.declare_parameter("map_margin", 2.0)
        self.declare_parameter("publish_rate", 0.5)

        self.world_file = str(self.get_parameter("world_file").value)
        self.map_frame = str(self.get_parameter("map_frame").value)
        self.resolution = float(self.get_parameter("resolution").value)
        self.map_margin = float(self.get_parameter("map_margin").value)

        self.obstacles = self.load_world_obstacles(self.world_file)
        self.origin_x, self.origin_y, self.width, self.height = self.compute_map_bounds()
        self.map_data = self.rasterize_obstacles()

        self.map_pub = self.create_publisher(
            OccupancyGrid, str(self.get_parameter("map_topic").value), 1
        )
        rate = float(self.get_parameter("publish_rate").value)
        self.create_timer(1.0 / max(rate, 0.1), self.publish_map)
        self.get_logger().info(
            f"Reference RViz map ready on {self.get_parameter('map_topic').value}; "
            "not used by the mapless controller."
        )

    def load_world_obstacles(self, world_file: str) -> List[object]:
        if not world_file or not os.path.exists(world_file):
            self.get_logger().warn(f"world_file is missing or not found: '{world_file}'")
            return []
        root = ET.parse(world_file).getroot()
        obstacles: List[object] = []
        for model in root.findall(".//model"):
            model_name = model.get("name", "").lower()
            if model_name in {"ground_plane", "sun"} or model_name.startswith("ped_box_"):
                continue
            mx, my, _, _, _, myaw = parse_pose(model.findtext("pose"))
            for collision in model.findall(".//collision"):
                cx, cy, _, _, _, cyaw = parse_pose(collision.findtext("pose"))
                pose_x = mx + math.cos(myaw) * cx - math.sin(myaw) * cy
                pose_y = my + math.sin(myaw) * cx + math.cos(myaw) * cy
                pose_yaw = myaw + cyaw
                box = collision.find(".//box/size")
                if box is not None and box.text:
                    sx, sy, _ = [float(v) for v in box.text.split()[:3]]
                    obstacles.append(BoxObstacle(pose_x, pose_y, pose_yaw, sx, sy))
                    continue
                cylinder = collision.find(".//cylinder/radius")
                if cylinder is not None and cylinder.text:
                    obstacles.append(CylinderObstacle(pose_x, pose_y, float(cylinder.text)))
        return obstacles

    def compute_map_bounds(self) -> Tuple[float, float, int, int]:
        if not self.obstacles:
            return -20.0, -20.0, 400, 400
        min_x, min_y = float("inf"), float("inf")
        max_x, max_y = -float("inf"), -float("inf")
        for obstacle in self.obstacles:
            if isinstance(obstacle, BoxObstacle):
                half_diag = 0.5 * math.hypot(obstacle.sx, obstacle.sy)
                min_x = min(min_x, obstacle.x - half_diag)
                max_x = max(max_x, obstacle.x + half_diag)
                min_y = min(min_y, obstacle.y - half_diag)
                max_y = max(max_y, obstacle.y + half_diag)
            else:
                min_x = min(min_x, obstacle.x - obstacle.radius)
                max_x = max(max_x, obstacle.x + obstacle.radius)
                min_y = min(min_y, obstacle.y - obstacle.radius)
                max_y = max(max_y, obstacle.y + obstacle.radius)
        origin_x = math.floor((min_x - self.map_margin) / self.resolution) * self.resolution
        origin_y = math.floor((min_y - self.map_margin) / self.resolution) * self.resolution
        width = int(math.ceil((max_x + self.map_margin - origin_x) / self.resolution))
        height = int(math.ceil((max_y + self.map_margin - origin_y) / self.resolution))
        return origin_x, origin_y, width, height

    def rasterize_obstacles(self) -> np.ndarray:
        data = np.zeros((self.height, self.width), dtype=np.int16)
        for obstacle in self.obstacles:
            if isinstance(obstacle, BoxObstacle):
                self.rasterize_box(data, obstacle)
            else:
                self.rasterize_cylinder(data, obstacle)
        return data

    def rasterize_box(self, data: np.ndarray, box: BoxObstacle) -> None:
        half_x = box.sx * 0.5
        half_y = box.sy * 0.5
        radius = math.hypot(half_x, half_y)
        min_cell = self.world_to_map_raw(box.x - radius, box.y - radius)
        max_cell = self.world_to_map_raw(box.x + radius, box.y + radius)
        cos_yaw = math.cos(-box.yaw)
        sin_yaw = math.sin(-box.yaw)
        for my in range(max(0, min_cell[1]), min(self.height, max_cell[1] + 1)):
            for mx in range(max(0, min_cell[0]), min(self.width, max_cell[0] + 1)):
                wx, wy = self.map_to_world(mx, my)
                dx = wx - box.x
                dy = wy - box.y
                lx = cos_yaw * dx - sin_yaw * dy
                ly = sin_yaw * dx + cos_yaw * dy
                if abs(lx) <= half_x and abs(ly) <= half_y:
                    data[my, mx] = 100

    def rasterize_cylinder(self, data: np.ndarray, cylinder: CylinderObstacle) -> None:
        cells = int(math.ceil(cylinder.radius / self.resolution))
        cx, cy = self.world_to_map_raw(cylinder.x, cylinder.y)
        for my in range(cy - cells, cy + cells + 1):
            for mx in range(cx - cells, cx + cells + 1):
                if not self.in_bounds(mx, my):
                    continue
                wx, wy = self.map_to_world(mx, my)
                if math.hypot(wx - cylinder.x, wy - cylinder.y) <= cylinder.radius:
                    data[my, mx] = 100

    def publish_map(self) -> None:
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.info.resolution = self.resolution
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = self.map_data.astype(np.int8).reshape(-1).tolist()
        self.map_pub.publish(msg)

    def world_to_map_raw(self, x: float, y: float) -> Tuple[int, int]:
        mx = int(math.floor((x - self.origin_x) / self.resolution))
        my = int(math.floor((y - self.origin_y) / self.resolution))
        return max(0, min(self.width - 1, mx)), max(0, min(self.height - 1, my))

    def map_to_world(self, mx: int, my: int) -> Tuple[float, float]:
        return (
            self.origin_x + (mx + 0.5) * self.resolution,
            self.origin_y + (my + 0.5) * self.resolution,
        )

    def in_bounds(self, mx: int, my: int) -> bool:
        return 0 <= mx < self.width and 0 <= my < self.height


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ReferenceMapPublisherNode()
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
