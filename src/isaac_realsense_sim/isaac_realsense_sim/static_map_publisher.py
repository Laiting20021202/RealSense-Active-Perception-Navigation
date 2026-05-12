from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy


def parse_map_yaml(path: Path) -> Dict[str, object]:
    data: Dict[str, object] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            data[key] = [float(item.strip()) for item in value[1:-1].split(",") if item.strip()]
        elif key in {"resolution", "occupied_thresh", "free_thresh"}:
            data[key] = float(value)
        elif key == "negate":
            data[key] = int(value)
        else:
            data[key] = value.strip("\"'")
    return data


def read_token(stream) -> bytes:
    token = bytearray()
    while True:
        char = stream.read(1)
        if not char:
            return bytes(token)
        if char == b"#":
            stream.readline()
            if token:
                return bytes(token)
            continue
        if char.isspace():
            if token:
                return bytes(token)
            continue
        token.extend(char)


def read_pgm(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        magic = read_token(stream)
        if magic not in {b"P5", b"P2"}:
            raise ValueError(f"{path} is not a PGM file")
        width = int(read_token(stream))
        height = int(read_token(stream))
        max_value = int(read_token(stream))
        if max_value <= 0 or max_value > 255:
            raise ValueError(f"unsupported PGM max value {max_value}")
        if magic == b"P5":
            image = np.frombuffer(stream.read(width * height), dtype=np.uint8)
        else:
            values = [int(read_token(stream)) for _ in range(width * height)]
            image = np.asarray(values, dtype=np.uint8)
    if image.size != width * height:
        raise ValueError(f"PGM size mismatch: got {image.size}, expected {width * height}")
    return image.reshape((height, width))


def image_to_occupancy(image: np.ndarray, negate: int, occupied_thresh: float, free_thresh: float) -> np.ndarray:
    normalized = image.astype(np.float32) / 255.0
    occ = normalized if negate else (1.0 - normalized)
    grid = np.full(image.shape, -1, dtype=np.int8)
    grid[occ > occupied_thresh] = 100
    grid[occ < free_thresh] = 0
    # PGM origin is top-left; OccupancyGrid origin is bottom-left.
    return np.flipud(grid)


class StaticMapPublisher(Node):
    """Publish a YAML/PGM occupancy map without depending on Nav2 map_server."""

    def __init__(self) -> None:
        super().__init__("static_map_publisher")
        self.declare_parameter("map_yaml", "")
        self.declare_parameter("map_topic", "/map")
        self.declare_parameter("display_map_topic", "/map_display")
        self.declare_parameter("frame_id", "odom")
        self.declare_parameter("publish_rate", 1.0)

        self.map_yaml = Path(str(self.get_parameter("map_yaml").value)).expanduser()
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.map_msg, self.display_msg = self.load_map()

        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.map_pub = self.create_publisher(OccupancyGrid, str(self.get_parameter("map_topic").value), qos)
        self.display_pub = self.create_publisher(
            OccupancyGrid, str(self.get_parameter("display_map_topic").value), qos
        )
        self.create_timer(1.0 / max(float(self.get_parameter("publish_rate").value), 0.1), self.publish_maps)
        self.publish_maps()
        self.get_logger().info(
            f"Publishing static map {self.map_yaml} on {self.get_parameter('map_topic').value} "
            f"and {self.get_parameter('display_map_topic').value}"
        )

    def load_map(self) -> Tuple[OccupancyGrid, OccupancyGrid]:
        if not self.map_yaml.is_file():
            raise FileNotFoundError(f"map yaml not found: {self.map_yaml}")
        config = parse_map_yaml(self.map_yaml)
        image_path = Path(str(config.get("image", "")))
        if not image_path.is_absolute():
            image_path = self.map_yaml.parent / image_path
        image = read_pgm(image_path)
        resolution = float(config.get("resolution", 0.05))
        origin = config.get("origin", [0.0, 0.0, 0.0])
        negate = int(config.get("negate", 0))
        occupied_thresh = float(config.get("occupied_thresh", 0.65))
        free_thresh = float(config.get("free_thresh", 0.196))

        occupancy = image_to_occupancy(image, negate, occupied_thresh, free_thresh)
        map_msg = self.make_msg(occupancy, resolution, origin)

        display_msg = self.make_msg(occupancy.copy(), resolution, origin)
        return map_msg, display_msg

    def make_msg(self, data: np.ndarray, resolution: float, origin) -> OccupancyGrid:
        msg = OccupancyGrid()
        msg.header.frame_id = self.frame_id
        msg.info.resolution = resolution
        msg.info.width = int(data.shape[1])
        msg.info.height = int(data.shape[0])
        msg.info.origin.position.x = float(origin[0])
        msg.info.origin.position.y = float(origin[1])
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0
        msg.data = data.reshape(-1).astype(np.int8).tolist()
        return msg

    def publish_maps(self) -> None:
        stamp = self.get_clock().now().to_msg()
        self.map_msg.header.stamp = stamp
        self.display_msg.header.stamp = stamp
        self.map_pub.publish(self.map_msg)
        self.display_pub.publish(self.display_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StaticMapPublisher()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
