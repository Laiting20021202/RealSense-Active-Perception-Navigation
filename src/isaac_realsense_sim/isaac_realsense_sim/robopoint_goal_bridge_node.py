import math
import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PointStamped, PoseStamped, Quaternion
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import ColorRGBA, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker


@dataclass
class GroundingResult:
    pixel: Optional[Tuple[int, int]]
    target_label: str
    confidence: float
    response: str
    stand_off_distance: Optional[float] = None


def decode_rgb_image(msg: Image) -> Optional[np.ndarray]:
    encoding = msg.encoding.lower()
    channels_by_encoding = {
        "rgb8": 3,
        "bgr8": 3,
        "rgba8": 4,
        "bgra8": 4,
        "mono8": 1,
    }
    channels = channels_by_encoding.get(encoding)
    if channels is None:
        return None

    row_stride = int(msg.step)
    expected = row_stride * int(msg.height)
    if len(msg.data) < expected:
        return None
    raw = np.frombuffer(msg.data, dtype=np.uint8, count=expected)
    image = raw.reshape((msg.height, row_stride))[:, : msg.width * channels]
    image = image.reshape((msg.height, msg.width, channels))

    if encoding == "rgb8":
        return image.copy()
    if encoding == "bgr8":
        return image[:, :, ::-1].copy()
    if encoding == "rgba8":
        return image[:, :, :3].copy()
    if encoding == "bgra8":
        return image[:, :, 2::-1].copy()
    if encoding == "mono8":
        return np.repeat(image, 3, axis=2)
    return None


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
    if msg.step % itemsize != 0:
        return None
    row_stride = int(msg.step // itemsize)
    expected = row_stride * int(msg.height)
    if len(msg.data) < int(msg.step) * int(msg.height):
        return None
    raw = np.frombuffer(msg.data, dtype=dtype, count=expected)
    image = raw.reshape((msg.height, row_stride))[:, : msg.width]

    host_big_endian = sys.byteorder == "big"
    if bool(msg.is_bigendian) != host_big_endian:
        image = image.byteswap().view(image.dtype.newbyteorder())
    return image.astype(np.float32) * scale


def yaw_to_quaternion(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z = math.sin(yaw * 0.5)
    q.w = math.cos(yaw * 0.5)
    return q


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def rotate_vector(q, vector: np.ndarray) -> np.ndarray:
    q_vec = np.array([q.x, q.y, q.z], dtype=np.float64)
    q_w = float(q.w)
    uv = np.cross(q_vec, vector)
    uuv = np.cross(q_vec, uv)
    return vector + 2.0 * (q_w * uv + uuv)


def apply_transform(point: PointStamped, transform) -> PointStamped:
    t = transform.transform.translation
    r = transform.transform.rotation
    source = np.array([point.point.x, point.point.y, point.point.z], dtype=np.float64)
    rotated = rotate_vector(r, source)
    translated = rotated + np.array([t.x, t.y, t.z], dtype=np.float64)

    out = PointStamped()
    out.header.stamp = transform.header.stamp
    out.header.frame_id = transform.header.frame_id
    out.point.x = float(translated[0])
    out.point.y = float(translated[1])
    out.point.z = float(translated[2])
    return out


class RoboPointGoalBridgeNode(Node):
    """Convert language-conditioned RoboPoint image grounding into /goal_pose."""

    def __init__(self) -> None:
        super().__init__("robopoint_goal_bridge_node")

        self.declare_parameter("rgb_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("instruction_topic", "/user_instruction")
        self.declare_parameter("goal_topic", "/goal_pose")
        self.declare_parameter("selected_pixel_topic", "/robopoint/selected_pixel")
        self.declare_parameter("response_topic", "/robopoint/response")
        self.declare_parameter("object_point_topic", "/robopoint/object_point")
        self.declare_parameter("debug_goal_topic", "/robopoint/goal_pose")
        self.declare_parameter("debug_marker_topic", "/robopoint/debug_marker")
        self.declare_parameter("global_frame", "odom")
        self.declare_parameter("camera_frame", "camera_color_optical_frame")
        self.declare_parameter("robot_base_frame", "base_link")
        self.declare_parameter("stand_off_distance", 0.6)
        self.declare_parameter("depth_search_radius", 5)
        self.declare_parameter("min_valid_depth", 0.1)
        self.declare_parameter("max_valid_depth", 10.0)
        self.declare_parameter("publish_debug_marker", True)
        self.declare_parameter("use_mock_robopoint", True)
        self.declare_parameter("mock_reasoning_delay_sec", 0.6)
        self.declare_parameter("mock_min_candidate_pixels", 80)
        self.declare_parameter("mock_min_color_fraction", 0.0002)

        self.rgb_topic = str(self.get_parameter("rgb_topic").value)
        self.depth_topic = str(self.get_parameter("depth_topic").value)
        self.camera_info_topic = str(self.get_parameter("camera_info_topic").value)
        self.global_frame = str(self.get_parameter("global_frame").value)
        self.camera_frame = str(self.get_parameter("camera_frame").value)
        self.robot_base_frame = str(self.get_parameter("robot_base_frame").value)
        self.stand_off_distance = float(self.get_parameter("stand_off_distance").value)
        self.depth_search_radius = max(0, int(self.get_parameter("depth_search_radius").value))
        self.min_valid_depth = float(self.get_parameter("min_valid_depth").value)
        self.max_valid_depth = float(self.get_parameter("max_valid_depth").value)
        self.publish_debug_marker = bool(self.get_parameter("publish_debug_marker").value)
        self.use_mock_robopoint = bool(self.get_parameter("use_mock_robopoint").value)
        self.mock_reasoning_delay_sec = max(0.0, float(self.get_parameter("mock_reasoning_delay_sec").value))
        self.mock_min_candidate_pixels = max(1, int(self.get_parameter("mock_min_candidate_pixels").value))
        self.mock_min_color_fraction = max(0.0, float(self.get_parameter("mock_min_color_fraction").value))

        sensor_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self.create_subscription(Image, self.rgb_topic, self.rgb_callback, sensor_qos)
        self.create_subscription(Image, self.depth_topic, self.depth_callback, sensor_qos)
        self.create_subscription(CameraInfo, self.camera_info_topic, self.camera_info_callback, sensor_qos)
        self.create_subscription(
            String,
            str(self.get_parameter("instruction_topic").value),
            self.instruction_callback,
            10,
        )

        self.goal_pub = self.create_publisher(PoseStamped, str(self.get_parameter("goal_topic").value), 10)
        self.selected_pixel_pub = self.create_publisher(
            PointStamped, str(self.get_parameter("selected_pixel_topic").value), 10
        )
        self.response_pub = self.create_publisher(String, str(self.get_parameter("response_topic").value), 10)
        self.object_point_pub = self.create_publisher(
            PointStamped, str(self.get_parameter("object_point_topic").value), 10
        )
        self.debug_goal_pub = self.create_publisher(
            PoseStamped, str(self.get_parameter("debug_goal_topic").value), 10
        )
        self.marker_pub = self.create_publisher(
            Marker, str(self.get_parameter("debug_marker_topic").value), 10
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.latest_rgb_msg: Optional[Image] = None
        self.latest_rgb: Optional[np.ndarray] = None
        self.latest_depth_msg: Optional[Image] = None
        self.latest_depth: Optional[np.ndarray] = None
        self.camera_info: Optional[CameraInfo] = None

        self.get_logger().info(
            "RoboPoint goal bridge ready: "
            f"rgb={self.rgb_topic}, depth={self.depth_topic}, camera_info={self.camera_info_topic}, "
            f"instruction={self.get_parameter('instruction_topic').value}, goal={self.get_parameter('goal_topic').value}, "
            f"use_mock_robopoint={self.use_mock_robopoint}"
        )

    def rgb_callback(self, msg: Image) -> None:
        rgb = decode_rgb_image(msg)
        if rgb is None:
            self.get_logger().warn(
                f"Unsupported RGB image encoding '{msg.encoding}' on {self.rgb_topic}.",
                throttle_duration_sec=5.0,
            )
            return
        self.latest_rgb_msg = msg
        self.latest_rgb = rgb

    def depth_callback(self, msg: Image) -> None:
        depth = decode_depth_image(msg)
        if depth is None:
            self.get_logger().warn(
                f"Unsupported depth image encoding '{msg.encoding}' on {self.depth_topic}.",
                throttle_duration_sec=5.0,
            )
            return
        self.latest_depth_msg = msg
        self.latest_depth = depth

    def camera_info_callback(self, msg: CameraInfo) -> None:
        self.camera_info = msg

    def instruction_callback(self, msg: String) -> None:
        instruction = msg.data.strip()
        self.get_logger().info(f"Received instruction: '{instruction}'")

        if not instruction:
            self.get_logger().warn("Instruction is empty; ignoring.")
            self.publish_response("我沒有收到有效指令。請輸入例如：走到三角錐前。")
            return
        self.clear_debug_outputs()
        self.publish_response(f"收到：「{instruction}」。我正在檢查目前 RGB-D 畫面中的目標物。")

        if self.latest_rgb is None or self.latest_rgb_msg is None:
            self.get_logger().warn("RGB image has not been received yet; cannot run RoboPoint.")
            self.publish_response("目前還沒有收到 RGB 影像，所以不能判斷目標物。")
            return
        if self.latest_depth is None or self.latest_depth_msg is None:
            self.get_logger().warn("Aligned depth image has not been received yet; cannot compute 3D point.")
            self.publish_response("目前還沒有收到 aligned depth image，所以不會發布導航 goal。")
            return
        if self.camera_info is None:
            self.get_logger().warn("CameraInfo has not been received yet; cannot back-project pixel.")
            self.publish_response("目前還沒有收到 CameraInfo，所以不能把 2D 點轉成 3D goal。")
            return

        self.get_logger().info(
            "Input readiness: RGB=yes, depth=yes, CameraInfo=yes, "
            f"rgb_size={self.latest_rgb.shape[1]}x{self.latest_rgb.shape[0]}, "
            f"depth_size={self.latest_depth.shape[1]}x{self.latest_depth.shape[0]}"
        )

        grounding = self.ground_instruction(self.latest_rgb, instruction)
        self.publish_response(grounding.response)
        if grounding.pixel is None:
            self.get_logger().warn(
                f"No valid RoboPoint target for instruction '{instruction}'. "
                f"target={grounding.target_label}, confidence={grounding.confidence:.3f}"
            )
            return
        pixel = grounding.pixel
        u, v = pixel
        self.get_logger().info(
            f"RoboPoint pixel: u={u}, v={v}, target={grounding.target_label}, "
            f"confidence={grounding.confidence:.3f}"
        )
        self.publish_selected_pixel(u, v)

        depth_result = self.lookup_valid_depth(self.latest_depth, u, v)
        if depth_result is None:
            self.get_logger().error(
                f"No valid depth found around pixel ({u}, {v}) with radius {self.depth_search_radius}."
            )
            self.publish_response(
                f"我看到了可能的 {grounding.target_label}，但該像素附近沒有有效 depth；不發布 /goal_pose。"
            )
            return
        depth_m, depth_u, depth_v = depth_result
        self.get_logger().info(f"Depth value: {depth_m:.3f} m at pixel ({depth_u}, {depth_v})")
        self.publish_selected_pixel(depth_u, depth_v, depth_m)

        camera_point = self.back_project(depth_u, depth_v, depth_m)
        if camera_point is None:
            return

        object_point = self.transform_point_to_global(camera_point)
        if object_point is None:
            return
        self.get_logger().info(
            f"Global object point [{object_point.header.frame_id}]: "
            f"({object_point.point.x:.3f}, {object_point.point.y:.3f}, {object_point.point.z:.3f})"
        )

        robot_pose = self.lookup_robot_pose()
        if robot_pose is None:
            return
        robot_x, robot_y, robot_yaw = robot_pose
        self.get_logger().info(
            f"Robot pose [{self.global_frame}]: ({robot_x:.3f}, {robot_y:.3f}), yaw={robot_yaw:.3f}"
        )

        used_stand_off = self.effective_stand_off(grounding.stand_off_distance)
        goal = self.compute_goal_pose(object_point, robot_x, robot_y, used_stand_off)
        if goal is None:
            return

        self.object_point_pub.publish(object_point)
        self.goal_pub.publish(goal)
        self.debug_goal_pub.publish(goal)
        if self.publish_debug_marker:
            self.publish_markers(object_point, goal)

        yaw = yaw_from_quaternion(goal.pose.orientation)
        self.get_logger().info(
            f"Published RoboPoint navigation goal [{goal.header.frame_id}]: "
            f"({goal.pose.position.x:.3f}, {goal.pose.position.y:.3f}), yaw={yaw:.3f}"
        )
        self.publish_response(
            f"已找到 {grounding.target_label}，像素 ({depth_u}, {depth_v})，depth={depth_m:.2f}m。"
            f"已發布安全距離 {used_stand_off:.2f}m 的 /goal_pose。"
        )

    def ground_instruction(self, cv_rgb_image: np.ndarray, instruction_text: str) -> GroundingResult:
        if self.mock_reasoning_delay_sec > 0.0:
            time.sleep(self.mock_reasoning_delay_sec)

        if self.is_scene_question(instruction_text):
            return GroundingResult(
                pixel=None,
                target_label="scene description",
                confidence=1.0,
                response=self.summarize_scene(cv_rgb_image),
            )

        target_label = self.parse_target_label(instruction_text)
        if target_label is None:
            return GroundingResult(
                pixel=None,
                target_label="unknown",
                confidence=0.0,
                response=(
                    "我無法從這句話判斷導航 affordance。請描述目標、表面或空間，例如："
                    "走到牆邊、走到左邊牆角、去走廊前方、走到空地、移動到沙發旁、到黃色物體前。"
                ),
            )

        if self.use_mock_robopoint:
            pixel, confidence = self.mock_visual_grounding(cv_rgb_image, target_label)
            if pixel is None:
                return GroundingResult(
                    pixel=None,
                    target_label=target_label,
                    confidence=confidence,
                    response=(
                        f"目前畫面中找不到足夠可信的 {target_label}，所以我不標點、不發布 /goal_pose。"
                        "請轉動相機或移動機器人，讓目標物進入 RGB 畫面。"
                    ),
                )
            return GroundingResult(
                pixel=pixel,
                target_label=target_label,
                confidence=confidence,
                response=f"我在 RGB 畫面中找到可能的 {target_label}，信心={confidence:.2f}，準備用 depth 轉成 3D goal。",
                stand_off_distance=self.stand_off_for_target(target_label),
            )

        self.get_logger().warn(
            "Real RoboPoint inference is not wired yet. Set use_mock_robopoint:=true "
            "or implement model/worker inference in get_robopoint_pixel().",
            throttle_duration_sec=5.0,
        )
        return GroundingResult(
            pixel=None,
            target_label=target_label,
            confidence=0.0,
            response="真正 RoboPoint inference 尚未接上；目前不會亂標點或發布 /goal_pose。",
        )

    def get_robopoint_pixel(self, cv_rgb_image: np.ndarray, instruction_text: str) -> Optional[Tuple[int, int]]:
        """Return a language-grounded image pixel.

        TODO: replace this mock branch with real RoboPoint inference.
        The local RoboPoint repo provides:
        - `robopoint/serve/cli.py` for interactive single-image inference.
        - `robopoint/eval/model_vqa.py` for batched image/question inference.
        - `robopoint/serve/model_worker.py` plus controller/web-server for serving.

        A real integration should load a RoboPoint model once at node startup
        or call a persistent RoboPoint worker, then parse normalized point
        outputs such as `[(0.461, 0.527)]` into pixel coordinates.
        """
        return self.ground_instruction(cv_rgb_image, instruction_text).pixel

    def parse_target_label(self, instruction_text: str) -> Optional[str]:
        text = instruction_text.lower()
        if any(keyword in text for keyword in ("wall", "牆", "墙", "牆邊", "墙边", "壁")):
            if any(keyword in text for keyword in ("corner", "角落", "轉角", "转角", "牆角", "墙角")):
                if any(keyword in text for keyword in ("left", "左")):
                    return "left wall corner"
                if any(keyword in text for keyword in ("right", "右")):
                    return "right wall corner"
                return "wall corner"
            return "wall"
        if any(keyword in text for keyword in ("corner", "角落", "轉角", "转角")):
            return "corner"
        if any(keyword in text for keyword in ("corridor", "hallway", "hall", "走廊", "通道")):
            return "corridor"
        if any(keyword in text for keyword in ("doorway", "door", "entrance", "exit", "門口", "门口", "入口", "出口", "門", "门")):
            return "doorway"
        if any(keyword in text for keyword in ("open space", "free space", "vacant", "empty", "空地", "空間", "空间", "空位")):
            return "free space"
        if any(keyword in text for keyword in ("traffic cone", "cone", "三角錐", "錐筒", "路錐", "錐")):
            return "traffic cone"
        if any(keyword in text for keyword in ("sofa", "couch", "沙發")):
            return "sofa"
        if any(keyword in text for keyword in ("plant", "盆栽", "植物")):
            return "plant"
        if any(keyword in text for keyword in ("bed", "hospital bed", "病床", "床")):
            return "bed"
        if any(keyword in text for keyword in ("cabinet", "locker", "櫃", "柜", "櫃子", "柜子")):
            return "cabinet"
        if any(keyword in text for keyword in ("counter", "nurse station", "station", "護理站", "柜台", "櫃台")):
            return "counter"
        if any(keyword in text for keyword in ("chair", "椅子", "椅")):
            return "chair"
        if any(keyword in text for keyword in ("table", "desk", "桌子", "桌")):
            return "table"
        if any(keyword in text for keyword in ("warning sign", "sign", "警示牌", "標誌", "牌")):
            return "warning sign"
        if any(keyword in text for keyword in ("furniture", "家具", "obstacle", "障礙物", "障碍物")):
            return "furniture"
        if any(keyword in text for keyword in ("yellow", "黃色", "黄色")):
            return "yellow object"
        if any(keyword in text for keyword in ("orange", "橘色", "橙色")):
            return "orange object"
        if any(keyword in text for keyword in ("blue", "藍色", "蓝色")):
            return "blue object"
        if any(keyword in text for keyword in ("green", "綠色", "绿色")):
            return "green object"
        if any(keyword in text for keyword in ("red", "紅色", "红色")):
            return "red object"
        return None

    def is_scene_question(self, instruction_text: str) -> bool:
        text = instruction_text.lower()
        return any(
            keyword in text
            for keyword in (
                "what do you see",
                "what can you see",
                "describe",
                "你看到",
                "你能看到",
                "看到什麼",
                "看到什么",
                "有哪些",
                "環境",
                "环境",
            )
        )

    def stand_off_for_target(self, target_label: str) -> float:
        if target_label in ("free space", "corridor", "doorway"):
            return 0.0
        if target_label in ("wall", "wall corner", "corner", "left wall corner", "right wall corner"):
            return max(0.45, self.stand_off_distance)
        return self.stand_off_distance

    def mock_visual_grounding(self, cv_rgb_image: np.ndarray, target_label: str) -> Tuple[Optional[Tuple[int, int]], float]:
        if target_label in (
            "wall",
            "wall corner",
            "corner",
            "left wall corner",
            "right wall corner",
            "corridor",
            "doorway",
            "free space",
        ):
            return self.mock_spatial_affordance(cv_rgb_image, target_label)

        height, width = cv_rgb_image.shape[:2]
        rgb = cv_rgb_image.astype(np.float32)
        r = rgb[:, :, 0]
        g = rgb[:, :, 1]
        b = rgb[:, :, 2]
        brightness = (r + g + b) / 3.0
        valid = brightness > 18.0
        saturation = (np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])) / np.maximum(
            np.maximum.reduce([r, g, b]), 1.0
        )

        if target_label in ("traffic cone", "orange object"):
            orange = (r > 115.0) & (g > 40.0) & (g < 205.0) & (b < 135.0) & (r > g * 1.05) & (g > b * 1.10)
            yellow = (r > 145.0) & (g > 115.0) & (b < 125.0) & (r > b * 1.25) & (g > b * 1.20)
            mask = orange & valid if target_label == "orange object" else (orange | yellow) & valid
        elif target_label in ("sofa", "blue object"):
            blue = (b > 95.0) & (b > r * 1.03) & (b > g * 1.01) & (brightness > 70.0)
            pale_blue = (b > r + 8.0) & (g > r + 2.0) & (brightness > 110.0)
            mask = (blue | pale_blue) & valid
        elif target_label in ("plant", "green object"):
            mask = (g > 75.0) & (g > r * 1.12) & (g > b * 1.08) & valid
        elif target_label in ("warning sign", "yellow object"):
            mask = (r > 145.0) & (g > 105.0) & (b < 140.0) & (r > b * 1.15) & (g > b * 1.05) & valid
        elif target_label == "red object":
            mask = (r > 130.0) & (r > g * 1.20) & (r > b * 1.20) & valid
        elif target_label in ("table", "furniture"):
            brown = (r > 75.0) & (g > 45.0) & (b < 120.0) & (r > b * 1.12) & (g > b * 0.80)
            dark_top = (brightness > 35.0) & (brightness < 160.0) & (abs(r - g) < 70.0) & (r > b * 0.85)
            mask = (brown if target_label == "table" else (brown | dark_top)) & valid
        elif target_label == "bed":
            mattress = (b > 90.0) & (g > 90.0) & (r > 70.0) & (b >= r * 0.95) & (brightness > 95.0)
            blanket = (b > r + 10.0) & (brightness > 75.0)
            mask = (mattress | blanket) & valid
        elif target_label == "cabinet":
            tan = (r > 120.0) & (g > 90.0) & (b > 55.0) & (r > b * 1.25) & (g > b * 1.05)
            mask = tan & valid
        elif target_label == "counter":
            gray_blue = (brightness > 80.0) & (brightness < 210.0) & (saturation < 0.30) & (b >= r * 0.85)
            mask = gray_blue & valid
        elif target_label == "chair":
            dark_or_colored = (brightness > 30.0) & (brightness < 190.0) & (saturation > 0.10)
            mask = dark_or_colored & valid
        else:
            return None, 0.0

        mask_count = int(np.count_nonzero(mask))
        fraction = mask_count / float(max(1, height * width))
        if mask_count < self.mock_min_candidate_pixels or fraction < self.mock_min_color_fraction:
            return None, min(0.49, fraction / max(self.mock_min_color_fraction, 1e-6) * 0.45)

        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return None, 0.0
        bbox_w = int(xs.max() - xs.min() + 1)
        bbox_h = int(ys.max() - ys.min() + 1)
        if fraction > 0.22 and bbox_w > width * 0.70 and bbox_h > height * 0.35:
            # A huge low-specificity mask is usually the floor or a wall, not a named object.
            return None, 0.35

        # A point output is more precise than a box. Use the lower median for objects likely resting on the floor,
        # which gives a depth sample closer to the navigation-relevant affordance.
        if target_label in ("traffic cone", "plant", "warning sign"):
            lower_cutoff = np.percentile(ys, 60.0)
            lower = ys >= lower_cutoff
            if np.count_nonzero(lower) >= max(10, self.mock_min_candidate_pixels // 3):
                xs = xs[lower]
                ys = ys[lower]

        u = int(np.clip(np.median(xs), 0, width - 1))
        v = int(np.clip(np.median(ys), 0, height - 1))
        confidence = float(np.clip(0.50 + fraction * 120.0, 0.50, 0.95))
        return (u, v), confidence

    def mock_spatial_affordance(self, cv_rgb_image: np.ndarray, target_label: str) -> Tuple[Optional[Tuple[int, int]], float]:
        depth = self.latest_depth
        if depth is None:
            return None, 0.0
        if target_label in ("free space", "corridor", "doorway"):
            return self.ground_open_space(depth, target_label)
        if target_label in ("wall", "wall corner", "corner", "left wall corner", "right wall corner"):
            return self.ground_wall_or_corner(cv_rgb_image, depth, target_label)
        return None, 0.0

    def ground_open_space(self, depth: np.ndarray, target_label: str) -> Tuple[Optional[Tuple[int, int]], float]:
        height, width = depth.shape
        valid = self.valid_depth_mask(depth)
        if not np.any(valid):
            return None, 0.0
        yy, xx = np.indices(depth.shape)
        center_x = (width - 1) * 0.5
        center_penalty = np.abs(xx - center_x) / max(1.0, center_x)
        if target_label == "doorway":
            row_preference = np.abs(yy - height * 0.48) / max(1.0, height * 0.48)
            roi = valid & (yy > height * 0.22) & (yy < height * 0.82)
            score = depth - 1.8 * center_penalty - 0.8 * row_preference
        elif target_label == "corridor":
            row_preference = np.abs(yy - height * 0.55) / max(1.0, height * 0.55)
            roi = valid & (yy > height * 0.28) & (yy < height * 0.88)
            score = depth - 2.2 * center_penalty - 0.7 * row_preference
        else:
            row_preference = np.abs(yy - height * 0.70) / max(1.0, height * 0.70)
            roi = valid & (yy > height * 0.45) & (yy < height * 0.93)
            score = depth - 1.4 * center_penalty - 0.9 * row_preference

        if np.count_nonzero(roi) < self.mock_min_candidate_pixels:
            return None, 0.0
        score = np.where(roi, score, -np.inf)
        flat = int(np.argmax(score))
        v, u = np.unravel_index(flat, depth.shape)
        confidence = float(np.clip(0.55 + float(depth[v, u]) / max(self.max_valid_depth, 1.0) * 0.35, 0.55, 0.90))
        return (int(u), int(v)), confidence

    def ground_wall_or_corner(
        self,
        cv_rgb_image: np.ndarray,
        depth: np.ndarray,
        target_label: str,
    ) -> Tuple[Optional[Tuple[int, int]], float]:
        height, width = depth.shape
        valid = self.valid_depth_mask(depth)
        if not np.any(valid):
            return None, 0.0

        rgb = cv_rgb_image[:height, :width, :].astype(np.float32)
        r = rgb[:, :, 0]
        g = rgb[:, :, 1]
        b = rgb[:, :, 2]
        brightness = (r + g + b) / 3.0
        saturation = (np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])) / np.maximum(
            np.maximum.reduce([r, g, b]), 1.0
        )
        yy, xx = np.indices(depth.shape)
        image_area = max(1, height * width)
        wall_like = (
            valid
            & (brightness > 45.0)
            & (brightness < 245.0)
            & (saturation < 0.42)
            & (yy > height * 0.18)
            & (yy < height * 0.86)
        )
        if np.count_nonzero(wall_like) < self.mock_min_candidate_pixels:
            wall_like = valid & (yy > height * 0.18) & (yy < height * 0.86)
        if np.count_nonzero(wall_like) < self.mock_min_candidate_pixels:
            return None, 0.0

        if target_label in ("wall corner", "corner", "left wall corner", "right wall corner"):
            gx = np.zeros_like(depth, dtype=np.float32)
            gy = np.zeros_like(depth, dtype=np.float32)
            gx[:, 1:-1] = np.abs(depth[:, 2:] - depth[:, :-2])
            gy[1:-1, :] = np.abs(depth[2:, :] - depth[:-2, :])
            edge = gx + gy
            if target_label == "left wall corner":
                side_bias = 1.0 - (xx / max(1.0, width - 1.0))
            elif target_label == "right wall corner":
                side_bias = xx / max(1.0, width - 1.0)
            else:
                side_bias = np.maximum(np.abs(xx - width * 0.5) / max(1.0, width * 0.5), 0.15)
            lower_bias = np.clip((yy - height * 0.25) / max(1.0, height * 0.55), 0.0, 1.0)
            score = edge * 2.0 + depth * 0.25 + side_bias * 0.8 + lower_bias * 0.3
            roi = wall_like & (edge > 0.10)
            if np.count_nonzero(roi) < self.mock_min_candidate_pixels:
                roi = wall_like
        else:
            lower_bias = np.clip((yy - height * 0.25) / max(1.0, height * 0.60), 0.0, 1.0)
            center_penalty = np.abs(xx - width * 0.5) / max(1.0, width * 0.5)
            score = depth * 0.55 + lower_bias * 1.3 - center_penalty * 0.35
            roi = wall_like

        score = np.where(roi, score, -np.inf)
        flat = int(np.argmax(score))
        v, u = np.unravel_index(flat, depth.shape)
        fraction = np.count_nonzero(roi) / float(image_area)
        confidence = float(np.clip(0.52 + fraction * 8.0, 0.52, 0.88))
        return (int(u), int(v)), confidence

    def valid_depth_mask(self, depth: np.ndarray) -> np.ndarray:
        return np.isfinite(depth) & (depth >= self.min_valid_depth) & (depth <= self.max_valid_depth)

    def summarize_scene(self, cv_rgb_image: np.ndarray) -> str:
        pieces = []
        depth = self.latest_depth
        if depth is not None and np.any(self.valid_depth_mask(depth)):
            valid_depth = depth[self.valid_depth_mask(depth)]
            if np.nanmedian(valid_depth) > 2.5:
                pieces.append("前方有可導航的走廊或開放空間")
            pieces.append("可用 depth 估計牆面、地板與障礙物距離")
        else:
            pieces.append("目前 depth 不完整")

        labels = [
            ("traffic cone", "三角錐/交通錐"),
            ("sofa", "沙發"),
            ("plant", "盆栽"),
            ("table", "桌子"),
            ("bed", "病床"),
            ("cabinet", "櫃子"),
            ("warning sign", "警示牌"),
        ]
        visible = []
        for label, name in labels:
            pixel, confidence = self.mock_visual_grounding(cv_rgb_image, label)
            if pixel is not None and confidence >= 0.50:
                visible.append(name)
        if visible:
            pieces.append("可能看到：" + "、".join(dict.fromkeys(visible)))
        else:
            pieces.append("沒有看到高信心的彩色語意物件")
        pieces.append("你也可以要求：走到牆邊、牆角、走廊前方、空地、或某個彩色/家具物件前。")
        return "；".join(pieces)

    def publish_response(self, text: str) -> None:
        msg = String()
        msg.data = text
        self.response_pub.publish(msg)
        self.get_logger().info(f"RoboPoint response: {text}")

    def publish_selected_pixel(self, u: int, v: int, depth_m: float = 0.0) -> None:
        msg = PointStamped()
        if self.latest_rgb_msg is not None:
            msg.header = self.latest_rgb_msg.header
        else:
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.camera_frame
        msg.point.x = float(u)
        msg.point.y = float(v)
        msg.point.z = float(depth_m)
        self.selected_pixel_pub.publish(msg)

    def clear_debug_outputs(self) -> None:
        self.publish_selected_pixel(-1, -1, 0.0)
        if self.publish_debug_marker:
            self.clear_markers()

    def clear_markers(self) -> None:
        clear = Marker()
        clear.header.stamp = self.get_clock().now().to_msg()
        clear.header.frame_id = self.global_frame
        clear.action = Marker.DELETEALL
        self.marker_pub.publish(clear)

    def lookup_valid_depth(self, depth: np.ndarray, u: int, v: int) -> Optional[Tuple[float, int, int]]:
        height, width = depth.shape
        if u < 0 or v < 0 or u >= width or v >= height:
            self.get_logger().error(f"Pixel ({u}, {v}) is outside depth image {width}x{height}.")
            return None

        candidates = []
        radius = self.depth_search_radius
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                x = u + dx
                y = v + dy
                if x < 0 or y < 0 or x >= width or y >= height:
                    continue
                z = float(depth[y, x])
                if not self.is_valid_depth(z):
                    continue
                distance_sq = dx * dx + dy * dy
                candidates.append((distance_sq, z, x, y))

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        _, z, x, y = candidates[0]
        return z, x, y

    def is_valid_depth(self, depth_m: float) -> bool:
        return (
            math.isfinite(depth_m)
            and depth_m > 0.0
            and self.min_valid_depth <= depth_m <= self.max_valid_depth
        )

    def back_project(self, u: int, v: int, depth_m: float) -> Optional[PointStamped]:
        assert self.camera_info is not None
        fx = float(self.camera_info.k[0])
        fy = float(self.camera_info.k[4])
        cx = float(self.camera_info.k[2])
        cy = float(self.camera_info.k[5])
        if fx <= 0.0 or fy <= 0.0:
            self.get_logger().error(f"Invalid camera intrinsics: fx={fx}, fy={fy}")
            return None

        frame_id = self.camera_info.header.frame_id.strip() or self.camera_frame
        point = PointStamped()
        point.header.stamp = self.latest_depth_msg.header.stamp if self.latest_depth_msg else self.get_clock().now().to_msg()
        point.header.frame_id = frame_id
        point.point.x = (float(u) - cx) * depth_m / fx
        point.point.y = (float(v) - cy) * depth_m / fy
        point.point.z = depth_m
        self.get_logger().info(
            f"Camera frame point [{frame_id}]: "
            f"({point.point.x:.3f}, {point.point.y:.3f}, {point.point.z:.3f})"
        )
        return point

    def transform_point_to_global(self, camera_point: PointStamped) -> Optional[PointStamped]:
        try:
            transform = self.lookup_transform_with_fallback(
                self.global_frame,
                camera_point.header.frame_id,
                Time.from_msg(camera_point.header.stamp),
            )
            return apply_transform(camera_point, transform)
        except TransformException as exc:
            self.get_logger().error(
                f"TF failed for object point {self.global_frame} <- {camera_point.header.frame_id}: {exc}"
            )
            return None

    def lookup_robot_pose(self) -> Optional[Tuple[float, float, float]]:
        try:
            transform = self.lookup_transform_with_fallback(
                self.global_frame,
                self.robot_base_frame,
                Time(),
            )
        except TransformException as exc:
            self.get_logger().error(
                f"TF failed for robot pose {self.global_frame} <- {self.robot_base_frame}: {exc}"
            )
            return None
        t = transform.transform.translation
        yaw = yaw_from_quaternion(transform.transform.rotation)
        return float(t.x), float(t.y), yaw

    def lookup_transform_with_fallback(self, target_frame: str, source_frame: str, stamp: Time):
        try:
            return self.tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                stamp,
                timeout=Duration(seconds=0.15),
            )
        except TransformException as stamped_exc:
            try:
                transform = self.tf_buffer.lookup_transform(
                    target_frame,
                    source_frame,
                    Time(),
                    timeout=Duration(seconds=0.15),
                )
                self.get_logger().warn(
                    f"Using latest TF for {target_frame} <- {source_frame}; stamped lookup failed: {stamped_exc}",
                    throttle_duration_sec=5.0,
                )
                return transform
            except TransformException:
                raise stamped_exc

    def compute_goal_pose(
        self,
        object_point: PointStamped,
        robot_x: float,
        robot_y: float,
        stand_off_distance: float,
    ) -> Optional[PoseStamped]:
        dx = object_point.point.x - robot_x
        dy = object_point.point.y - robot_y
        distance = math.hypot(dx, dy)
        if distance < 1e-3:
            self.get_logger().warn("Object point is too close to robot pose; cannot compute stand-off direction.")
            return None

        direction_x = dx / distance
        direction_y = dy / distance
        goal_x = object_point.point.x - direction_x * stand_off_distance
        goal_y = object_point.point.y - direction_y * stand_off_distance
        if stand_off_distance <= 1e-6:
            yaw = math.atan2(dy, dx)
        else:
            yaw = math.atan2(object_point.point.y - goal_y, object_point.point.x - goal_x)

        goal = PoseStamped()
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.header.frame_id = self.global_frame
        goal.pose.position.x = float(goal_x)
        goal.pose.position.y = float(goal_y)
        goal.pose.position.z = 0.0
        goal.pose.orientation = yaw_to_quaternion(yaw)
        self.get_logger().info(
            f"Final goal [{self.global_frame}]: ({goal_x:.3f}, {goal_y:.3f}, 0.000), yaw={yaw:.3f}, "
            f"stand_off={stand_off_distance:.3f} m"
        )
        return goal

    def effective_stand_off(self, requested: Optional[float]) -> float:
        if requested is None:
            return self.stand_off_distance
        return max(0.0, float(requested))

    def publish_markers(self, object_point: PointStamped, goal: PoseStamped) -> None:
        now = self.get_clock().now().to_msg()
        clear = Marker()
        clear.header.stamp = now
        clear.header.frame_id = self.global_frame
        clear.action = Marker.DELETEALL
        self.marker_pub.publish(clear)

        object_marker = self.make_sphere_marker(
            marker_id=1,
            ns="robopoint_object",
            point=object_point.point,
            scale=0.18,
            color=ColorRGBA(r=1.0, g=0.45, b=0.0, a=0.95),
            stamp=now,
        )
        goal_point = Point(
            x=goal.pose.position.x,
            y=goal.pose.position.y,
            z=0.06,
        )
        goal_marker = self.make_sphere_marker(
            marker_id=2,
            ns="robopoint_goal",
            point=goal_point,
            scale=0.22,
            color=ColorRGBA(r=0.0, g=0.65, b=1.0, a=0.95),
            stamp=now,
        )
        arrow = Marker()
        arrow.header.stamp = now
        arrow.header.frame_id = self.global_frame
        arrow.ns = "robopoint_goal_direction"
        arrow.id = 3
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD
        arrow.pose.orientation.w = 1.0
        arrow.scale.x = 0.045
        arrow.scale.y = 0.10
        arrow.scale.z = 0.10
        arrow.color = ColorRGBA(r=0.1, g=1.0, b=0.35, a=0.9)
        arrow.points = [
            Point(x=goal.pose.position.x, y=goal.pose.position.y, z=0.10),
            Point(x=object_point.point.x, y=object_point.point.y, z=0.10),
        ]

        self.marker_pub.publish(object_marker)
        self.marker_pub.publish(goal_marker)
        self.marker_pub.publish(arrow)

    def make_sphere_marker(self, marker_id: int, ns: str, point: Point, scale: float, color: ColorRGBA, stamp):
        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = self.global_frame
        marker.ns = ns
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(point.x)
        marker.pose.position.y = float(point.y)
        marker.pose.position.z = float(point.z)
        marker.pose.orientation.w = 1.0
        marker.scale.x = scale
        marker.scale.y = scale
        marker.scale.z = scale
        marker.color = color
        return marker


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RoboPointGoalBridgeNode()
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
