#!/usr/bin/env python3
"""Isaac Sim 4.5 standalone bringup for RealSense-only navigation.

Run this file with Isaac Sim's python.sh. ROS launch files in this package do
that automatically.
"""

import argparse
import math
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


ROBOT_ASSET_CANDIDATES = [
    "/Isaac/Robots/NVIDIA/Carter/nova_carter/nova_carter.usd",
    "/Isaac/Robots/Carter/carter_v1.usd",
    "/Isaac/Robots/Jetbot/jetbot.usd",
    "/Isaac/Robots/Kaya/kaya.usd",
]

WORLD_ASSET_CANDIDATES = [
    "/Isaac/Environments/Hospital/hospital.usd",
    "/Isaac/Samples/ROS2/Scenario/multiple_robot_carter_hospital_navigation.usd",
    "/Isaac/Environments/Simple_Warehouse/full_warehouse.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd",
    "/Isaac/Environments/Simple_Room/simple_room.usd",
    "/Isaac/Samples/ROS2/Scenario/multiple_robot_carter_office_navigation.usd",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch an Isaac Sim RealSense-only navigation scene.")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim without UI.")
    parser.add_argument("--renderer", default="RaytracedLighting")
    parser.add_argument(
        "--world-usd",
        default="fallback",
        help="'fallback' generated hospital world, 'auto', a /Isaac asset path, URL, or local USD.",
    )
    parser.add_argument("--robot-usd", default="generated", help="'generated', 'auto', or a visual robot USD path.")
    parser.add_argument("--robot-x", type=float, default=0.0)
    parser.add_argument("--robot-y", type=float, default=0.0)
    parser.add_argument("--robot-yaw", type=float, default=0.0)
    parser.add_argument("--camera-height", type=float, default=0.38)
    parser.add_argument("--camera-pitch-deg", type=float, default=-7.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--physics-hz", type=float, default=60.0)
    parser.add_argument("--cmd-vel-topic", default="/cmd_vel")
    parser.add_argument("--odom-topic", default="/odom")
    parser.add_argument("--map-frame", default="map")
    parser.add_argument("--odom-frame", default="odom")
    parser.add_argument("--base-frame", default="base_link")
    parser.add_argument("--max-linear-speed", type=float, default=0.8)
    parser.add_argument("--max-angular-speed", type=float, default=1.4)
    parser.add_argument("--cmd-timeout", type=float, default=0.5)
    parser.add_argument("--save-stage", default="")
    parser.add_argument("--list-assets", action="store_true")
    return parser


def resolve_asset(asset_root: Optional[str], requested: str, candidates: List[str], is_file_fn) -> Optional[str]:
    if requested in ("", "fallback", "generated"):
        return None
    if requested == "auto":
        for rel in candidates:
            candidate = (asset_root or "") + rel
            try:
                if asset_root and is_file_fn(candidate):
                    return candidate
            except Exception:
                continue
        return None
    expanded = os.path.expanduser(requested)
    if os.path.exists(expanded):
        return os.path.abspath(expanded)
    if requested.startswith("omniverse://") or requested.startswith("http://") or requested.startswith("https://"):
        return requested
    if requested.startswith("/Isaac/") and asset_root:
        candidate = asset_root + requested
        try:
            if is_file_fn(candidate):
                return candidate
        except Exception:
            return None
        return None
    return requested


def print_asset_report(asset_root, is_file_fn) -> None:
    print(f"Isaac assets root: {asset_root or 'NOT FOUND'}")
    print("Robot candidates:")
    for rel in ROBOT_ASSET_CANDIDATES:
        uri = (asset_root or "") + rel
        available = False
        try:
            available = bool(asset_root and is_file_fn(uri))
        except Exception:
            available = False
        print(f"  [{'ok' if available else '--'}] {uri}")
    print("World candidates:")
    for rel in WORLD_ASSET_CANDIDATES:
        uri = (asset_root or "") + rel
        available = False
        try:
            available = bool(asset_root and is_file_fn(uri))
        except Exception:
            available = False
        print(f"  [{'ok' if available else '--'}] {uri}")


def quat_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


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


def time_msg(seconds: float):
    from builtin_interfaces.msg import Time

    sec = int(max(0.0, seconds))
    msg = Time()
    msg.sec = sec
    msg.nanosec = int((max(0.0, seconds) - sec) * 1e9)
    return msg


class KinematicRobotBridge:
    """ROS2 /cmd_vel subscriber and odom/tf publisher for the generated base."""

    def __init__(self, args, robot_prim_path: str, stage):
        import rclpy
        from geometry_msgs.msg import TransformStamped, Twist
        from nav_msgs.msg import Odometry
        from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

        self.args = args
        self.stage = stage
        self.robot_prim_path = robot_prim_path
        self.robot_prim = stage.GetPrimAtPath(robot_prim_path)
        self.Twist = Twist
        self.Odometry = Odometry
        self.TransformStamped = TransformStamped
        self.rclpy = rclpy
        if not rclpy.ok():
            rclpy.init(args=None)
        self.node = rclpy.create_node("isaac_realsense_kinematic_bridge")
        self.cmd = Twist()
        self.last_cmd_time = -1e9
        self.x = float(args.robot_x)
        self.y = float(args.robot_y)
        self.yaw = float(args.robot_yaw)
        self.linear = 0.0
        self.angular = 0.0
        self.sim_time = 0.0
        self.odom_pub = self.node.create_publisher(Odometry, args.odom_topic, 20)
        self.node.create_subscription(Twist, args.cmd_vel_topic, self.cmd_callback, 10)
        self.tf_pub = TransformBroadcaster(self.node)
        self.static_tf_pub = StaticTransformBroadcaster(self.node)
        self.publish_static_tf()
        self.apply_robot_pose()
        self.node.get_logger().info(
            f"Kinematic bridge ready: subscribe {args.cmd_vel_topic}, publish {args.odom_topic}, "
            f"TF {args.odom_frame}->{args.base_frame}"
        )

    def cmd_callback(self, msg):
        self.cmd = msg
        self.last_cmd_time = self.sim_time

    def spin_once(self):
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def step(self, dt: float):
        self.spin_once()
        if self.sim_time - self.last_cmd_time > self.args.cmd_timeout:
            linear = 0.0
            angular = 0.0
        else:
            linear = max(-0.25, min(self.args.max_linear_speed, float(self.cmd.linear.x)))
            angular = max(-self.args.max_angular_speed, min(self.args.max_angular_speed, float(self.cmd.angular.z)))
        self.linear = linear
        self.angular = angular
        self.x += linear * math.cos(self.yaw) * dt
        self.y += linear * math.sin(self.yaw) * dt
        self.yaw = math.atan2(math.sin(self.yaw + angular * dt), math.cos(self.yaw + angular * dt))
        self.sim_time += dt
        self.apply_robot_pose()
        self.publish_odom_tf()

    def apply_robot_pose(self):
        from pxr import Gf, UsdGeom

        xform = UsdGeom.XformCommonAPI(self.robot_prim)
        xform.SetTranslate(Gf.Vec3d(self.x, self.y, 0.0))
        xform.SetRotate((0.0, 0.0, math.degrees(self.yaw)), UsdGeom.XformCommonAPI.RotationOrderXYZ)

    def make_transform(self, parent: str, child: str, xyz, rpy, stamp):
        msg = self.TransformStamped()
        msg.header.stamp = stamp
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

    def publish_static_tf(self):
        stamp = time_msg(self.sim_time)
        transforms = [
            self.make_transform(self.args.map_frame, self.args.odom_frame, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), stamp),
            self.make_transform(self.args.base_frame, "base_footprint", (0.0, 0.0, -0.06), (0.0, 0.0, 0.0), stamp),
            self.make_transform(
                self.args.base_frame,
                "camera_link",
                (0.34, 0.0, float(self.args.camera_height)),
                (0.0, math.radians(float(self.args.camera_pitch_deg)), 0.0),
                stamp,
            ),
            self.make_transform(
                "camera_link",
                "camera_color_optical_frame",
                (0.0, 0.0, 0.0),
                (-math.pi / 2.0, 0.0, -math.pi / 2.0),
                stamp,
            ),
            self.make_transform(
                "camera_link",
                "camera_depth_optical_frame",
                (0.0, 0.0, 0.0),
                (-math.pi / 2.0, 0.0, -math.pi / 2.0),
                stamp,
            ),
        ]
        self.static_tf_pub.sendTransform(transforms)

    def publish_odom_tf(self):
        stamp = time_msg(self.sim_time)
        odom = self.Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.args.odom_frame
        odom.child_frame_id = self.args.base_frame
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.position.z = 0.0
        qx, qy, qz, qw = quat_from_yaw(self.yaw)
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = self.linear
        odom.twist.twist.angular.z = self.angular
        self.odom_pub.publish(odom)

        tf = self.TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.args.odom_frame
        tf.child_frame_id = self.args.base_frame
        tf.transform.translation.x = self.x
        tf.transform.translation.y = self.y
        tf.transform.translation.z = 0.0
        tf.transform.rotation.x = qx
        tf.transform.rotation.y = qy
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw
        self.tf_pub.sendTransform(tf)

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


def main() -> int:
    args = build_parser().parse_args()

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"renderer": args.renderer, "headless": args.headless})

    import carb
    import omni
    from isaacsim.core.api import SimulationContext
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.stage import add_reference_to_stage, is_stage_loading
    from isaacsim.storage.native import get_assets_root_path, is_file
    from pxr import UsdGeom

    from create_simple_indoor_world import add_navigation_lighting, create_simple_indoor_world
    from spawn_robot_with_realsense import create_camera_ros2_graph, create_clock_graph, create_simple_robot

    enable_extension("isaacsim.ros2.bridge")
    enable_extension("isaacsim.sensors.camera")
    simulation_app.update()

    assets_root = get_assets_root_path()
    if args.list_assets:
        print_asset_report(assets_root, is_file)
        simulation_app.close()
        return 0

    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, "/World")

    world_uri = resolve_asset(assets_root, args.world_usd, WORLD_ASSET_CANDIDATES, is_file)
    if world_uri:
        carb.log_info(f"Loading Isaac environment asset: {world_uri}")
        try:
            add_reference_to_stage(world_uri, "/World/Environment")
            add_navigation_lighting(stage)
        except Exception as exc:
            carb.log_warn(f"Failed to reference world asset '{world_uri}': {exc}; using fallback world.")
            create_simple_indoor_world(stage)
    else:
        carb.log_warn("No matching external Isaac world asset requested/found; using generated hospital navigation world.")
        create_simple_indoor_world(stage)

    robot_uri = resolve_asset(assets_root, args.robot_usd, ROBOT_ASSET_CANDIDATES, is_file)
    if robot_uri:
        carb.log_info(
            f"Robot asset candidate found ({robot_uri}), but generated kinematic base is used for deterministic /cmd_vel control."
        )

    robot_path, camera_path = create_simple_robot(
        stage,
        robot_path="/World/Robot",
        camera_height=args.camera_height,
        camera_pitch_deg=args.camera_pitch_deg,
    )
    create_clock_graph()
    create_camera_ros2_graph(
        "/World/ROS_Camera",
        camera_path,
        width=args.width,
        height=args.height,
        fps=args.fps,
        sim_render_hz=args.physics_hz,
    )

    for _ in range(3):
        simulation_app.update()
    while is_stage_loading():
        simulation_app.update()

    if args.save_stage:
        stage.Export(os.path.expanduser(args.save_stage))
        carb.log_info(f"Saved Isaac stage to {args.save_stage}")

    simulation_context = SimulationContext(stage_units_in_meters=1.0)
    simulation_context.initialize_physics()
    bridge = KinematicRobotBridge(args, robot_path, stage)

    dt = 1.0 / max(args.physics_hz, 1.0)
    simulation_context.play()
    carb.log_info("Isaac RealSense navigation scene is running.")
    try:
        while simulation_app.is_running():
            simulation_context.step(render=True)
            bridge.step(dt)
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()
        simulation_context.stop()
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
