import math
from typing import Optional, Tuple

import rclpy
from geometry_msgs.msg import PointStamped, Pose, PoseStamped
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
from nav_msgs.msg import Odometry
from rclpy.node import Node
from visualization_msgs.msg import InteractiveMarker, InteractiveMarkerControl, InteractiveMarkerFeedback, Marker


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def quaternion_from_yaw(yaw: float) -> Tuple[float, float]:
    return math.sin(yaw * 0.5), math.cos(yaw * 0.5)


class MouseGoalFollowerNode(Node):
    """Publishes a moving goal pose from an RViz interactive marker."""

    def __init__(self) -> None:
        super().__init__("mouse_goal_follower_node")

        self.declare_parameter("goal_topic", "/goal_pose")
        self.declare_parameter("clicked_point_topic", "/clicked_point")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("marker_frame", "odom")
        self.declare_parameter("marker_namespace", "mouse_goal")
        self.declare_parameter("marker_name", "td3_mouse_goal")
        self.declare_parameter("visual_marker_topic", "/td3_follow_goal_marker")
        self.declare_parameter("marker_scale", 0.9)
        self.declare_parameter("marker_z", 0.05)
        self.declare_parameter("publish_rate", 15.0)
        self.declare_parameter("publish_when_idle", True)
        self.declare_parameter("align_goal_yaw_to_robot", True)
        self.declare_parameter("accept_external_goal_updates", True)
        self.declare_parameter("spawn_ahead_distance", 1.0)
        self.declare_parameter("seed_goal_from_odom", False)
        self.declare_parameter("default_goal_x", -10.0)
        self.declare_parameter("default_goal_y", 0.0)

        self.goal_topic = str(self.get_parameter("goal_topic").value)
        self.marker_frame = str(self.get_parameter("marker_frame").value)
        self.marker_name = str(self.get_parameter("marker_name").value)
        self.visual_marker_topic = str(self.get_parameter("visual_marker_topic").value)
        self.marker_scale = float(self.get_parameter("marker_scale").value)
        self.marker_z = float(self.get_parameter("marker_z").value)
        self.publish_when_idle = bool(self.get_parameter("publish_when_idle").value)
        self.align_goal_yaw_to_robot = bool(self.get_parameter("align_goal_yaw_to_robot").value)
        self.accept_external_goal_updates = bool(
            self.get_parameter("accept_external_goal_updates").value
        )
        self.spawn_ahead_distance = float(self.get_parameter("spawn_ahead_distance").value)
        self.seed_goal_from_odom = bool(self.get_parameter("seed_goal_from_odom").value)

        self.robot_pose: Optional[Tuple[float, float, float]] = None
        self.goal_pose = Pose()
        self.goal_pose.position.x = float(self.get_parameter("default_goal_x").value)
        self.goal_pose.position.y = float(self.get_parameter("default_goal_y").value)
        self.goal_pose.position.z = self.marker_z
        self.goal_pose.orientation.w = 1.0
        self.goal_active = False
        self.auto_seeded_from_odom = False
        self.last_goal_publish_time = -1.0

        self.goal_pub = self.create_publisher(PoseStamped, self.goal_topic, 10)
        self.visual_marker_pub = self.create_publisher(Marker, self.visual_marker_topic, 10)
        if self.accept_external_goal_updates:
            self.create_subscription(
                PoseStamped,
                self.goal_topic,
                self.external_goal_callback,
                10,
            )
        self.create_subscription(
            PointStamped,
            str(self.get_parameter("clicked_point_topic").value),
            self.clicked_point_callback,
            10,
        )
        self.create_subscription(
            Odometry,
            str(self.get_parameter("odom_topic").value),
            self.odom_callback,
            20,
        )

        namespace = str(self.get_parameter("marker_namespace").value).strip("/")
        self.marker_server = InteractiveMarkerServer(self, namespace)
        self.create_marker(self.goal_pose)

        publish_rate = max(1.0, float(self.get_parameter("publish_rate").value))
        self.create_timer(1.0 / publish_rate, self.publish_goal_timer)

        self.get_logger().info(
            f"Mouse goal follower ready. Drag interactive marker namespace='/{namespace}' "
            f"or click Publish Point on {self.get_parameter('clicked_point_topic').value}. "
            f"Output goal topic: {self.goal_topic}"
        )

    def create_marker(self, pose: Pose) -> None:
        marker = InteractiveMarker()
        marker.header.frame_id = self.marker_frame
        marker.name = self.marker_name
        marker.description = "TD3 Goal (Drag Me)"
        marker.scale = max(0.2, self.marker_scale)
        marker.pose = pose

        visual = Marker()
        visual.type = Marker.CYLINDER
        visual.scale.x = self.marker_scale * 0.35
        visual.scale.y = self.marker_scale * 0.35
        visual.scale.z = self.marker_scale * 0.12
        visual.color.r = 1.0
        visual.color.g = 0.2
        visual.color.b = 0.2
        visual.color.a = 0.95
        visual.pose.position.z = self.marker_scale * 0.06

        visual_control = InteractiveMarkerControl()
        visual_control.always_visible = True
        visual_control.markers.append(visual)
        marker.controls.append(visual_control)

        move_control = InteractiveMarkerControl()
        move_control.name = "move_xy"
        move_control.orientation.w = 1.0
        move_control.orientation.x = 0.0
        move_control.orientation.y = 1.0
        move_control.orientation.z = 0.0
        move_control.interaction_mode = InteractiveMarkerControl.MOVE_PLANE
        marker.controls.append(move_control)

        rotate_control = InteractiveMarkerControl()
        rotate_control.name = "rotate_z"
        rotate_control.orientation.w = 1.0
        rotate_control.orientation.x = 0.0
        rotate_control.orientation.y = 1.0
        rotate_control.orientation.z = 0.0
        rotate_control.interaction_mode = InteractiveMarkerControl.ROTATE_AXIS
        marker.controls.append(rotate_control)

        self.marker_server.insert(marker, feedback_callback=self.feedback_callback)
        self.marker_server.applyChanges()

    def odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        self.robot_pose = (float(p.x), float(p.y), float(yaw))

        if self.auto_seeded_from_odom or not self.seed_goal_from_odom:
            return
        # Seed marker once near robot so the first drag is convenient.
        gx = float(p.x) + self.spawn_ahead_distance * math.cos(yaw)
        gy = float(p.y) + self.spawn_ahead_distance * math.sin(yaw)
        self.goal_pose.position.x = gx
        self.goal_pose.position.y = gy
        self.goal_pose.position.z = self.marker_z
        qz, qw = quaternion_from_yaw(yaw)
        self.goal_pose.orientation.z = qz
        self.goal_pose.orientation.w = qw
        self.marker_server.setPose(self.marker_name, self.goal_pose)
        self.marker_server.applyChanges()
        self.auto_seeded_from_odom = True

    def clicked_point_callback(self, msg: PointStamped) -> None:
        self.goal_pose.position.x = msg.point.x
        self.goal_pose.position.y = msg.point.y
        self.goal_pose.position.z = self.marker_z
        if self.align_goal_yaw_to_robot and self.robot_pose is not None:
            rx, ry, _ = self.robot_pose
            yaw = math.atan2(msg.point.y - ry, msg.point.x - rx)
            qz, qw = quaternion_from_yaw(yaw)
            self.goal_pose.orientation.z = qz
            self.goal_pose.orientation.w = qw
        self.goal_active = True
        self.marker_server.setPose(self.marker_name, self.goal_pose)
        self.marker_server.applyChanges()
        self.publish_goal()

    def feedback_callback(self, feedback: InteractiveMarkerFeedback) -> None:
        if feedback.event_type not in (
            InteractiveMarkerFeedback.POSE_UPDATE,
            InteractiveMarkerFeedback.MOUSE_UP,
        ):
            return

        pose = feedback.pose
        pose.position.z = self.marker_z
        if self.align_goal_yaw_to_robot and self.robot_pose is not None:
            # Keep goal heading toward robot-target direction while dragging.
            rx, ry, _ = self.robot_pose
            yaw = math.atan2(pose.position.y - ry, pose.position.x - rx)
            qz, qw = quaternion_from_yaw(yaw)
            pose.orientation.z = qz
            pose.orientation.w = qw
            self.marker_server.setPose(self.marker_name, pose)
            self.marker_server.applyChanges()

        self.goal_pose = pose
        self.goal_active = True
        self.publish_goal()

    def external_goal_callback(self, msg: PoseStamped) -> None:
        now = self.now_sec()
        # Ignore self-echo right after publishing.
        if now - self.last_goal_publish_time < 0.12:
            if self.pose_distance(self.goal_pose, msg.pose) < 0.03:
                return

        if self.pose_distance(self.goal_pose, msg.pose) < 0.03:
            return

        pose = msg.pose
        pose.position.z = self.marker_z
        self.goal_pose = pose
        self.goal_active = True
        self.marker_server.setPose(self.marker_name, self.goal_pose)
        self.marker_server.applyChanges()

    def publish_goal_timer(self) -> None:
        if not self.goal_active and not self.publish_when_idle:
            return
        self.publish_goal()
        self.publish_visual_marker()

    def publish_goal(self) -> None:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.marker_frame
        msg.pose = self.goal_pose
        self.last_goal_publish_time = self.now_sec()
        self.goal_pub.publish(msg)

    def publish_visual_marker(self) -> None:
        marker = Marker()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = self.marker_frame
        marker.ns = "td3_follow_goal"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose = self.goal_pose
        marker.pose.position.z = max(self.marker_z, 0.2)
        marker.scale.x = max(0.25, self.marker_scale * 0.35)
        marker.scale.y = max(0.25, self.marker_scale * 0.35)
        marker.scale.z = max(0.25, self.marker_scale * 0.35)
        marker.color.r = 1.0
        marker.color.g = 0.2
        marker.color.b = 0.2
        marker.color.a = 0.95
        self.visual_marker_pub.publish(marker)

    @staticmethod
    def pose_distance(a: Pose, b: Pose) -> float:
        return math.hypot(a.position.x - b.position.x, a.position.y - b.position.y)

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MouseGoalFollowerNode()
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
