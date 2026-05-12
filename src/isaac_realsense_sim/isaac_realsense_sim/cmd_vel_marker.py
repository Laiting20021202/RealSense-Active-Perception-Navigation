import math

import rclpy
from geometry_msgs.msg import Point, Twist
from rclpy.node import Node
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker


class CmdVelMarker(Node):
    """Visualize /cmd_vel as a short arrow in RViz."""

    def __init__(self) -> None:
        super().__init__("cmd_vel_marker")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("marker_topic", "/cmd_vel_marker")
        self.declare_parameter("frame_id", "base_link")
        self.declare_parameter("linear_scale", 1.0)
        self.declare_parameter("angular_scale", 0.4)
        self.declare_parameter("timeout", 0.5)

        self.frame_id = str(self.get_parameter("frame_id").value)
        self.linear_scale = float(self.get_parameter("linear_scale").value)
        self.angular_scale = float(self.get_parameter("angular_scale").value)
        self.timeout = float(self.get_parameter("timeout").value)
        self.last_cmd = Twist()
        self.last_time = -1e9
        self.pub = self.create_publisher(Marker, str(self.get_parameter("marker_topic").value), 10)
        self.create_subscription(Twist, str(self.get_parameter("cmd_vel_topic").value), self.cmd_callback, 10)
        self.create_timer(0.1, self.timer_callback)

    def cmd_callback(self, msg: Twist) -> None:
        self.last_cmd = msg
        self.last_time = self.now_sec()

    def timer_callback(self) -> None:
        marker = Marker()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = self.frame_id
        marker.ns = "cmd_vel"
        marker.id = 0
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.scale.x = 0.04
        marker.scale.y = 0.08
        marker.scale.z = 0.08
        marker.color = ColorRGBA(r=0.1, g=0.55, b=1.0, a=0.85)
        marker.pose.orientation.w = 1.0

        fresh = self.now_sec() - self.last_time <= self.timeout
        linear = self.last_cmd.linear.x if fresh else 0.0
        angular = self.last_cmd.angular.z if fresh else 0.0
        length = max(0.05, abs(linear) * self.linear_scale)
        yaw = angular * self.angular_scale
        if linear < 0.0:
            yaw += math.pi
        start = Point(x=0.0, y=0.0, z=0.18)
        end = Point(x=length * math.cos(yaw), y=length * math.sin(yaw), z=0.18)
        marker.points = [start, end]
        self.pub.publish(marker)

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CmdVelMarker()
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
