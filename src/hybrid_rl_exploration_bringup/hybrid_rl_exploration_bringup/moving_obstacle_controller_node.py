import math
from dataclasses import dataclass
from typing import Dict, List

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


@dataclass
class ObstacleProfile:
    name: str
    axis: str
    amplitude: float
    period: float
    phase: float


class MovingObstacleControllerNode(Node):
    """Publishes cmd_vel for planar-move Gazebo boxes to simulate pedestrians."""

    def __init__(self) -> None:
        super().__init__("moving_obstacle_controller_node")

        self.declare_parameter("enabled", True)
        self.declare_parameter("update_rate_hz", 15.0)
        self.declare_parameter("stop_on_shutdown", True)
        self.declare_parameter("max_linear_speed", 0.8)

        self.declare_parameter("obstacle_names", ["ped_box_1", "ped_box_2", "ped_box_3"])
        self.declare_parameter("motion_axis", ["y", "x", "y"])
        self.declare_parameter("amplitudes", [2.2, 1.8, 1.5])
        self.declare_parameter("periods", [11.0, 9.0, 8.5])
        self.declare_parameter("phase_offsets", [0.0, 1.57, 3.14])

        self.enabled = bool(self.get_parameter("enabled").value)
        self.stop_on_shutdown = bool(self.get_parameter("stop_on_shutdown").value)
        self.max_linear_speed = max(0.05, float(self.get_parameter("max_linear_speed").value))
        self.profiles = self._build_profiles()
        self.cmd_publishers: Dict[str, object] = {
            profile.name: self.create_publisher(Twist, f"/{profile.name}/cmd_vel", 10)
            for profile in self.profiles
        }

        rate_hz = max(1.0, float(self.get_parameter("update_rate_hz").value))
        self._timer = self.create_timer(1.0 / rate_hz, self._on_timer)
        self._start_time = self._clock_seconds()

        topic_summary = ", ".join(f"/{p.name}/cmd_vel({p.axis})" for p in self.profiles)
        self.get_logger().info(
            f"Moving obstacles: enabled={self.enabled}, max_speed={self.max_linear_speed:.2f}, "
            f"topics=[{topic_summary}]"
        )

    def _build_profiles(self) -> List[ObstacleProfile]:
        names = [str(v) for v in list(self.get_parameter("obstacle_names").value)]
        axes = [str(v).lower() for v in list(self.get_parameter("motion_axis").value)]
        amps = [float(v) for v in list(self.get_parameter("amplitudes").value)]
        periods = [max(0.5, float(v)) for v in list(self.get_parameter("periods").value)]
        phases = [float(v) for v in list(self.get_parameter("phase_offsets").value)]

        count = min(len(names), len(axes), len(amps), len(periods), len(phases))
        if count == 0:
            self.get_logger().warn("No valid moving obstacle profile configured.")
            return []
        if count != len(names):
            self.get_logger().warn("Parameter length mismatch. Truncating to shortest array length.")

        profiles: List[ObstacleProfile] = []
        for i in range(count):
            axis = "x" if axes[i] == "x" else "y"
            profiles.append(
                ObstacleProfile(
                    name=names[i],
                    axis=axis,
                    amplitude=max(0.0, amps[i]),
                    period=periods[i],
                    phase=phases[i],
                )
            )
        return profiles

    def _on_timer(self) -> None:
        if not self.enabled:
            return
        t = self._clock_seconds() - self._start_time
        for profile in self.profiles:
            omega = 2.0 * math.pi / profile.period
            speed = profile.amplitude * omega * math.cos(omega * t + profile.phase)
            speed = max(-self.max_linear_speed, min(self.max_linear_speed, speed))
            msg = Twist()
            msg.linear.x = speed
            self.cmd_publishers[profile.name].publish(msg)

    def send_stop(self) -> None:
        stop = Twist()
        for publisher in self.cmd_publishers.values():
            publisher.publish(stop)

    def _clock_seconds(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MovingObstacleControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.stop_on_shutdown:
            node.send_stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
