import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_dir = get_package_share_directory("isaac_realsense_sim")
    rviz_config = os.path.join(pkg_dir, "config", "rviz_config.rviz")
    robot_xacro = os.path.join(pkg_dir, "urdf", "mobile_robot_realsense.urdf.xacro")
    use_sim_time = LaunchConfiguration("use_sim_time")
    publish_robot_description = LaunchConfiguration("publish_robot_description")
    camera_height = LaunchConfiguration("camera_height")

    robot_description = ParameterValue(
        Command(
            [
                "xacro ",
                robot_xacro,
                " camera_z:=",
                camera_height,
                " camera_pitch:=",
                str(math.radians(-7.0)),
            ]
        ),
        value_type=str,
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("publish_robot_description", default_value="true"),
            DeclareLaunchArgument("camera_height", default_value="0.38"),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher_rviz",
                output="screen",
                condition=IfCondition(publish_robot_description),
                parameters=[{"use_sim_time": use_sim_time, "robot_description": robot_description}],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                arguments=["-d", rviz_config],
                parameters=[{"use_sim_time": use_sim_time}],
            ),
        ]
    )
