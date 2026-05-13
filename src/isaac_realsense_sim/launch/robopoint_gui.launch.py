from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("rgb_topic", default_value="/camera/color/image_raw"),
            DeclareLaunchArgument("instruction_topic", default_value="/user_instruction"),
            DeclareLaunchArgument("selected_pixel_topic", default_value="/robopoint/selected_pixel"),
            DeclareLaunchArgument("response_topic", default_value="/robopoint/response"),
            DeclareLaunchArgument("window_title", default_value="RoboPoint Goal GUI"),
            DeclareLaunchArgument("max_display_width", default_value="900"),
            DeclareLaunchArgument("max_display_height", default_value="540"),
            DeclareLaunchArgument("refresh_ms", default_value="66"),
            Node(
                package="isaac_realsense_sim",
                executable="robopoint_gui_node",
                name="robopoint_gui_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": LaunchConfiguration("use_sim_time"),
                        "rgb_topic": LaunchConfiguration("rgb_topic"),
                        "instruction_topic": LaunchConfiguration("instruction_topic"),
                        "selected_pixel_topic": LaunchConfiguration("selected_pixel_topic"),
                        "response_topic": LaunchConfiguration("response_topic"),
                        "window_title": LaunchConfiguration("window_title"),
                        "max_display_width": LaunchConfiguration("max_display_width"),
                        "max_display_height": LaunchConfiguration("max_display_height"),
                        "refresh_ms": LaunchConfiguration("refresh_ms"),
                    }
                ],
            ),
        ]
    )
