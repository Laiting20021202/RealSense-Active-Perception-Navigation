from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("rgb_topic", default_value="/camera/color/image_raw"),
            DeclareLaunchArgument("depth_topic", default_value="/camera/aligned_depth_to_color/image_raw"),
            DeclareLaunchArgument("camera_info_topic", default_value="/camera/color/camera_info"),
            DeclareLaunchArgument("instruction_topic", default_value="/user_instruction"),
            DeclareLaunchArgument("goal_topic", default_value="/goal_pose"),
            DeclareLaunchArgument("selected_pixel_topic", default_value="/robopoint/selected_pixel"),
            DeclareLaunchArgument("response_topic", default_value="/robopoint/response"),
            DeclareLaunchArgument("object_point_topic", default_value="/robopoint/object_point"),
            DeclareLaunchArgument("debug_goal_topic", default_value="/robopoint/goal_pose"),
            DeclareLaunchArgument("debug_marker_topic", default_value="/robopoint/debug_marker"),
            DeclareLaunchArgument("global_frame", default_value="odom"),
            DeclareLaunchArgument("camera_frame", default_value="camera_color_optical_frame"),
            DeclareLaunchArgument("robot_base_frame", default_value="base_link"),
            DeclareLaunchArgument("stand_off_distance", default_value="0.6"),
            DeclareLaunchArgument("depth_search_radius", default_value="5"),
            DeclareLaunchArgument("min_valid_depth", default_value="0.1"),
            DeclareLaunchArgument("max_valid_depth", default_value="10.0"),
            DeclareLaunchArgument("publish_debug_marker", default_value="true"),
            DeclareLaunchArgument("use_mock_robopoint", default_value="true"),
            DeclareLaunchArgument("mock_reasoning_delay_sec", default_value="0.6"),
            DeclareLaunchArgument("mock_min_candidate_pixels", default_value="80"),
            DeclareLaunchArgument("mock_min_color_fraction", default_value="0.0002"),
            Node(
                package="isaac_realsense_sim",
                executable="robopoint_goal_bridge_node",
                name="robopoint_goal_bridge_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": LaunchConfiguration("use_sim_time"),
                        "rgb_topic": LaunchConfiguration("rgb_topic"),
                        "depth_topic": LaunchConfiguration("depth_topic"),
                        "camera_info_topic": LaunchConfiguration("camera_info_topic"),
                        "instruction_topic": LaunchConfiguration("instruction_topic"),
                        "goal_topic": LaunchConfiguration("goal_topic"),
                        "selected_pixel_topic": LaunchConfiguration("selected_pixel_topic"),
                        "response_topic": LaunchConfiguration("response_topic"),
                        "object_point_topic": LaunchConfiguration("object_point_topic"),
                        "debug_goal_topic": LaunchConfiguration("debug_goal_topic"),
                        "debug_marker_topic": LaunchConfiguration("debug_marker_topic"),
                        "global_frame": LaunchConfiguration("global_frame"),
                        "camera_frame": LaunchConfiguration("camera_frame"),
                        "robot_base_frame": LaunchConfiguration("robot_base_frame"),
                        "stand_off_distance": LaunchConfiguration("stand_off_distance"),
                        "depth_search_radius": LaunchConfiguration("depth_search_radius"),
                        "min_valid_depth": LaunchConfiguration("min_valid_depth"),
                        "max_valid_depth": LaunchConfiguration("max_valid_depth"),
                        "publish_debug_marker": LaunchConfiguration("publish_debug_marker"),
                        "use_mock_robopoint": LaunchConfiguration("use_mock_robopoint"),
                        "mock_reasoning_delay_sec": LaunchConfiguration("mock_reasoning_delay_sec"),
                        "mock_min_candidate_pixels": LaunchConfiguration("mock_min_candidate_pixels"),
                        "mock_min_color_fraction": LaunchConfiguration("mock_min_color_fraction"),
                    }
                ],
            ),
        ]
    )
