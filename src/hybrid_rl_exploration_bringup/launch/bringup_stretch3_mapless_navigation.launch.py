import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bringup_dir = get_package_share_directory("hybrid_rl_exploration_bringup")
    rviz_config = os.path.join(bringup_dir, "rviz", "hybrid_rl_clean.rviz")
    config = lambda name: os.path.join(bringup_dir, "config", name)

    use_sim_time = LaunchConfiguration("use_sim_time")
    use_rviz = LaunchConfiguration("use_rviz")
    depth_topic = LaunchConfiguration("depth_topic")
    camera_info_topic = LaunchConfiguration("camera_info_topic")
    depth_output_frame = LaunchConfiguration("depth_output_frame")
    scan_topic = LaunchConfiguration("scan_topic")
    odom_topic = LaunchConfiguration("odom_topic")
    cmd_vel_topic = LaunchConfiguration("cmd_vel_topic")
    goal_topic = LaunchConfiguration("goal_topic")

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            DeclareLaunchArgument("depth_topic", default_value="/camera/camera/depth/image_rect_raw"),
            DeclareLaunchArgument("camera_info_topic", default_value="/camera/camera/depth/camera_info"),
            DeclareLaunchArgument("depth_output_frame", default_value="base_link"),
            DeclareLaunchArgument("scan_topic", default_value="/depth_scan"),
            DeclareLaunchArgument("odom_topic", default_value="/stretch/odom"),
            DeclareLaunchArgument("cmd_vel_topic", default_value="/stretch/cmd_vel"),
            DeclareLaunchArgument("goal_topic", default_value="/goal_pose"),
            Node(
                package="depthimage_to_laserscan",
                executable="depthimage_to_laserscan_node",
                name="depthimage_to_laserscan",
                output="screen",
                remappings=[
                    ("depth", depth_topic),
                    ("depth_camera_info", camera_info_topic),
                    ("scan", scan_topic),
                ],
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "scan_time": 0.05,
                        "range_min": 0.25,
                        "range_max": 5.0,
                        "scan_height": 8,
                        "output_frame": depth_output_frame,
                    }
                ],
            ),
            Node(
                package="realsense_observation",
                executable="realsense_observation_node",
                name="realsense_observation_node",
                output="screen",
                parameters=[
                    config("realsense_observation.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "depth_image_topic": depth_topic,
                        "camera_info_topic": camera_info_topic,
                        "odom_topic": odom_topic,
                        "user_goal_topic": goal_topic,
                    },
                ],
            ),
            Node(
                package="rl_local_planner",
                executable="drl_mapless_goal_planner_node",
                name="drl_mapless_goal_planner_node",
                output="screen",
                parameters=[
                    config("drl_mapless_goal_planner.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "goal_topic": goal_topic,
                        "odom_topic": odom_topic,
                        "scan_topic": scan_topic,
                        "cmd_topic": "/rl_cmd_vel",
                    },
                ],
            ),
            Node(
                package="safety_filter",
                executable="safety_filter_node",
                name="safety_filter_node",
                output="screen",
                parameters=[
                    config("safety_filter.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "scan_topic": scan_topic,
                        "cmd_vel_topic": cmd_vel_topic,
                    },
                ],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                arguments=["-d", rviz_config],
                parameters=[{"use_sim_time": use_sim_time}],
                condition=IfCondition(use_rviz),
            ),
        ]
    )

