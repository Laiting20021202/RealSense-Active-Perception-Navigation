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
    default_map = os.path.join(bringup_dir, "maps", "demo_empty.yaml")

    config = lambda name: os.path.join(bringup_dir, "config", name)

    use_sim_time = LaunchConfiguration("use_sim_time")
    use_rviz = LaunchConfiguration("use_rviz")
    map_yaml = LaunchConfiguration("map_yaml")
    depth_topic = LaunchConfiguration("depth_topic")
    camera_info_topic = LaunchConfiguration("camera_info_topic")
    depth_output_frame = LaunchConfiguration("depth_output_frame")
    scan_topic = LaunchConfiguration("scan_topic")
    odom_topic = LaunchConfiguration("odom_topic")
    odom_frame = LaunchConfiguration("odom_frame")
    base_frame = LaunchConfiguration("base_frame")
    cmd_vel_topic = LaunchConfiguration("cmd_vel_topic")
    goal_topic = LaunchConfiguration("goal_topic")

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            DeclareLaunchArgument(
                "map_yaml",
                default_value=default_map,
                description="Absolute path to nav2 map YAML for localization/planning.",
            ),
            DeclareLaunchArgument("depth_topic", default_value="/camera/camera/depth/image_rect_raw"),
            DeclareLaunchArgument("camera_info_topic", default_value="/camera/camera/depth/camera_info"),
            DeclareLaunchArgument("depth_output_frame", default_value="base_link"),
            DeclareLaunchArgument("scan_topic", default_value="/depth_scan"),
            DeclareLaunchArgument("odom_topic", default_value="/stretch/odom"),
            DeclareLaunchArgument("odom_frame", default_value="odom"),
            DeclareLaunchArgument("base_frame", default_value="base_link"),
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
                package="nav2_map_server",
                executable="map_server",
                name="map_server",
                output="screen",
                parameters=[{"use_sim_time": use_sim_time, "yaml_filename": map_yaml}],
            ),
            Node(
                package="nav2_amcl",
                executable="amcl",
                name="amcl",
                output="screen",
                parameters=[
                    config("amcl_realsense.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "base_frame_id": base_frame,
                        "odom_frame_id": odom_frame,
                    },
                ],
                remappings=[("scan", scan_topic)],
            ),
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager_localization",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "autostart": True,
                        "node_names": ["map_server", "amcl"],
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
                        "scan_topic": "/rl_depth_scan_debug",
                        "odom_topic": odom_topic,
                        "user_goal_topic": goal_topic,
                    },
                ],
            ),
            Node(
                package="rl_local_planner",
                executable="drl_goal_planner_node",
                name="drl_goal_planner_node",
                output="screen",
                parameters=[
                    config("drl_goal_planner_stretch3.yaml"),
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
