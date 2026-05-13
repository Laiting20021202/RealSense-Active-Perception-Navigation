import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    pkg_dir = get_package_share_directory("isaac_realsense_sim")
    planner_dir = get_package_share_directory("rl_local_planner")
    launch_dir = os.path.join(pkg_dir, "launch")
    default_map_yaml = os.path.join(pkg_dir, "maps", "isaac_hospital_map.yaml")
    default_td3_actor = os.path.join(
        planner_dir,
        "models",
        "rtd3_velodyne_candidate_20260506_201446_t332765_sr0.80.tar.gz",
    )

    use_sim_time = LaunchConfiguration("use_sim_time")
    use_rviz = LaunchConfiguration("use_rviz")

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            DeclareLaunchArgument("start_isaac", default_value="true"),
            DeclareLaunchArgument("headless", default_value="false"),
            DeclareLaunchArgument("world_usd", default_value="fallback"),
            DeclareLaunchArgument("robot_usd", default_value="generated"),
            DeclareLaunchArgument("planner_type", default_value="drl_goal"),
            DeclareLaunchArgument("enable_static_map", default_value="true"),
            DeclareLaunchArgument("map_yaml", default_value=default_map_yaml),
            DeclareLaunchArgument("enable_global_planner", default_value="true"),
            DeclareLaunchArgument("local_planner_mode", default_value="td3_torch"),
            DeclareLaunchArgument("td3_actor_path", default_value=default_td3_actor),
            DeclareLaunchArgument("td3_heading_blend", default_value="0.55"),
            DeclareLaunchArgument("clearance_cost_weight", default_value="3.50"),
            DeclareLaunchArgument("clearance_cost_radius", default_value="1.25"),
            DeclareLaunchArgument("enable_depth_visualizer", default_value="true"),
            DeclareLaunchArgument("enable_topic_adapter", default_value="false"),
            DeclareLaunchArgument("enable_robopoint_bridge", default_value="false"),
            DeclareLaunchArgument("enable_robopoint_gui", default_value="false"),
            DeclareLaunchArgument("mock_reasoning_delay_sec", default_value="0.6"),
            DeclareLaunchArgument("mock_min_candidate_pixels", default_value="80"),
            DeclareLaunchArgument("mock_min_color_fraction", default_value="0.0002"),
            DeclareLaunchArgument("publish_initial_goal", default_value="false"),
            DeclareLaunchArgument("initial_goal_x", default_value="3.0"),
            DeclareLaunchArgument("initial_goal_y", default_value="2.0"),
            DeclareLaunchArgument("initial_goal_yaw", default_value="0.0"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(launch_dir, "isaac_sim_bringup.launch.py")),
                launch_arguments={
                    "use_sim_time": use_sim_time,
                    "start_isaac": LaunchConfiguration("start_isaac"),
                    "headless": LaunchConfiguration("headless"),
                    "world_usd": LaunchConfiguration("world_usd"),
                    "robot_usd": LaunchConfiguration("robot_usd"),
                }.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(launch_dir, "custom_navigation_bringup.launch.py")),
                launch_arguments={
                    "use_sim_time": use_sim_time,
                    "planner_type": LaunchConfiguration("planner_type"),
                    "enable_static_map": LaunchConfiguration("enable_static_map"),
                    "map_yaml": LaunchConfiguration("map_yaml"),
                    "enable_global_planner": LaunchConfiguration("enable_global_planner"),
                    "local_planner_mode": LaunchConfiguration("local_planner_mode"),
                    "td3_actor_path": LaunchConfiguration("td3_actor_path"),
                    "td3_heading_blend": LaunchConfiguration("td3_heading_blend"),
                    "clearance_cost_weight": LaunchConfiguration("clearance_cost_weight"),
                    "clearance_cost_radius": LaunchConfiguration("clearance_cost_radius"),
                    "enable_depth_visualizer": LaunchConfiguration("enable_depth_visualizer"),
                    "enable_topic_adapter": LaunchConfiguration("enable_topic_adapter"),
                    "publish_initial_goal": LaunchConfiguration("publish_initial_goal"),
                    "initial_goal_x": LaunchConfiguration("initial_goal_x"),
                    "initial_goal_y": LaunchConfiguration("initial_goal_y"),
                    "initial_goal_yaw": LaunchConfiguration("initial_goal_yaw"),
                }.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(launch_dir, "robopoint_goal_bridge.launch.py")),
                condition=IfCondition(LaunchConfiguration("enable_robopoint_bridge")),
                launch_arguments={
                    "use_sim_time": use_sim_time,
                    "mock_reasoning_delay_sec": LaunchConfiguration("mock_reasoning_delay_sec"),
                    "mock_min_candidate_pixels": LaunchConfiguration("mock_min_candidate_pixels"),
                    "mock_min_color_fraction": LaunchConfiguration("mock_min_color_fraction"),
                }.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(launch_dir, "robopoint_gui.launch.py")),
                condition=IfCondition(LaunchConfiguration("enable_robopoint_gui")),
                launch_arguments={
                    "use_sim_time": use_sim_time,
                }.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(launch_dir, "rviz.launch.py")),
                condition=IfCondition(use_rviz),
                launch_arguments={
                    "use_sim_time": use_sim_time,
                    "publish_robot_description": "false",
                }.items(),
            ),
        ]
    )
