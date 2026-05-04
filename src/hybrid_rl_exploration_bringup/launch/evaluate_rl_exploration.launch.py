import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bringup_dir = get_package_share_directory("hybrid_rl_exploration_bringup")
    return LaunchDescription(
        [
            DeclareLaunchArgument("gui", default_value="false"),
            DeclareLaunchArgument("algorithm", default_value="ppo"),
            DeclareLaunchArgument("model_path", default_value=""),
            DeclareLaunchArgument("episodes", default_value="5"),
            DeclareLaunchArgument("output_dir", default_value="runs/realsense_exploration_eval"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(bringup_dir, "launch", "bringup_full_exploration.launch.py")
                ),
                launch_arguments={
                    "world": os.path.join(bringup_dir, "worlds", "office_like_world.world"),
                    "gui": LaunchConfiguration("gui"),
                    "use_rviz": "false",
                }.items(),
            ),
            Node(
                package="rl_local_planner",
                executable="evaluate_policy",
                output="screen",
                arguments=[
                    "--algorithm",
                    LaunchConfiguration("algorithm"),
                    "--model-path",
                    LaunchConfiguration("model_path"),
                    "--episodes",
                    LaunchConfiguration("episodes"),
                    "--output-dir",
                    LaunchConfiguration("output_dir"),
                ],
            ),
        ]
    )
