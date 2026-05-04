import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bringup_dir = get_package_share_directory("hybrid_rl_exploration_bringup")
    algorithm = LaunchConfiguration("algorithm")
    timesteps = LaunchConfiguration("timesteps")
    output_dir = LaunchConfiguration("output_dir")
    dry_run = LaunchConfiguration("dry_run")

    return LaunchDescription(
        [
            DeclareLaunchArgument("gui", default_value="false"),
            DeclareLaunchArgument("dry_run", default_value="true"),
            DeclareLaunchArgument("algorithm", default_value="ppo"),
            DeclareLaunchArgument("timesteps", default_value="10000"),
            DeclareLaunchArgument("output_dir", default_value="runs/realsense_exploration"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(bringup_dir, "launch", "bringup_full_exploration.launch.py")
                ),
                launch_arguments={
                    "world": os.path.join(bringup_dir, "worlds", "large_house_world.world"),
                    "gui": LaunchConfiguration("gui"),
                    "use_rviz": "false",
                }.items(),
            ),
            Node(
                package="rl_local_planner",
                executable="train_rl_policy",
                output="screen",
                condition=IfCondition(dry_run),
                arguments=[
                    "--algorithm",
                    algorithm,
                    "--timesteps",
                    timesteps,
                    "--output-dir",
                    output_dir,
                    "--dry-run",
                ],
            ),
            Node(
                package="rl_local_planner",
                executable="train_rl_policy",
                output="screen",
                condition=UnlessCondition(dry_run),
                arguments=[
                    "--algorithm",
                    algorithm,
                    "--timesteps",
                    timesteps,
                    "--output-dir",
                    output_dir,
                ],
            ),
        ]
    )
