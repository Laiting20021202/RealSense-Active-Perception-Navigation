import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    bringup_dir = get_package_share_directory("hybrid_rl_exploration_bringup")
    return LaunchDescription(
        [
            DeclareLaunchArgument("gui", default_value="true"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(bringup_dir, "launch", "bringup_full_exploration.launch.py")
                ),
                launch_arguments={
                    "world": os.path.join(bringup_dir, "worlds", "large_room_obstacle_world.world"),
                    "gui": LaunchConfiguration("gui"),
                    "use_rviz": LaunchConfiguration("use_rviz"),
                    "x_pose": "-7.5",
                    "y_pose": "-7.5",
                    "yaw": "0.0",
                }.items(),
            ),
        ]
    )
