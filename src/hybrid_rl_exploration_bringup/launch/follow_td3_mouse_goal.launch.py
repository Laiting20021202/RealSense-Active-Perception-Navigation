import os
import socket

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _find_free_port(start: int = 11345, end: int = 13000) -> int:
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


def generate_launch_description():
    bringup_dir = get_package_share_directory("hybrid_rl_exploration_bringup")
    gazebo_dir = get_package_share_directory("gazebo_ros")

    default_world = os.path.join(bringup_dir, "worlds", "large_house_world.world")
    robot_urdf = os.path.join(
        bringup_dir, "models", "simple_realsense_diffbot", "simple_realsense_diffbot.urdf"
    )
    rviz_config = os.path.join(bringup_dir, "rviz", "hybrid_rl_follow_mouse.rviz")
    follow_goal_topic = "/td3_follow_goal"

    with open(robot_urdf, "r", encoding="utf-8") as handle:
        robot_description = handle.read()

    use_sim_time = LaunchConfiguration("use_sim_time")
    world = LaunchConfiguration("world")
    gui = LaunchConfiguration("gui")
    use_rviz = LaunchConfiguration("use_rviz")
    enable_moving_obstacles = LaunchConfiguration("enable_moving_obstacles")
    x_pose = LaunchConfiguration("x_pose")
    y_pose = LaunchConfiguration("y_pose")
    z_pose = LaunchConfiguration("z_pose")
    yaw = LaunchConfiguration("yaw")
    gazebo_master_uri = LaunchConfiguration("gazebo_master_uri")
    clean_start = LaunchConfiguration("clean_start")

    config = lambda name: os.path.join(bringup_dir, "config", name)

    startup_actions = [
        IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(gazebo_dir, "launch", "gzserver.launch.py")),
                launch_arguments={"world": world, "verbose": "false"}.items(),
        ),
        IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(gazebo_dir, "launch", "gzclient.launch.py")),
                condition=IfCondition(gui),
        ),
        Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                output="screen",
                parameters=[{"robot_description": robot_description, "use_sim_time": use_sim_time}],
        ),
        Node(
                package="hybrid_rl_exploration_bringup",
                executable="spawn_simple_entity",
                arguments=[
                    "--file",
                    robot_urdf,
                    "--entity",
                    "realsense_diffbot",
                    "--x",
                    x_pose,
                    "--y",
                    y_pose,
                    "--z",
                    z_pose,
                    "--yaw",
                    yaw,
                ],
                output="screen",
        ),
        Node(
                package="hybrid_rl_exploration_bringup",
                executable="moving_obstacle_controller_node",
                name="moving_obstacle_controller_node",
                output="screen",
                condition=IfCondition(enable_moving_obstacles),
                parameters=[config("moving_obstacles.yaml"), {"use_sim_time": use_sim_time}],
        ),
        Node(
                package="depthimage_to_laserscan",
                executable="depthimage_to_laserscan_node",
                name="depthimage_to_laserscan",
                output="screen",
                remappings=[
                    ("depth", "/camera/depth/image_rect_raw"),
                    ("depth_camera_info", "/camera/depth/camera_info"),
                    ("scan", "/depth_scan"),
                ],
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "scan_time": 0.05,
                        "range_min": 0.25,
                        "range_max": 5.0,
                        "scan_height": 8,
                        "output_frame": "camera_link",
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
                    {"use_sim_time": use_sim_time, "user_goal_topic": follow_goal_topic},
                ],
        ),
        Node(
                package="hybrid_rl_exploration_bringup",
                executable="mouse_goal_follower_node",
                name="mouse_goal_follower_node",
                output="screen",
                parameters=[
                    config("mouse_goal_follower.yaml"),
                    {"use_sim_time": use_sim_time, "goal_topic": follow_goal_topic},
                ],
        ),
        Node(
                package="rl_local_planner",
                executable="drl_goal_planner_node",
                name="drl_goal_planner_node",
                output="screen",
                parameters=[
                    config("drl_goal_planner.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "world_file": world,
                        "goal_topic": follow_goal_topic,
                        "use_global_planner": False,
                        "td3_use_path_subgoal": False,
                        "path_topic": "/global_plan",
                        "local_path_topic": "/td3_local_path",
                    },
                ],
        ),
        Node(
                package="safety_filter",
                executable="safety_filter_node",
                name="safety_filter_node",
                output="screen",
                parameters=[config("safety_filter.yaml"), {"use_sim_time": use_sim_time}],
        ),
        Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                arguments=["-d", rviz_config],
                condition=IfCondition(use_rviz),
                parameters=[{"use_sim_time": use_sim_time}],
        ),
    ]

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("world", default_value=default_world),
            DeclareLaunchArgument("gui", default_value="true"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            DeclareLaunchArgument("enable_moving_obstacles", default_value="true"),
            DeclareLaunchArgument("x_pose", default_value="-12.0"),
            DeclareLaunchArgument("y_pose", default_value="0.0"),
            DeclareLaunchArgument("z_pose", default_value="0.05"),
            DeclareLaunchArgument("yaw", default_value="0.0"),
            DeclareLaunchArgument("clean_start", default_value="true"),
            DeclareLaunchArgument(
                "gazebo_master_uri", default_value=f"http://127.0.0.1:{_find_free_port()}"
            ),
            SetEnvironmentVariable(name="GAZEBO_MASTER_URI", value=gazebo_master_uri),
            LogInfo(msg=["[follow_td3_mouse_goal] GAZEBO_MASTER_URI=", gazebo_master_uri]),
            ExecuteProcess(
                cmd=["python3", "-m", "hybrid_rl_exploration_bringup.cleanup_navigation_processes"],
                condition=IfCondition(clean_start),
                output="screen",
            ),
            TimerAction(period=1.5, actions=startup_actions),
        ]
    )
