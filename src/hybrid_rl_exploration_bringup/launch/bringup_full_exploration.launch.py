import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    bringup_dir = get_package_share_directory("hybrid_rl_exploration_bringup")
    gazebo_dir = get_package_share_directory("gazebo_ros")

    default_world = os.path.join(bringup_dir, "worlds", "large_house_world.world")
    robot_urdf = os.path.join(
        bringup_dir, "models", "simple_realsense_diffbot", "simple_realsense_diffbot.urdf"
    )
    rviz_config = os.path.join(bringup_dir, "rviz", "hybrid_rl_clean.rviz")

    with open(robot_urdf, "r", encoding="utf-8") as handle:
        robot_description = handle.read()

    use_sim_time = LaunchConfiguration("use_sim_time")
    world = LaunchConfiguration("world")
    gui = LaunchConfiguration("gui")
    use_rviz = LaunchConfiguration("use_rviz")
    use_slam = LaunchConfiguration("use_slam")
    use_odom_mapper = LaunchConfiguration("use_odom_mapper")
    use_depth_debug_mapper = LaunchConfiguration("use_depth_debug_mapper")
    enable_moving_obstacles = LaunchConfiguration("enable_moving_obstacles")
    autostart_exploration = LaunchConfiguration("autostart_exploration")
    x_pose = LaunchConfiguration("x_pose")
    y_pose = LaunchConfiguration("y_pose")
    z_pose = LaunchConfiguration("z_pose")
    yaw = LaunchConfiguration("yaw")

    config = lambda name: os.path.join(bringup_dir, "config", name)

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("world", default_value=default_world),
            DeclareLaunchArgument("gui", default_value="true"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            DeclareLaunchArgument("use_slam", default_value="false"),
            DeclareLaunchArgument("use_odom_mapper", default_value="true"),
            DeclareLaunchArgument("use_depth_debug_mapper", default_value="false"),
            DeclareLaunchArgument("enable_moving_obstacles", default_value="true"),
            DeclareLaunchArgument("autostart_exploration", default_value="true"),
            DeclareLaunchArgument("x_pose", default_value="-12.0"),
            DeclareLaunchArgument("y_pose", default_value="0.0"),
            DeclareLaunchArgument("z_pose", default_value="0.05"),
            DeclareLaunchArgument("yaw", default_value="0.0"),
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
                parameters=[
                    {"robot_description": robot_description, "use_sim_time": use_sim_time}
                ],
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
                        # depthimage_to_laserscan only changes the header frame.
                        # The projected scan is planar in the camera/body frame,
                        # so keep it in camera_link for stable odom-frame mapping.
                        "output_frame": "camera_link",
                    }
                ],
            ),
            Node(
                package="cartographer_ros",
                executable="cartographer_node",
                name="cartographer_node",
                output="screen",
                condition=IfCondition(use_slam),
                arguments=[
                    "-configuration_directory",
                    os.path.join(bringup_dir, "config"),
                    "-configuration_basename",
                    "cartographer_realsense.lua",
                ],
                remappings=[
                    ("scan", "/depth_scan"),
                    ("odom", "/odom"),
                ],
                parameters=[{"use_sim_time": use_sim_time}],
            ),
            Node(
                package="cartographer_ros",
                executable="cartographer_occupancy_grid_node",
                name="cartographer_occupancy_grid_node",
                output="screen",
                condition=IfCondition(use_slam),
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "resolution": 0.05,
                        "publish_period_sec": 0.5,
                    }
                ],
            ),
            Node(
                package="realsense_observation",
                executable="realsense_observation_node",
                name="realsense_observation_node",
                output="screen",
                parameters=[config("realsense_observation.yaml"), {"use_sim_time": use_sim_time}],
            ),
            Node(
                package="realsense_observation",
                executable="depth_sector_mapper_node",
                name="depth_sector_mapper_node",
                output="screen",
                condition=IfCondition(use_odom_mapper),
                parameters=[
                    config("depth_sector_mapper.yaml"),
                    {"use_sim_time": use_sim_time},
                ],
            ),
            Node(
                package="realsense_observation",
                executable="depth_sector_mapper_node",
                name="depth_debug_mapper_node",
                output="screen",
                condition=IfCondition(use_depth_debug_mapper),
                parameters=[
                    config("depth_sector_mapper.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "map_topic": "/depth_debug_map",
                        "display_map_topic": "/depth_debug_map_display",
                    },
                ],
            ),
            Node(
                package="active_perception",
                executable="active_perception_node",
                name="active_perception_node",
                output="screen",
                parameters=[config("active_perception.yaml"), {"use_sim_time": use_sim_time}],
            ),
            Node(
                package="frontier_global_planner",
                executable="frontier_global_planner_node",
                name="frontier_global_planner_node",
                output="screen",
                parameters=[
                    config("frontier_planner.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "autostart_exploration": ParameterValue(
                            autostart_exploration, value_type=bool
                        ),
                    },
                ],
            ),
            Node(
                package="rl_local_planner",
                executable="rl_local_planner_node",
                name="rl_local_planner_node",
                output="screen",
                parameters=[config("rl_local_planner.yaml"), {"use_sim_time": use_sim_time}],
            ),
            Node(
                package="recovery_manager",
                executable="recovery_manager_node",
                name="recovery_manager_node",
                output="screen",
                parameters=[config("recovery_manager.yaml"), {"use_sim_time": use_sim_time}],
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
    )
