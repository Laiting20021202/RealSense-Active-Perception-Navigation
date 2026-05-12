import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    sim_dir = get_package_share_directory("isaac_realsense_sim")
    bringup_dir = get_package_share_directory("hybrid_rl_exploration_bringup")
    planner_dir = get_package_share_directory("rl_local_planner")
    sim_config = lambda name: os.path.join(sim_dir, "config", name)
    nav_config = lambda name: os.path.join(bringup_dir, "config", name)
    default_map_yaml = os.path.join(sim_dir, "maps", "isaac_hospital_map.yaml")
    default_td3_actor = os.path.join(
        planner_dir,
        "models",
        "rtd3_velodyne_candidate_20260506_201446_t332765_sr0.80.tar.gz",
    )

    use_sim_time = LaunchConfiguration("use_sim_time")
    planner_type = LaunchConfiguration("planner_type")
    goal_topic = LaunchConfiguration("goal_topic")
    odom_topic = LaunchConfiguration("odom_topic")
    scan_topic = LaunchConfiguration("scan_topic")
    cmd_vel_topic = LaunchConfiguration("cmd_vel_topic")

    use_drl_goal = IfCondition(PythonExpression(["'", planner_type, "' == 'drl_goal'"]))
    use_mapless = IfCondition(PythonExpression(["'", planner_type, "' == 'mapless'"]))

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument(
                "planner_type",
                default_value="drl_goal",
                description="drl_goal uses the packaged TD3/RTD3 actor; mapless uses the mapless planner.",
            ),
            DeclareLaunchArgument("goal_topic", default_value="/goal_pose"),
            DeclareLaunchArgument("odom_topic", default_value="/odom"),
            DeclareLaunchArgument("scan_topic", default_value="/depth_scan"),
            DeclareLaunchArgument("cmd_vel_topic", default_value="/cmd_vel"),
            DeclareLaunchArgument("enable_static_map", default_value="true"),
            DeclareLaunchArgument("map_yaml", default_value=default_map_yaml),
            DeclareLaunchArgument("enable_depth_mapper", default_value="true"),
            DeclareLaunchArgument("enable_active_perception", default_value="false"),
            DeclareLaunchArgument("enable_observation_debugger", default_value="true"),
            DeclareLaunchArgument("enable_cmd_vel_marker", default_value="true"),
            DeclareLaunchArgument("enable_pointcloud_filter", default_value="true"),
            DeclareLaunchArgument("enable_depth_visualizer", default_value="true"),
            DeclareLaunchArgument("enable_topic_adapter", default_value="false"),
            DeclareLaunchArgument("enable_global_planner", default_value="true"),
            DeclareLaunchArgument("local_planner_mode", default_value="td3_torch"),
            DeclareLaunchArgument("td3_actor_path", default_value=default_td3_actor),
            DeclareLaunchArgument("td3_heading_blend", default_value="0.55"),
            DeclareLaunchArgument("clearance_cost_weight", default_value="3.50"),
            DeclareLaunchArgument("clearance_cost_radius", default_value="1.25"),
            DeclareLaunchArgument("publish_initial_goal", default_value="false"),
            DeclareLaunchArgument("initial_goal_x", default_value="3.0"),
            DeclareLaunchArgument("initial_goal_y", default_value="2.0"),
            DeclareLaunchArgument("initial_goal_yaw", default_value="0.0"),
            DeclareLaunchArgument("goal_frame", default_value="odom"),
            Node(
                package="isaac_realsense_sim",
                executable="static_map_publisher",
                name="static_map_publisher",
                output="screen",
                condition=IfCondition(LaunchConfiguration("enable_static_map")),
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "map_yaml": LaunchConfiguration("map_yaml"),
                        "map_topic": "/map",
                        "display_map_topic": "/map_display",
                        "frame_id": "odom",
                    }
                ],
            ),
            Node(
                package="isaac_realsense_sim",
                executable="realsense_topic_adapter",
                name="realsense_topic_adapter",
                output="screen",
                condition=IfCondition(LaunchConfiguration("enable_topic_adapter")),
                parameters=[sim_config("realsense_params.yaml"), {"use_sim_time": use_sim_time}],
            ),
            Node(
                package="isaac_realsense_sim",
                executable="depth_to_scan",
                name="depth_to_scan",
                output="screen",
                parameters=[sim_config("realsense_params.yaml"), {"use_sim_time": use_sim_time}],
            ),
            Node(
                package="isaac_realsense_sim",
                executable="depth_image_visualizer",
                name="depth_image_visualizer",
                output="screen",
                condition=IfCondition(LaunchConfiguration("enable_depth_visualizer")),
                parameters=[sim_config("realsense_params.yaml"), {"use_sim_time": use_sim_time}],
            ),
            Node(
                package="isaac_realsense_sim",
                executable="pointcloud_filter",
                name="pointcloud_filter",
                output="screen",
                condition=IfCondition(LaunchConfiguration("enable_pointcloud_filter")),
                parameters=[sim_config("realsense_params.yaml"), {"use_sim_time": use_sim_time}],
            ),
            Node(
                package="realsense_observation",
                executable="realsense_observation_node",
                name="realsense_observation_node",
                output="screen",
                parameters=[
                    nav_config("realsense_observation.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "depth_image_topic": "/camera/depth/image_rect_raw",
                        "camera_info_topic": "/camera/depth/camera_info",
                        "scan_topic": "/rl_depth_scan_debug",
                        "publish_laserscan": False,
                        "odom_topic": odom_topic,
                        "user_goal_topic": goal_topic,
                        "depth_max": 8.0,
                    },
                ],
            ),
            Node(
                package="realsense_observation",
                executable="depth_sector_mapper_node",
                name="depth_sector_mapper_node",
                output="screen",
                condition=IfCondition(LaunchConfiguration("enable_depth_mapper")),
                parameters=[
                    nav_config("depth_sector_mapper.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "scan_topic": scan_topic,
                        "odom_topic": odom_topic,
                        "map_topic": "/local_map",
                        "display_map_topic": "/local_map_display",
                        "map_frame": "odom",
                    },
                ],
            ),
            Node(
                package="active_perception",
                executable="active_perception_node",
                name="active_perception_node",
                output="screen",
                condition=IfCondition(LaunchConfiguration("enable_active_perception")),
                parameters=[nav_config("active_perception.yaml"), {"use_sim_time": use_sim_time}],
            ),
            Node(
                package="rl_local_planner",
                executable="drl_goal_planner_node",
                name="drl_goal_planner_node",
                output="screen",
                condition=use_drl_goal,
                parameters=[
                    nav_config("drl_goal_planner.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "goal_topic": goal_topic,
                        "odom_topic": odom_topic,
                        "scan_topic": scan_topic,
                        "cmd_topic": "/rl_cmd_vel",
                        "planning_map_source": "topic",
                        "planning_map_topic": "/map",
                        "planning_map_unknown_is_occupied": True,
                        "use_global_planner": LaunchConfiguration("enable_global_planner"),
                        "publish_planner_map": False,
                        "map_frame": "odom",
                        "local_planner_mode": LaunchConfiguration("local_planner_mode"),
                        "td3_actor_path": LaunchConfiguration("td3_actor_path"),
                        "td3_heading_blend": LaunchConfiguration("td3_heading_blend"),
                        "clearance_cost_weight": LaunchConfiguration("clearance_cost_weight"),
                        "clearance_cost_radius": LaunchConfiguration("clearance_cost_radius"),
                        "inflation_radius": 0.38,
                        "td3_linear_floor": 0.10,
                        "max_linear_velocity": 0.45,
                        "min_linear_velocity": 0.05,
                        "stop_distance": 0.50,
                        "warning_distance": 1.10,
                    },
                ],
            ),
            Node(
                package="rl_local_planner",
                executable="drl_mapless_goal_planner_node",
                name="drl_mapless_goal_planner_node",
                output="screen",
                condition=use_mapless,
                parameters=[
                    nav_config("drl_mapless_goal_planner.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "goal_topic": goal_topic,
                        "odom_topic": odom_topic,
                        "scan_topic": scan_topic,
                        "cmd_topic": "/rl_cmd_vel",
                        "map_frame": "odom",
                    },
                ],
            ),
            Node(
                package="safety_filter",
                executable="safety_filter_node",
                name="safety_filter_node",
                output="screen",
                parameters=[
                    nav_config("safety_filter.yaml"),
                    {
                        "use_sim_time": use_sim_time,
                        "scan_topic": scan_topic,
                        "cmd_vel_topic": cmd_vel_topic,
                        "stop_distance": 0.50,
                        "warning_distance": 1.05,
                        "hard_stop_distance": 0.34,
                        "side_warning_distance": 0.65,
                        "scan_front_angle_deg": 24.0,
                        "max_linear_velocity": 0.45,
                    },
                ],
            ),
            Node(
                package="isaac_realsense_sim",
                executable="observation_debugger",
                name="observation_debugger",
                output="screen",
                condition=IfCondition(LaunchConfiguration("enable_observation_debugger")),
                parameters=[sim_config("realsense_params.yaml"), {"use_sim_time": use_sim_time}],
            ),
            Node(
                package="isaac_realsense_sim",
                executable="cmd_vel_marker",
                name="cmd_vel_marker",
                output="screen",
                condition=IfCondition(LaunchConfiguration("enable_cmd_vel_marker")),
                parameters=[sim_config("realsense_params.yaml"), {"use_sim_time": use_sim_time}],
            ),
            Node(
                package="isaac_realsense_sim",
                executable="goal_publisher",
                name="initial_goal_publisher",
                output="screen",
                condition=IfCondition(LaunchConfiguration("publish_initial_goal")),
                arguments=[
                    "--x",
                    LaunchConfiguration("initial_goal_x"),
                    "--y",
                    LaunchConfiguration("initial_goal_y"),
                    "--yaw",
                    LaunchConfiguration("initial_goal_yaw"),
                    "--frame-id",
                    LaunchConfiguration("goal_frame"),
                    "--topic",
                    goal_topic,
                ],
                parameters=[{"use_sim_time": use_sim_time}],
            ),
        ]
    )
