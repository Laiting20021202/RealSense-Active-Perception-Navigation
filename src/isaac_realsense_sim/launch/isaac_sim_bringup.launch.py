import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo
from launch.conditions import IfCondition
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import Command


def generate_launch_description():
    pkg_dir = get_package_share_directory("isaac_realsense_sim")
    robot_xacro = os.path.join(pkg_dir, "urdf", "mobile_robot_realsense.urdf.xacro")
    load_script = os.path.join(pkg_dir, "scripts", "load_isaac_world.py")

    use_sim_time = LaunchConfiguration("use_sim_time")
    isaac_python = LaunchConfiguration("isaac_python")
    start_isaac = LaunchConfiguration("start_isaac")
    headless = LaunchConfiguration("headless")
    world_usd = LaunchConfiguration("world_usd")
    robot_usd = LaunchConfiguration("robot_usd")
    robot_x = LaunchConfiguration("robot_x")
    robot_y = LaunchConfiguration("robot_y")
    robot_yaw = LaunchConfiguration("robot_yaw")
    camera_height = LaunchConfiguration("camera_height")
    camera_pitch_deg = LaunchConfiguration("camera_pitch_deg")
    width = LaunchConfiguration("width")
    height = LaunchConfiguration("height")
    fps = LaunchConfiguration("fps")
    physics_hz = LaunchConfiguration("physics_hz")
    cmd_vel_topic = LaunchConfiguration("cmd_vel_topic")
    odom_topic = LaunchConfiguration("odom_topic")
    camera_pitch_rad = PythonExpression(["float('", camera_pitch_deg, "') * 0.017453292519943295"])

    common_isaac_cmd = [
        isaac_python,
        load_script,
        "--renderer",
        LaunchConfiguration("renderer"),
        "--world-usd",
        world_usd,
        "--robot-usd",
        robot_usd,
        "--robot-x",
        robot_x,
        "--robot-y",
        robot_y,
        "--robot-yaw",
        robot_yaw,
        "--camera-height",
        camera_height,
        "--camera-pitch-deg",
        camera_pitch_deg,
        "--width",
        width,
        "--height",
        height,
        "--fps",
        fps,
        "--physics-hz",
        physics_hz,
        "--cmd-vel-topic",
        cmd_vel_topic,
        "--odom-topic",
        odom_topic,
    ]

    robot_description = ParameterValue(
        Command(
            [
                "xacro ",
                robot_xacro,
                " camera_z:=",
                camera_height,
                " camera_pitch:=",
                camera_pitch_rad,
            ]
        ),
        value_type=str,
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument(
                "isaac_python",
                default_value=EnvironmentVariable("ISAACSIM_PYTHON", default_value="python3"),
                description="Isaac Sim python.sh path. Set ISAACSIM_PYTHON for normal use.",
            ),
            DeclareLaunchArgument("start_isaac", default_value="true"),
            DeclareLaunchArgument("headless", default_value="false"),
            DeclareLaunchArgument("renderer", default_value="RaytracedLighting"),
            DeclareLaunchArgument("world_usd", default_value="fallback"),
            DeclareLaunchArgument("robot_usd", default_value="generated"),
            DeclareLaunchArgument("robot_x", default_value="0.0"),
            DeclareLaunchArgument("robot_y", default_value="0.0"),
            DeclareLaunchArgument("robot_yaw", default_value="0.0"),
            DeclareLaunchArgument("camera_height", default_value="0.38"),
            DeclareLaunchArgument("camera_pitch_deg", default_value="-7.0"),
            DeclareLaunchArgument("width", default_value="640"),
            DeclareLaunchArgument("height", default_value="480"),
            DeclareLaunchArgument("fps", default_value="30.0"),
            DeclareLaunchArgument("physics_hz", default_value="60.0"),
            DeclareLaunchArgument("cmd_vel_topic", default_value="/cmd_vel"),
            DeclareLaunchArgument("odom_topic", default_value="/odom"),
            LogInfo(msg=["[isaac_realsense_sim] Isaac Python: ", isaac_python]),
            LogInfo(msg=["[isaac_realsense_sim] World: ", world_usd, " Robot: ", robot_usd]),
            ExecuteProcess(
                cmd=common_isaac_cmd,
                output="screen",
                condition=IfCondition(
                    PythonExpression(["'", start_isaac, "' == 'true' and '", headless, "' == 'false'"])
                ),
                additional_env={"PYTHONUNBUFFERED": "1"},
            ),
            ExecuteProcess(
                cmd=common_isaac_cmd + ["--headless"],
                output="screen",
                condition=IfCondition(
                    PythonExpression(["'", start_isaac, "' == 'true' and '", headless, "' == 'true'"])
                ),
                additional_env={"PYTHONUNBUFFERED": "1"},
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="screen",
                parameters=[{"use_sim_time": use_sim_time, "robot_description": robot_description}],
            ),
        ]
    )
