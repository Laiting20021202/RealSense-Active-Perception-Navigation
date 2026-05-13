import os
from glob import glob

from setuptools import find_packages, setup


package_name = "isaac_realsense_sim"


def package_files(directory):
    files = []
    for root, _, filenames in os.walk(directory):
        if "__pycache__" in root.split(os.sep):
            continue
        for filename in filenames:
            if filename.endswith((".pyc", ".pyo")):
                continue
            files.append(os.path.join(root, filename))
    return files


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "README.md"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*.yaml") + glob("config/*.rviz")),
        (f"share/{package_name}/maps", glob("maps/*")),
        (f"share/{package_name}/urdf", glob("urdf/*")),
        (f"share/{package_name}/worlds", glob("worlds/*")),
        (f"share/{package_name}/docs", glob("docs/*.md")),
        *[
            (os.path.join("share", package_name, os.path.dirname(path)), [path])
            for path in package_files("scripts")
        ],
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="laiting",
    maintainer_email="laiting@example.com",
    description="Isaac Sim 4.5 RealSense-only robot simulation integration for custom RL navigation.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "depth_to_scan = isaac_realsense_sim.depth_to_scan:main",
            "depth_image_visualizer = isaac_realsense_sim.depth_image_visualizer:main",
            "pointcloud_filter = isaac_realsense_sim.pointcloud_filter:main",
            "realsense_topic_adapter = isaac_realsense_sim.realsense_topic_adapter:main",
            "static_map_publisher = isaac_realsense_sim.static_map_publisher:main",
            "goal_publisher = isaac_realsense_sim.goal_publisher:main",
            "tf_debug_node = isaac_realsense_sim.tf_debug_node:main",
            "observation_debugger = isaac_realsense_sim.observation_debugger:main",
            "cmd_vel_marker = isaac_realsense_sim.cmd_vel_marker:main",
            "robopoint_goal_bridge_node = isaac_realsense_sim.robopoint_goal_bridge_node:main",
            "robopoint_gui_node = isaac_realsense_sim.robopoint_gui_node:main",
        ],
    },
)
