import os
from glob import glob

from setuptools import find_packages, setup

package_name = "hybrid_rl_exploration_bringup"


def package_files(directory):
    files = []
    for root, _, filenames in os.walk(directory):
        for filename in filenames:
            files.append(os.path.join(root, filename))
    return files


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*.yaml") + glob("config/*.lua")),
        (f"share/{package_name}/maps", glob("maps/*.yaml") + glob("maps/*.pgm")),
        (f"share/{package_name}/worlds", glob("worlds/*.world") + glob("worlds/*.sdf")),
        (f"share/{package_name}/rviz", glob("rviz/*.rviz")),
        *[
            (os.path.join("share", package_name, os.path.dirname(path)), [path])
            for path in package_files("models")
        ],
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="laiting",
    maintainer_email="laiting@example.com",
    description="Bringup resources for RealSense-only hybrid RL exploration.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "spawn_simple_entity = hybrid_rl_exploration_bringup.spawn_simple_entity:main",
            "reference_map_publisher_node = hybrid_rl_exploration_bringup.reference_map_publisher_node:main",
            "moving_obstacle_controller_node = hybrid_rl_exploration_bringup.moving_obstacle_controller_node:main",
            "mouse_goal_follower_node = hybrid_rl_exploration_bringup.mouse_goal_follower_node:main",
        ],
    },
)
