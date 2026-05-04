from glob import glob

from setuptools import find_packages, setup

package_name = "rl_local_planner"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/models", glob("models/*")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="laiting",
    maintainer_email="laiting@example.com",
    description="RL-ready local planner with heuristic MVP policy and Gymnasium environment interface.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "rl_local_planner_node = rl_local_planner.rl_local_planner_node:main",
            "drl_goal_planner_node = rl_local_planner.drl_goal_planner_node:main",
            "drl_mapless_goal_planner_node = rl_local_planner.drl_mapless_goal_planner_node:main",
            "train_rl_policy = rl_local_planner.train_rl_policy:main",
            "evaluate_policy = rl_local_planner.evaluate_policy:main",
        ],
    },
)
