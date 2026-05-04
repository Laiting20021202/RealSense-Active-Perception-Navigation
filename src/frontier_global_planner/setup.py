from setuptools import find_packages, setup

package_name = "frontier_global_planner"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="laiting",
    maintainer_email="laiting@example.com",
    description="Frontier detection and global exploration subgoal selection.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "frontier_global_planner_node = frontier_global_planner.frontier_global_planner_node:main",
        ],
    },
)
