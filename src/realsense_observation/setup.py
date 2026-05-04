from setuptools import find_packages, setup

package_name = "realsense_observation"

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
    description="RealSense depth image to RL observation and pseudo LaserScan conversion.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "realsense_observation_node = realsense_observation.realsense_observation_node:main",
            "depth_sector_mapper_node = realsense_observation.depth_sector_mapper_node:main",
        ],
    },
)
