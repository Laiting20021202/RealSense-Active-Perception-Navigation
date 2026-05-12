# Isaac Sim Integration Notes

## Existing ROS2 Packages

Main packages in this repository:

- `hybrid_rl_exploration_bringup`: launch files, Gazebo-era worlds, config, RViz, helper nodes.
- `realsense_observation`: depth image to RL observation and optional pseudo scan/debug topics.
- `rl_local_planner`: custom navigation policies and planners.
- `active_perception`: base-scan or camera-pan active perception behavior.
- `frontier_global_planner`: frontier goal selection from an occupancy grid.
- `recovery_manager`: stuck detection and recovery command generation.
- `safety_filter`: final velocity arbiter, publishes the robot `/cmd_vel`.
- `isaac_realsense_sim`: Isaac Sim 4.5 + RealSense-like RGB-D + RViz integration added for this workflow.

There are no C++ nodes in the current repo; all nodes are Python ROS2 nodes.

## Existing Launch Files

The original bringup package contains:

- `bringup_full_exploration.launch.py`
- `bringup_drl_goal_navigation.launch.py`
- `bringup_stretch3_goal_navigation.launch.py`
- `bringup_stretch3_mapless_navigation.launch.py`
- `follow_td3_mouse_goal.launch.py`
- `train_rl_exploration.launch.py`
- `evaluate_rl_exploration.launch.py`
- world convenience launchers such as `bringup_large_house.launch.py`, `bringup_large_maze.launch.py`, `bringup_large_room_obstacle.launch.py`, `bringup_office_world.launch.py`

The Isaac integration package adds:

- `isaac_sim_bringup.launch.py`
- `custom_navigation_bringup.launch.py`
- `rviz.launch.py`
- `full_system.launch.py`

## Existing Nodes

Important existing node executables:

- `realsense_observation_node`
- `depth_sector_mapper_node`
- `rl_local_planner_node`
- `drl_goal_planner_node`
- `drl_mapless_goal_planner_node`
- `active_perception_node`
- `frontier_global_planner_node`
- `recovery_manager_node`
- `safety_filter_node`
- `mouse_goal_follower_node`
- `moving_obstacle_controller_node`
- `reference_map_publisher_node`

Isaac integration node executables:

- `depth_to_scan`
- `pointcloud_filter`
- `realsense_topic_adapter`
- `goal_publisher`
- `tf_debug_node`
- `observation_debugger`
- `cmd_vel_marker`

## Navigation Inputs

The custom navigation system primarily needs:

- `/goal_pose` (`geometry_msgs/PoseStamped`)
- `/odom` (`nav_msgs/Odometry`)
- `/depth_scan` (`sensor_msgs/LaserScan`) generated from RealSense depth
- `/camera/depth/image_rect_raw` (`sensor_msgs/Image`)
- `/camera/depth/camera_info` (`sensor_msgs/CameraInfo`)
- `/tf` and `/tf_static`

Optional inputs used by broader exploration modes:

- `/map` (`nav_msgs/OccupancyGrid`)
- `/frontier_goal`
- `/global_plan`
- `/rl_observation`
- `/head_swing_state`
- `/stuck_status`

## Navigation Outputs

Planner and safety outputs:

- `drl_goal_planner_node` publishes `/rl_cmd_vel`.
- `drl_mapless_goal_planner_node` publishes `/rl_cmd_vel`.
- `rl_local_planner_node` publishes `/rl_cmd_vel`.
- `active_perception_node` can publish `/scan_cmd_vel`.
- `recovery_manager_node` can publish `/recovery_cmd_vel`.
- `safety_filter_node` arbitrates those commands and publishes the final `/cmd_vel`.

So yes: the existing system already has a `/cmd_vel` output path, but the final robot command is expected to come from `safety_filter_node`.

## RealSense Topic Expectations

Existing configs already expect RealSense-style depth topics:

- `/camera/depth/image_rect_raw`
- `/camera/depth/camera_info`

The Isaac integration publishes/normalizes:

- `/camera/color/image_raw`
- `/camera/color/camera_info`
- `/camera/depth/image_rect_raw`
- `/camera/depth/image_rect_vis` for RViz-friendly depth preview
- `/camera/depth/camera_info`
- `/camera/depth/color/points`
- `/camera/aligned_depth_to_color/image_raw`
- `/camera/aligned_depth_to_color/camera_info`

The custom planner still prefers `/depth_scan`, so `isaac_realsense_sim/depth_to_scan` converts depth images to `LaserScan`.
The scan is published in `base_link` frame so RViz and the mapper do not interpret optical-frame axes as a rotating planar laser.

The package now includes a generated hospital map:

- `maps/isaac_hospital_map.pgm`
- `maps/isaac_hospital_map.yaml`

This map is generated from the same `scripts/hospital_layout.py` geometry as the default `world_usd:=fallback` Isaac world. `static_map_publisher` publishes it on `/map` and `/map_display`; the RealSense online mapper is remapped to `/local_map` when enabled.

If `world_usd` is overridden with an external USD such as `/Isaac/Environments/Hospital/hospital.usd`, that external scene will not necessarily match `isaac_hospital_map.pgm`.

## Required Isaac Sim Outputs

Isaac Sim must provide:

- `/clock`
- `/tf`
- `/tf_static`
- `/odom`
- RealSense-like RGB/depth/camera_info/pointcloud topics

Isaac Sim must subscribe to:

- `/cmd_vel`

The custom navigation launch subscribes to `/goal_pose`; Isaac itself does not need to consume goals.

## TF Contract

Target tree:

```text
map
└── odom
    └── base_link
        ├── base_footprint
        └── camera_link
            ├── camera_color_optical_frame
            └── camera_depth_optical_frame
```

The Isaac standalone script publishes `map -> odom` as static, `odom -> base_link` dynamically, and camera/base static transforms. `robot_state_publisher` publishes the same robot model for RViz.

## Models And Policies

Trained models found in this repo:

- `src/rl_local_planner/models/td3_velodyne_actor.pth`
- `src/rl_local_planner/models/rtd3_velodyne_candidate_20260506_201446_t332765_sr0.80.tar.gz`
- `src/rtd3_velodyne_candidate_20260506_201446_t332765_sr0.80.tar.gz`

RL / active perception code found:

- TD3 actor and RTD3 LSTM actor classes in `drl_goal_planner_node.py`.
- Stable-Baselines PPO/SAC/TD3 hooks in `drl_mapless_goal_planner_node.py`.
- Gym-style training/evaluation code in `mapless_goal_env.py`, `realsense_exploration_env.py`, `train_rl_policy.py`, and `evaluate_policy.py`.
- Active perception/base scan logic in `active_perception_node.py`.
- Observation generation from RealSense depth in `realsense_observation_node.py`.

## Default Isaac Integration Choice

`custom_navigation_bringup.launch.py` defaults to `planner_type=drl_goal` with:

- `planning_map_source=topic`
- `use_global_planner=true`
- `/goal_pose + /odom + /depth_scan + /map -> /global_plan -> /rl_cmd_vel`
- `safety_filter_node -> /cmd_vel`

This keeps the decision loop inside the existing custom navigation stack and avoids Nav2 and `carter_navigation`.
