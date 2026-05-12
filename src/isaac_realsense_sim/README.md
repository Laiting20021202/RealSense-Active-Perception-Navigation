# Isaac RealSense Sim

Isaac Sim 4.5 + ROS2 Humble + RViz integration for this repository's existing custom navigation stack.

This package does not use Nav2 and does not depend on `carter_navigation`. Isaac Sim is used only for simulation, sensors, bridge topics, odom/tf, movement, and visualization. Navigation decisions stay in the existing `rl_local_planner`, `realsense_observation`, and `safety_filter` packages.

## System Requirements

- Ubuntu 22.04
- ROS2 Humble
- Isaac Sim 4.5
- RViz2
- `xacro`
- Python packages: `numpy`
- ROS packages: `robot_state_publisher`, `tf2_ros`, `sensor_msgs_py`
- Optional: `cv_bridge`, `image_transport`, `open3d`, `torch`, `stable-baselines3`

## Build

```bash
cd /home/david/Desktop/laiting/rl_base_navigation/isaac_sim_for_navigation/RealSense-Active-Perception-Navigation
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

Set Isaac Sim Python if it is not already in your environment:

```bash
export ISAACSIM_PYTHON=/path/to/isaacsim/python.sh
```

On this machine the environment already exposes `ISAACSIM_PYTHON`, so the launch file can find Isaac Sim without hardcoded paths.

## Start Full System

```bash
ros2 launch isaac_realsense_sim full_system.launch.py
```

Useful launch arguments:

```bash
ros2 launch isaac_realsense_sim full_system.launch.py world_usd:=fallback
ros2 launch isaac_realsense_sim full_system.launch.py world_usd:=/Isaac/Environments/Hospital/hospital.usd
ros2 launch isaac_realsense_sim full_system.launch.py planner_type:=mapless
ros2 launch isaac_realsense_sim full_system.launch.py headless:=true
ros2 launch isaac_realsense_sim full_system.launch.py start_isaac:=false
ros2 launch isaac_realsense_sim full_system.launch.py enable_topic_adapter:=true
```

The default world is `world_usd:=fallback`, a generated hospital-like navigation world. It is generated from the same `scripts/hospital_layout.py` geometry used to build `maps/isaac_hospital_map.pgm`, so the RViz `/map` aligns with the Isaac walls, beds, cabinets, and corridor obstacles. `world_usd:=auto` tries Isaac Sim built-in assets first, and explicit `/Isaac/...usd` paths can still be used when you do not need this static map to match.
`enable_topic_adapter:=true` uses `config/realsense_params.yaml` to relay `/isaac/...` camera names into RealSense wrapper-compatible names.

## Isaac Sim ROS2 Bridge

The standalone Isaac script enables `isaacsim.ros2.bridge` automatically. In the GUI you can also check:

`Window -> Extensions -> isaacsim.ros2.bridge`

If you start Isaac manually, run:

```bash
$ISAACSIM_PYTHON install/isaac_realsense_sim/share/isaac_realsense_sim/scripts/load_isaac_world.py
```

## Asset Selection

List Isaac asset availability:

```bash
$ISAACSIM_PYTHON install/isaac_realsense_sim/share/isaac_realsense_sim/scripts/load_isaac_world.py --list-assets --headless
```

Recommended:

- Robot control: generated `isaac_realsense_sim` mobile base.
- World for aligned RViz planning: `world_usd:=fallback`.
- External visual world: `/Isaac/Environments/Hospital/hospital.usd` if available, but this will not use the generated PGM as an exact map.

See `docs/available_isaac_assets.md`.

## Topics

Expected core topics after launch:

```bash
ros2 topic list | grep -E 'clock|tf|odom|cmd_vel|goal_pose|camera|depth_scan|filtered_points'
```

Important topics:

- `/clock`
- `/tf`
- `/tf_static`
- `/odom`
- `/cmd_vel`
- `/goal_pose`
- `/map`
- `/map_display`
- `/camera/color/image_raw`
- `/camera/color/camera_info`
- `/camera/depth/image_rect_raw`
- `/camera/depth/image_rect_vis`
- `/camera/depth/camera_info`
- `/camera/depth/color/points`
- `/depth_scan`
- `/filtered_points`
- `/rl_observation`
- `/rl_cmd_vel`

## Publish Goal

```bash
ros2 run isaac_realsense_sim goal_publisher --x 3.0 --y 2.0 --yaw 0.0
```

RViz also has the `2D Goal Pose` tool configured for `/goal_pose`.

For a one-shot launch-time test goal:

```bash
ros2 launch isaac_realsense_sim full_system.launch.py publish_initial_goal:=true initial_goal_x:=3.0 initial_goal_y:=2.0 initial_goal_yaw:=0.0
```

## Verify Camera

```bash
ros2 topic hz /camera/color/image_raw
ros2 topic hz /camera/depth/image_rect_raw
ros2 topic hz /camera/depth/color/points
ros2 topic echo /camera/color/camera_info --once
```

RViz displays RGB, `/camera/depth/image_rect_vis` depth preview, the aligned `/map`, `/global_plan`, and the red depth-derived LaserScan. PointCloud2 debug displays are included but disabled by default so they do not obscure the map.

## Static Isaac Hospital Map

This package includes a generated PGM/YAML map:

- `maps/isaac_hospital_map.pgm`
- `maps/isaac_hospital_map.yaml`

`static_map_publisher` publishes it on `/map` for A* and `/map_display` for RViz compatibility. This avoids using Nav2 `map_server` while still giving RViz a stable map for `2D Goal Pose`.

The map matches the default `world_usd:=fallback` world. If you launch a different USD asset, regenerate or replace the map for that asset before expecting A* to line up with the camera view.

The RealSense mapper is still available for debugging, but it is remapped to `/local_map` and `/local_map_display` so it does not overwrite the static hospital map.

## RoboPoint / VLM Objects

The default generated world includes recognizable RGB objects for visual-language tests:

- blue sofa in the waiting area around `(-14.8, 0.85)`
- round table around `(-11.3, 0.75)`
- orange traffic cones around `(-4.7, 0.72)`, `(-4.05, 0.72)`, and `(5.0, -0.72)`
- yellow wet-floor sign around `(9.7, -0.85)`
- green potted plants around `(-16.0, -0.75)` and `(15.8, 0.75)`

Their footprints are included in `isaac_hospital_map.pgm`, so RGB/VLM targets and A* collision geometry stay consistent.

## RTD3 Local Planner Behavior

`full_system.launch.py` defaults to the packaged RTD3/LSTM actor:

`share/rl_local_planner/models/rtd3_velodyne_candidate_20260506_201446_t332765_sr0.80.tar.gz`

The global path is still produced by A*. RTD3 receives a lookahead point on that path plus RealSense scan sectors and adjusts `/rl_cmd_vel` locally. For Isaac testing, the launch file uses `td3_heading_blend:=0.55` and a clearance-aware A* cost so the path prefers higher-clearance routes instead of hugging objects.

To verify the actor is actually loaded:

```bash
ros2 topic echo /td3_status --once
```

Look for `td3_loaded=True`, `policy_kind=rtd3_lstm`, and the `rtd3_velodyne...tar.gz` model name.

## Verify Control

Manual command:

```bash
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}, angular: {z: 0.0}}" -r 10
```

Watch `/odom` and the robot in Isaac/RViz:

```bash
ros2 topic echo /odom
ros2 run tf2_ros tf2_echo odom base_link
```

When the custom planner is active, the path is:

`/goal_pose + /odom + /map + /depth_scan -> /global_plan -> /rl_cmd_vel -> safety_filter -> /cmd_vel -> Isaac robot`

## TD3 / RTD3 Policy

The default `planner_type:=drl_goal` starts `drl_goal_planner_node` and uses the existing config/model path resolution:

- `src/rl_local_planner/models/td3_velodyne_actor.pth`
- `src/rl_local_planner/models/rtd3_velodyne_candidate_20260506_201446_t332765_sr0.80.tar.gz`

Torch is optional at runtime. If the actor cannot load, the existing node falls back to its heuristic local planner.

## RViz Only

```bash
ros2 launch isaac_realsense_sim rviz.launch.py
```

The RViz config shows TF, RobotModel, odom, RGB, depth, `/map`, `/depth_scan`, goal, `/cmd_vel_marker`, and planner paths. PointCloud2 and filtered obstacle cloud displays are available but disabled by default to keep the map readable.

## Troubleshooting

- `package not found`: rebuild and `source install/setup.bash`.
- `xacro not found`: install `ros-humble-xacro`.
- Isaac Sim not found: set `ISAACSIM_PYTHON=/path/to/python.sh`.
- ROS domain mismatch: use the same `ROS_DOMAIN_ID` in Isaac and ROS terminals.
- ROS2 bridge not active: enable `isaacsim.ros2.bridge` in Isaac or use this package's launch script.
- `/clock` empty: Isaac script is not running or simulation is paused.
- `use_sim_time` issue: all launch files default to `use_sim_time:=true`.
- `/cmd_vel` publishes but robot does not move: check `ros2 topic echo /cmd_vel`; `safety_filter` may stop near obstacles.
- `/odom` empty: check the Isaac standalone process output.
- TF broken: run `ros2 run tf2_tools view_frames` and check `map -> odom -> base_link`.
- Camera topic empty: verify Isaac render is running and ROS2 bridge extension loaded.
- RViz image blank: set image reliability to Best Effort if needed.
- PointCloud2 slow: increase `pointcloud_filter.stride` in `config/realsense_params.yaml`.
- QoS mismatch: sensor streams use Best Effort; adapters use sensor QoS.
- Depth scan wrong: tune `scan_height`, `depth_percentile`, and `output_frame`.
- Isaac asset missing: launch with `world_usd:=fallback`.

## No Nav2

This package does not start `nav2_*` nodes, `map_server`, AMCL, lifecycle manager, or `carter_navigation`. The custom navigation system owns all navigation decisions.
