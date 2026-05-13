# Topic Interface

## Isaac Sim Publishes

| Topic | Type | Frame |
|---|---|---|
| `/clock` | `rosgraph_msgs/Clock` | n/a |
| `/tf` | `tf2_msgs/TFMessage` | dynamic `odom -> base_link` |
| `/tf_static` | `tf2_msgs/TFMessage` | `map -> odom`, base/camera frames |
| `/odom` | `nav_msgs/Odometry` | `odom`, child `base_link` |
| `/camera/color/image_raw` | `sensor_msgs/Image` | `camera_color_optical_frame` |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | `camera_color_optical_frame` |
| `/camera/depth/image_rect_raw` | `sensor_msgs/Image` | `camera_depth_optical_frame` |
| `/camera/depth/camera_info` | `sensor_msgs/CameraInfo` | `camera_depth_optical_frame` |
| `/camera/depth/color/points` | `sensor_msgs/PointCloud2` | `camera_depth_optical_frame` |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | `camera_color_optical_frame` |
| `/camera/aligned_depth_to_color/camera_info` | `sensor_msgs/CameraInfo` | `camera_color_optical_frame` |

## Isaac Sim Subscribes

| Topic | Type | Purpose |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | Kinematic mobile base command |

## Adapters Publish

| Topic | Type | Source |
|---|---|---|
| `/depth_scan` | `sensor_msgs/LaserScan` | `/camera/depth/image_rect_raw` |
| `/camera/depth/image_rect_vis` | `sensor_msgs/Image` | `/camera/depth/image_rect_raw` |
| `/map` | `nav_msgs/OccupancyGrid` | `maps/isaac_hospital_map.yaml`, aligned with default `world_usd:=fallback` |
| `/map_display` | `nav_msgs/OccupancyGrid` | same generated map for RViz compatibility |
| `/filtered_points` | `sensor_msgs/PointCloud2` | `/camera/depth/color/points` |
| `/cmd_vel_marker` | `visualization_msgs/Marker` | `/cmd_vel` |
| `/custom_nav/min_depth` | `std_msgs/Float32` | `/rl_observation` |
| `/custom_nav/front_min_depth` | `std_msgs/Float32` | `/rl_observation` |
| `/custom_nav/goal_distance` | `std_msgs/Float32` | `/goal_pose + /odom` |
| `/custom_nav/goal_heading` | `std_msgs/Float32` | `/goal_pose + /odom` |

## RoboPoint Goal Bridge

| Topic | Type | Direction | Purpose |
|---|---|---|---|
| `/user_instruction` | `std_msgs/String` | Subscribe | Natural-language command such as `走到三角錐前` |
| `/camera/color/image_raw` | `sensor_msgs/Image` | Subscribe | RGB frame for RoboPoint visual grounding |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | Subscribe | Depth aligned to RGB pixels for 2D-to-3D projection |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | Subscribe | RGB intrinsics and optical frame |
| `/robopoint/selected_pixel` | `geometry_msgs/PointStamped` | Publish | Selected image pixel: `x=u`, `y=v`, `z=depth_m` when available |
| `/robopoint/response` | `std_msgs/String` | Publish | Natural-language bridge response, including `找不到` refusals |
| `/goal_pose` | `geometry_msgs/PoseStamped` | Publish | Final navigation goal for the custom RL system |
| `/robopoint/object_point` | `geometry_msgs/PointStamped` | Publish | Detected object point transformed to `global_frame` |
| `/robopoint/goal_pose` | `geometry_msgs/PoseStamped` | Publish | Debug copy of the stand-off goal |
| `/robopoint/debug_marker` | `visualization_msgs/Marker` | Publish | RViz object marker, goal marker, and direction arrow |

## RoboPoint GUI

| Topic | Type | Direction | Purpose |
|---|---|---|---|
| `/camera/color/image_raw` | `sensor_msgs/Image` | Subscribe | Live RGB preview |
| `/robopoint/selected_pixel` | `geometry_msgs/PointStamped` | Subscribe | Red/yellow overlay point in the GUI |
| `/robopoint/response` | `std_msgs/String` | Subscribe | Dialogue response shown in the GUI chat box |
| `/user_instruction` | `std_msgs/String` | Publish | Text entered in the GUI command box |

## Existing Navigation Publishes

| Topic | Type | Source |
|---|---|---|
| `/rl_observation` | `std_msgs/Float32MultiArray` | `realsense_observation_node` |
| `/rl_cmd_vel` | `geometry_msgs/Twist` | planner |
| `/cmd_vel` | `geometry_msgs/Twist` | `safety_filter_node` |
| `/local_map` | `nav_msgs/OccupancyGrid` | optional `depth_sector_mapper_node` RealSense local map |
| `/local_map_display` | `nav_msgs/OccupancyGrid` | optional `depth_sector_mapper_node` RViz local map |
| `/global_plan` | `nav_msgs/Path` | planner/debug |
| `/td3_local_path` | `nav_msgs/Path` | `drl_goal_planner_node` |
| `/drl_goal_markers` | `visualization_msgs/MarkerArray` | planner |
