# Isaac Hospital Map

`isaac_hospital_map.pgm` and `isaac_hospital_map.yaml` are generated from the same `scripts/hospital_layout.py` geometry used by the default Isaac Sim fallback hospital world.

Use the default `world_usd:=fallback` launch setting when you want this map to align with the Isaac scene. If you override `world_usd` with an external NVIDIA USD asset, this static map is only a reference and may not match that asset.

The map includes the generated VLM/RoboPoint test objects: sofa, round table, traffic cones, wet-floor sign, and potted plants.

The map is published by `isaac_realsense_sim/static_map_publisher` on:

- `/map` for A* planning
- `/map_display` for RViz compatibility

It is intentionally shipped as a plain ROS map pair so RViz can accept `2D Goal Pose` immediately without Nav2 `map_server`.
