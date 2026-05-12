# Available Isaac Assets

This repo now includes a runtime asset check:

```bash
$ISAACSIM_PYTHON install/isaac_realsense_sim/share/isaac_realsense_sim/scripts/load_isaac_world.py --list-assets --headless
```

The script uses Isaac Sim's `get_assets_root_path()` and `is_file()` APIs, so it checks the same local/Nucleus asset database Isaac Sim uses at runtime.

## Checked On This Machine

Command checked on 2026-05-12:

```bash
$ISAACSIM_PYTHON install/isaac_realsense_sim/share/isaac_realsense_sim/scripts/load_isaac_world.py --list-assets --headless
```

Isaac asset root reported by Isaac Sim:

```text
https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5
```

All robot and world candidates below returned available (`ok`) on this machine. If you later switch Isaac Sim to a local Nucleus or offline asset folder, rerun the command above and update the launch argument with `world_usd:=fallback` or an absolute USD path if needed.

## Robot USD Candidates

These paths were found referenced by the installed Isaac Sim 4.5 examples/docs and are checked at runtime:

| Candidate | Why useful |
|---|---|
| `/Isaac/Robots/NVIDIA/Carter/nova_carter/nova_carter.usd` | AMR-style Carter base, good size for indoor navigation and sensor mounting. |
| `/Isaac/Robots/Carter/carter_v1.usd` | Legacy Carter differential-drive mobile robot asset. |
| `/Isaac/Robots/Jetbot/jetbot.usd` | Small differential-drive base; useful for light tests. |
| `/Isaac/Robots/Kaya/kaya.usd` | Holonomic base; useful if you later test non-differential policies. |

Recommended for this integration: the generated `isaac_realsense_sim` base for control, with Nova Carter as the best visual/reference asset if you later want to replace the generated base with a full articulation.

Reason: the generated base gives deterministic `/cmd_vel -> /odom -> /tf` behavior without depending on `carter_navigation` or any hidden sample graph. This keeps the navigation decision loop entirely inside your existing repo.

## Environment USD Candidates

These paths are checked in order when `world_usd:=auto`:

| Candidate | Why useful |
|---|---|
| `/Isaac/Environments/Hospital/hospital.usd` | Hospital/corridor environment without relying on Carter navigation launch files or Nav2. |
| `/Isaac/Samples/ROS2/Scenario/multiple_robot_carter_hospital_navigation.usd` | Hospital/corridor scenario asset; useful as a visual fallback, but this package still uses its own generated base and custom navigation. |
| `/Isaac/Environments/Simple_Warehouse/full_warehouse.usd` | Rich shelves and aisles for obstacle avoidance and pointcloud checks. |
| `/Isaac/Environments/Simple_Warehouse/warehouse.usd` | Lighter warehouse world. |
| `/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd` | Good RGB/depth visual variety. |
| `/Isaac/Environments/Simple_Room/simple_room.usd` | Minimal indoor sanity test. |
| `/Isaac/Samples/ROS2/Scenario/multiple_robot_carter_office_navigation.usd` | Office/corridor style navigation scene. |

Recommended world for this RViz/A* integration: `world_usd:=fallback`. The generated hospital-like world and `maps/isaac_hospital_map.pgm` are both produced from `scripts/hospital_layout.py`, so the static map lines up with the simulated walls and furniture.

Recommended external visual world: `/Isaac/Environments/Hospital/hospital.usd`. It gives corridors, room entrances, wall edges, and long indoor sightlines, but the packaged generated PGM is not an exact map for that external USD asset.

## Fallback World

By default, and also if no Isaac asset can be reached, `load_isaac_world.py` generates a local hospital-like world with:

- floor and outer walls
- hospital-room dividers
- a central corridor
- pinch points
- beds, cabinets, carts, and nurse-station obstacles
- varied obstacle placements for depth, scan, and pointcloud debugging

The fallback is meant for A* planning, RealSense obstacle avoidance, and goal-reaching tests with a matching static PGM map.

## Legal Online Sources

Use only official/public assets:

- NVIDIA Isaac Sim assets through the Isaac asset root/Nucleus browser.
- NVIDIA Isaac Sim official examples and documentation.
- OpenUSD sample assets from official OpenUSD repositories.
- Public GitHub repositories with explicit licenses.

Do not use random USD files without a license. If a manual download is needed, put downloaded USD assets under a local folder outside the repo or under `src/isaac_realsense_sim/worlds/manual_assets/` and launch with:

```bash
ros2 launch isaac_realsense_sim full_system.launch.py world_usd:=/absolute/path/to/world.usd
```
