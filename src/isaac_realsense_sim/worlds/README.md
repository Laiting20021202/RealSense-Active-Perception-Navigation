# Worlds

`load_isaac_world.py` first tries Isaac Sim asset paths from `config/isaac_sim_params.yaml`.
If no reachable Isaac asset is found, it builds a fallback indoor world at runtime with floor,
walls, corridors, turns, narrow passages, and box obstacles. No external USD download is required
for the fallback mode.
