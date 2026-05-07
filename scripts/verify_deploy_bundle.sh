#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

echo "[check] workspace: ${ROOT_DIR}"

required_files=(
  "src/rl_local_planner/models/td3_velodyne_actor.pth"
  "src/rl_local_planner/models/rtd3_velodyne_candidate_20260506_201446_t332765_sr0.80.tar.gz"
  "src/hybrid_rl_exploration_bringup/launch/bringup_stretch3_goal_navigation.launch.py"
  "src/hybrid_rl_exploration_bringup/launch/bringup_stretch3_mapless_navigation.launch.py"
  "src/hybrid_rl_exploration_bringup/config/amcl_realsense.yaml"
  "src/hybrid_rl_exploration_bringup/config/drl_goal_planner_stretch3.yaml"
  "src/hybrid_rl_exploration_bringup/maps/demo_empty.yaml"
  "src/hybrid_rl_exploration_bringup/maps/demo_empty.pgm"
)

missing=0
for f in "${required_files[@]}"; do
  if [[ ! -f "${f}" ]]; then
    echo "[missing] ${f}"
    missing=1
  else
    echo "[ok] ${f}"
  fi
done

if [[ ${missing} -ne 0 ]]; then
  echo "[result] FAILED: bundle is incomplete."
  exit 1
fi

echo "[size] TD3 model:"
ls -lh "src/rl_local_planner/models/td3_velodyne_actor.pth"

echo "[result] PASS: deploy bundle looks complete."
