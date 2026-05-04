import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rl_local_planner.realsense_exploration_env import EnvConfig, RealSenseExplorationEnv


def run_episode(env: RealSenseExplorationEnv, model=None) -> dict:
    obs, _ = env.reset()
    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False
    while not (terminated or truncated):
        if model is None:
            action = np.array([0.4, 0.0, 0.0], dtype=np.float32)
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
    metrics = dict(info.get("metrics", {}))
    metrics.update(
        {
            "episode_reward": total_reward,
            "episode_steps": steps,
            "exploration_coverage_ratio": float(np.mean(obs[72:108])) if obs.size >= 108 else 0.0,
            "time_to_reach_subgoal": steps,
            "final_explored_area": float(np.sum(obs[72:108])) if obs.size >= 108 else 0.0,
            "average_path_efficiency": 0.0,
            "revisited_area_ratio": 0.0,
            "active_perception_usage_frequency": metrics.get("active_perception_count", 0.0) / max(1, steps),
            "successful_frontier_completion_ratio": metrics.get("successful_frontiers", 0.0),
        }
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a RealSense exploration policy.")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--algorithm", choices=["ppo", "sac", "td3"], default="ppo")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--output-dir", default="runs/realsense_exploration_eval")
    args = parser.parse_args()

    model = None
    if args.model_path:
        if args.algorithm == "ppo":
            from stable_baselines3 import PPO

            model = PPO.load(args.model_path)
        elif args.algorithm == "sac":
            from stable_baselines3 import SAC

            model = SAC.load(args.model_path)
        else:
            from stable_baselines3 import TD3

            model = TD3.load(args.model_path)

    env = RealSenseExplorationEnv(EnvConfig())
    rows = [run_episode(env, model=model) for _ in range(args.episodes)]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "evaluation_metrics.json"
    csv_path = output_dir / "evaluation_metrics.csv"

    json_path.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
