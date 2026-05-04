import argparse
from pathlib import Path

from rl_local_planner.mapless_goal_env import MaplessGoalEnvConfig, MaplessGoalNavigationEnv
from rl_local_planner.realsense_exploration_env import EnvConfig, RealSenseExplorationEnv


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a RealSense exploration RL policy.")
    parser.add_argument("--env", choices=["exploration", "mapless_goal"], default="mapless_goal")
    parser.add_argument("--algorithm", choices=["ppo", "sac", "td3"], default="ppo")
    parser.add_argument("--timesteps", type=int, default=10000)
    parser.add_argument("--output-dir", default="runs/realsense_exploration")
    parser.add_argument("--dry-run", action="store_true", help="Run env steps without stable-baselines3.")
    args = parser.parse_args()

    if args.env == "mapless_goal":
        env = MaplessGoalNavigationEnv(MaplessGoalEnvConfig())
    else:
        env = RealSenseExplorationEnv(EnvConfig())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        obs, _ = env.reset()
        for _ in range(20):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
        print("Dry-run completed. Latest metrics:")
        print(env.metrics_json())
        return

    try:
        if args.algorithm == "ppo":
            from stable_baselines3 import PPO

            model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=str(output_dir / "tb"))
        elif args.algorithm == "sac":
            from stable_baselines3 import SAC

            model = SAC("MlpPolicy", env, verbose=1, tensorboard_log=str(output_dir / "tb"))
        else:
            from stable_baselines3 import TD3

            model = TD3("MlpPolicy", env, verbose=1, tensorboard_log=str(output_dir / "tb"))
    except ImportError as exc:
        raise SystemExit(
            "stable-baselines3 is not installed. Install it or run with --dry-run first."
        ) from exc

    model.learn(total_timesteps=args.timesteps)
    model_path = output_dir / f"{args.algorithm}_{args.env}"
    model.save(str(model_path))
    print(f"Saved model to {model_path}.zip")


if __name__ == "__main__":
    main()
