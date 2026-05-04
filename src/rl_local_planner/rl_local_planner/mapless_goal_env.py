import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    class _Env:
        metadata = {}

        def reset(self, *, seed=None):
            del seed

    class _Gym:
        Env = _Env

    gym = _Gym()

    class _Box:
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype

        def sample(self):
            return np.zeros(self.shape, dtype=self.dtype)

    class spaces:
        Box = _Box


@dataclass
class MaplessGoalEnvConfig:
    sector_count: int = 20
    episode_length: int = 900
    unsafe_front_norm: float = 0.17
    success_distance_norm: float = 0.03


class MaplessGoalNavigationEnv(gym.Env):
    """Gymnasium interface for mapless RealSense goal navigation.

    Observation matches drl_mapless_goal_planner_node:
      scan sectors + [goal distance, goal angle, previous action, clearances,
      policy mode, stuck flag, progress].

    Action is [linear_norm, angular_norm].  A future ROS bridge can connect this
    class to Gazebo pause/unpause and /rl_cmd_vel.  The MVP dry-run path keeps
    training code importable without ROS services.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[MaplessGoalEnvConfig] = None, ros_bridge: Optional[Any] = None):
        super().__init__()
        self.config = config or MaplessGoalEnvConfig()
        self.ros_bridge = ros_bridge
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.config.sector_count + 10,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.step_count = 0
        self.last_observation = np.ones(self.observation_space.shape, dtype=np.float32)
        self.last_observation[self.config.sector_count :] = 0.0
        self.previous_goal_distance = 1.0
        self.metrics: Dict[str, float] = {
            "success_count": 0.0,
            "collision_risk_count": 0.0,
            "stuck_count": 0.0,
            "episode_reward": 0.0,
        }

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.step_count = 0
        self.previous_goal_distance = 1.0
        self.last_observation = np.ones(self.observation_space.shape, dtype=np.float32)
        self.last_observation[self.config.sector_count :] = 0.0
        self.last_observation[self.config.sector_count] = 1.0
        for key in self.metrics:
            self.metrics[key] = 0.0
        if self.ros_bridge is not None:
            self.ros_bridge.reset(seed=seed, options=options or {})
            self.last_observation = self.ros_bridge.get_observation()
        return self.last_observation.astype(np.float32), {}

    def step(self, action):
        self.step_count += 1
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        action = np.pad(action, (0, max(0, 2 - action.size)), constant_values=0.0)[:2]

        if self.ros_bridge is not None:
            self.ros_bridge.publish_action(action)
            observation = self.ros_bridge.get_observation()
            event_info = self.ros_bridge.get_event_info()
        else:
            observation = self.synthetic_observation(action)
            event_info = {}

        reward, reward_terms = self.compute_reward(observation, action, event_info)
        terminated = bool(reward_terms["success"] > 0.0 or event_info.get("collision", False))
        truncated = self.step_count >= self.config.episode_length
        self.last_observation = observation.astype(np.float32)
        self.metrics["episode_reward"] += float(reward)
        info = {"reward_terms": reward_terms, "metrics": dict(self.metrics)}
        return self.last_observation, float(reward), terminated, truncated, info

    def compute_reward(
        self, observation: np.ndarray, action: np.ndarray, event_info: Dict[str, Any]
    ) -> Tuple[float, Dict[str, float]]:
        n = self.config.sector_count
        sectors = observation[:n]
        tail = observation[n:]
        goal_distance = float(tail[0])
        stuck = float(tail[8]) if tail.size > 8 else 0.0
        progress = self.previous_goal_distance - goal_distance
        min_front = float(tail[4]) if tail.size > 4 else float(np.min(sectors))
        unsafe = max(0.0, self.config.unsafe_front_norm - min_front) / max(
            self.config.unsafe_front_norm, 1e-6
        )
        success = 1.0 if goal_distance < self.config.success_distance_norm else 0.0
        collision = 1.0 if event_info.get("collision", False) or min_front < 0.06 else 0.0
        reward_terms = {
            "progress": 4.0 * progress,
            "forward_motion": 0.05 * float(action[0]),
            "angular_penalty": -0.08 * abs(float(action[1])),
            "unsafe_depth_penalty": -0.8 * unsafe,
            "stuck_penalty": -2.0 * stuck,
            "collision_penalty": -5.0 * collision,
            "success_reward": 15.0 * success,
            "time_penalty": -0.02,
            "success": success,
        }
        self.previous_goal_distance = goal_distance
        self.metrics["success_count"] += success
        self.metrics["collision_risk_count"] += collision
        self.metrics["stuck_count"] += 1.0 if stuck > 0.5 else 0.0
        total = sum(value for key, value in reward_terms.items() if key != "success")
        return total, reward_terms

    def synthetic_observation(self, action: np.ndarray) -> np.ndarray:
        obs = np.array(self.last_observation, copy=True)
        n = self.config.sector_count
        obs[:n] = np.clip(obs[:n] - 0.001 * abs(action[1]), 0.05, 1.0)
        obs[n] = max(0.0, obs[n] - 0.002 * max(0.0, float(action[0])))
        obs[n + 2] = np.clip(action[0], -1.0, 1.0)
        obs[n + 3] = np.clip(action[1], -1.0, 1.0)
        obs[n + 4] = np.min(obs[:n])
        obs[n + 9] = max(-1.0, min(1.0, 0.01 * float(action[0])))
        return obs.astype(np.float32)

    def metrics_json(self) -> str:
        return json.dumps(self.metrics, indent=2, sort_keys=True)
