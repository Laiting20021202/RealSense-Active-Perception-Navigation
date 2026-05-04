import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover - allows ROS-only build without gymnasium.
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
class RewardWeights:
    progress_to_subgoal: float = 2.0
    newly_observed_area: float = 1.0
    frontier_information_gain: float = 1.0
    successful_subgoal: float = 8.0
    collision_penalty: float = 10.0
    stuck_penalty: float = 3.0
    revisiting_penalty: float = 0.8
    excessive_rotation_penalty: float = 0.15
    unsafe_depth_penalty: float = 2.0
    time_penalty: float = 0.02
    scan_information_gain: float = 1.0
    unnecessary_scanning_penalty: float = 0.15


@dataclass
class EnvConfig:
    sector_count: int = 36
    depth_min: float = 0.2
    depth_max: float = 5.0
    max_linear_velocity: float = 0.4
    max_angular_velocity: float = 1.0
    episode_length: int = 1200
    goal_success_distance_norm: float = 0.06
    unsafe_depth_norm: float = 0.12
    reward_weights: RewardWeights = field(default_factory=RewardWeights)


class RealSenseExplorationEnv(gym.Env):
    """Gymnasium-style interface for RealSense-only exploration training.

    This class is intentionally decoupled from Gazebo reset services in the MVP.
    TODO: connect reset randomization, Gazebo pause/unpause, model teleport, and
    world selection for large-scale training.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[EnvConfig] = None, ros_bridge: Optional[Any] = None):
        super().__init__()
        self.config = config or EnvConfig()
        self.ros_bridge = ros_bridge
        obs_dim = 3 * self.config.sector_count + 10
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 3.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.step_count = 0
        self.previous_goal_distance = 1.0
        self.previous_observed_score = 0.0
        self.last_observation = np.zeros(obs_dim, dtype=np.float32)
        self.metrics: Dict[str, float] = {
            "collision_count": 0.0,
            "stuck_count": 0.0,
            "recovery_count": 0.0,
            "active_perception_count": 0.0,
            "successful_frontiers": 0.0,
        }

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.step_count = 0
        self.previous_goal_distance = 1.0
        self.previous_observed_score = 0.0
        self.last_observation = np.zeros(self.observation_space.shape, dtype=np.float32)
        self.last_observation[3 * self.config.sector_count] = 1.0
        for key in self.metrics:
            self.metrics[key] = 0.0
        if self.ros_bridge is not None:
            self.ros_bridge.reset(seed=seed, options=options or {})
            self.last_observation = self.ros_bridge.get_observation()
        return self.last_observation.astype(np.float32), {}

    def step(self, action):
        self.step_count += 1
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        action = np.pad(action, (0, max(0, 3 - action.size)), constant_values=0.0)[:3]

        if self.ros_bridge is not None:
            self.ros_bridge.publish_action(action)
            observation = self.ros_bridge.get_observation()
            event_info = self.ros_bridge.get_event_info()
        else:
            observation = self.synthetic_observation(action)
            event_info = {}

        reward, reward_terms = self.compute_reward(observation, action, event_info)
        terminated = bool(reward_terms.get("success", 0.0) > 0.0 or event_info.get("collision", False))
        truncated = self.step_count >= self.config.episode_length
        self.last_observation = observation.astype(np.float32)
        info = {"reward_terms": reward_terms, "metrics": dict(self.metrics)}
        return self.last_observation, float(reward), terminated, truncated, info

    def compute_reward(
        self, observation: np.ndarray, action: np.ndarray, event_info: Dict[str, Any]
    ) -> Tuple[float, Dict[str, float]]:
        weights = self.config.reward_weights
        n = self.config.sector_count
        tail = observation[3 * n :]
        goal_distance = float(tail[0]) if tail.size else 1.0
        goal_angle = float(tail[1]) if tail.size > 1 else 0.0
        stuck_flag = float(tail[9]) if tail.size > 9 else 0.0
        scan_state = float(tail[6]) if tail.size > 6 else 0.0
        scan_gain = float(tail[8]) if tail.size > 8 else 0.0
        min_depth_norm = float(np.min(observation[:n])) if observation.size >= n else 1.0
        valid_ratio = float(np.mean(observation[2 * n : 3 * n])) if observation.size >= 3 * n else 0.0

        progress = self.previous_goal_distance - goal_distance
        observed_delta = max(0.0, valid_ratio - self.previous_observed_score)
        success = 1.0 if goal_distance < self.config.goal_success_distance_norm else 0.0
        collision = 1.0 if event_info.get("collision", False) else 0.0
        revisiting = float(event_info.get("revisiting_ratio", 0.0))
        frontier_gain = float(event_info.get("frontier_information_gain", observed_delta))
        recovery = 1.0 if event_info.get("recovery", False) else 0.0

        unsafe = max(0.0, self.config.unsafe_depth_norm - min_depth_norm) / max(
            self.config.unsafe_depth_norm, 1e-6
        )
        excessive_rotation = abs(float(action[1]))
        scan_action = int(round(float(action[2])))
        unnecessary_scan = 1.0 if scan_action != 0 and scan_gain < 0.05 else 0.0

        reward_terms = {
            "progress_to_subgoal": weights.progress_to_subgoal * progress,
            "newly_observed_area_reward": weights.newly_observed_area * observed_delta,
            "frontier_information_gain_reward": weights.frontier_information_gain * frontier_gain,
            "successful_subgoal_reward": weights.successful_subgoal * success,
            "collision_penalty": -weights.collision_penalty * collision,
            "stuck_penalty": -weights.stuck_penalty * stuck_flag,
            "revisiting_penalty": -weights.revisiting_penalty * revisiting,
            "excessive_rotation_penalty": -weights.excessive_rotation_penalty * excessive_rotation,
            "unsafe_depth_penalty": -weights.unsafe_depth_penalty * unsafe,
            "time_penalty": -weights.time_penalty,
            "scan_information_gain_reward": weights.scan_information_gain * scan_gain * scan_state,
            "unnecessary_scanning_penalty": -weights.unnecessary_scanning_penalty * unnecessary_scan,
            "success": success,
            "recovery": recovery,
        }

        self.previous_goal_distance = goal_distance
        self.previous_observed_score = valid_ratio
        self.metrics["collision_count"] += collision
        self.metrics["stuck_count"] += 1.0 if stuck_flag > 0.5 else 0.0
        self.metrics["recovery_count"] += recovery
        self.metrics["active_perception_count"] += 1.0 if scan_action != 0 else 0.0
        self.metrics["successful_frontiers"] += success
        total = sum(value for key, value in reward_terms.items() if key not in ("success", "recovery"))
        return total, reward_terms

    def synthetic_observation(self, action: np.ndarray) -> np.ndarray:
        del action
        obs = np.array(self.last_observation, copy=True)
        n = self.config.sector_count
        obs[:n] = np.clip(obs[:n] + 0.002, 0.0, 1.0)
        obs[2 * n : 3 * n] = np.clip(obs[2 * n : 3 * n] + 0.001, 0.0, 1.0)
        obs[3 * n] = max(0.0, obs[3 * n] - 0.001)
        return obs.astype(np.float32)

    def metrics_json(self) -> str:
        return json.dumps(self.metrics, indent=2, sort_keys=True)
