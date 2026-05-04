import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PolicyAction:
    linear_velocity: float
    angular_velocity: float
    scan_action: int
    confidence: float


class BasePolicy:
    def predict(self, observation: np.ndarray) -> PolicyAction:
        raise NotImplementedError


class HeuristicPolicy(BasePolicy):
    """MVP local policy. TODO: replace with SAC/TD3/PPO after data collection."""

    def __init__(
        self,
        sector_count: int,
        depth_min: float,
        depth_max: float,
        max_linear_velocity: float,
        max_angular_velocity: float,
        warning_distance: float,
        stop_distance: float,
        goal_stop_distance_norm: float,
        goal_angle_gain: float,
        obstacle_avoidance_gain: float,
    ) -> None:
        self.sector_count = sector_count
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.max_linear_velocity = max_linear_velocity
        self.max_angular_velocity = max_angular_velocity
        self.warning_distance = warning_distance
        self.stop_distance = stop_distance
        self.goal_stop_distance_norm = goal_stop_distance_norm
        self.goal_angle_gain = goal_angle_gain
        self.obstacle_avoidance_gain = obstacle_avoidance_gain

    def predict(self, observation: np.ndarray) -> PolicyAction:
        if observation.size < 3 * self.sector_count + 10:
            return PolicyAction(0.0, 0.0, 0, 0.0)

        mins_norm = observation[: self.sector_count]
        valid = observation[2 * self.sector_count : 3 * self.sector_count]
        tail = observation[3 * self.sector_count :]

        goal_distance_norm = float(tail[0])
        goal_angle = float(tail[1]) * math.pi
        is_scanning = tail[6] > 0.5
        stuck = tail[9] > 0.5

        if goal_distance_norm <= self.goal_stop_distance_norm:
            return PolicyAction(0.0, 0.0, 0, 0.9)

        depths = self.depth_min + np.clip(mins_norm, 0.0, 1.0) * (self.depth_max - self.depth_min)
        center_width = max(2, self.sector_count // 5)
        center_start = (self.sector_count - center_width) // 2
        center_end = center_start + center_width
        left = depths[: self.sector_count // 2]
        right = depths[self.sector_count // 2 :]
        front = depths[center_start:center_end]
        front_valid = valid[center_start:center_end]

        min_front = float(np.min(front)) if front.size else self.depth_max
        left_clearance = float(np.mean(left)) if left.size else self.depth_max
        right_clearance = float(np.mean(right)) if right.size else self.depth_max
        front_valid_ratio = float(np.mean(front_valid)) if front_valid.size else 1.0

        if stuck:
            return PolicyAction(0.0, 0.0, 3, 0.15)
        if is_scanning:
            return PolicyAction(0.0, 0.0, 0, 0.55)

        confidence = 0.8
        scan_action = 0
        if front_valid_ratio < 0.35:
            scan_action = 3
            confidence = 0.25

        angular = self.goal_angle_gain * goal_angle
        if min_front < self.warning_distance:
            turn_direction = 1.0 if left_clearance >= right_clearance else -1.0
            angular += turn_direction * self.obstacle_avoidance_gain * (
                1.0 - (min_front - self.stop_distance) / max(self.warning_distance - self.stop_distance, 1e-3)
            )
            confidence = min(confidence, 0.45)

        angular = float(np.clip(angular, -self.max_angular_velocity, self.max_angular_velocity))

        if min_front < self.stop_distance:
            linear = 0.0
            confidence = 0.2
            if scan_action == 0:
                scan_action = 3
        else:
            angle_scale = max(0.0, 1.0 - min(abs(goal_angle) / 1.2, 1.0))
            distance_scale = min(1.0, max(0.1, goal_distance_norm * 2.5))
            obstacle_scale = min(1.0, max(0.15, (min_front - self.stop_distance) / max(self.warning_distance, 1e-3)))
            linear = self.max_linear_velocity * angle_scale * distance_scale * obstacle_scale
            if abs(goal_angle) > 1.25:
                linear = min(linear, 0.05)

        return PolicyAction(float(linear), angular, scan_action, float(np.clip(confidence, 0.0, 1.0)))


class RLPolicy(BasePolicy):
    """Stable-Baselines3 policy adapter. TODO: add recurrent/history encoders if needed."""

    def __init__(
        self,
        model_path: str,
        algorithm: str,
        sector_count: int,
        max_linear_velocity: float,
        max_angular_velocity: float,
    ) -> None:
        self.model_path = model_path
        self.algorithm = algorithm.lower()
        self.sector_count = sector_count
        self.max_linear_velocity = max_linear_velocity
        self.max_angular_velocity = max_angular_velocity
        self.model: Optional[object] = None
        self.load_model()

    def load_model(self) -> None:
        if not self.model_path:
            raise ValueError("RLPolicy requires a model_path.")

        if self.algorithm == "ppo":
            from stable_baselines3 import PPO

            self.model = PPO.load(self.model_path)
        elif self.algorithm == "sac":
            from stable_baselines3 import SAC

            self.model = SAC.load(self.model_path)
        elif self.algorithm == "td3":
            from stable_baselines3 import TD3

            self.model = TD3.load(self.model_path)
        else:
            raise ValueError(f"Unsupported RL algorithm '{self.algorithm}'.")

    def predict(self, observation: np.ndarray) -> PolicyAction:
        if self.model is None:
            return PolicyAction(0.0, 0.0, 0, 0.0)

        action, _ = self.model.predict(observation.astype(np.float32), deterministic=True)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size < 2:
            return PolicyAction(0.0, 0.0, 0, 0.0)

        linear = float(np.clip(action[0], 0.0, 1.0) * self.max_linear_velocity)
        angular = float(np.clip(action[1], -1.0, 1.0) * self.max_angular_velocity)
        scan_action = int(round(float(action[2]))) if action.size > 2 else 0
        scan_action = int(np.clip(scan_action, 0, 3))
        return PolicyAction(linear, angular, scan_action, 0.75)
