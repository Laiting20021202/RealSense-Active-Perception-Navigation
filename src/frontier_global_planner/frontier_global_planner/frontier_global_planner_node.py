import math
import heapq
from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import ColorRGBA
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

try:
    import tf2_ros
except ImportError:  # pragma: no cover - ROS install should provide tf2_ros.
    tf2_ros = None


Cell = Tuple[int, int]


@dataclass
class FrontierCandidate:
    cells: List[Cell]
    centroid: Cell
    world_x: float
    world_y: float
    information_gain: float
    distance: float
    revisit_penalty: float
    failed_penalty: float
    goal_bonus: float
    score: float


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class FrontierGlobalPlannerNode(Node):
    """Frontier detector and global subgoal selector for unknown-map exploration."""

    def __init__(self) -> None:
        super().__init__("frontier_global_planner_node")

        self.declare_parameter("map_topic", "/map")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("frontier_goal_topic", "/frontier_goal")
        self.declare_parameter("frontier_markers_topic", "/frontier_markers")
        self.declare_parameter("global_plan_topic", "/global_plan")
        self.declare_parameter("blacklist_frontier_topic", "/blacklist_frontier")
        self.declare_parameter("final_goal_topic", "/exploration_final_goal")
        self.declare_parameter("request_new_frontier_service", "/request_new_frontier")
        self.declare_parameter("autostart_exploration", True)
        self.declare_parameter("prefer_user_goal_path", False)
        self.declare_parameter("allow_unknown_path", False)
        self.declare_parameter("intermediate_goal_distance", 1.2)
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("planner_period", 2.0)
        self.declare_parameter("replan_interval", 12.0)
        self.declare_parameter("goal_reached_radius", 0.55)
        self.declare_parameter("frontier_min_size", 5)
        self.declare_parameter("frontier_top_k", 40)
        self.declare_parameter("frontier_min_distance", 0.5)
        self.declare_parameter("information_radius", 1.0)
        self.declare_parameter("reachable_unknown_as_blocked", True)
        self.declare_parameter("free_threshold", 25)
        self.declare_parameter("occupied_threshold", 65)
        self.declare_parameter("information_gain_weight", 2.0)
        self.declare_parameter("distance_cost_weight", 0.7)
        self.declare_parameter("revisit_penalty_weight", 0.8)
        self.declare_parameter("failed_goal_penalty_weight", 1.5)
        self.declare_parameter("goal_direction_bonus_weight", 0.6)
        self.declare_parameter("visited_decay_rate", 0.995)
        self.declare_parameter("blacklist_timeout", 90.0)
        self.declare_parameter("blacklist_radius", 1.0)
        self.declare_parameter("publish_empty_markers", True)

        self.map_frame = str(self.get_parameter("map_frame").value)
        self.base_frame = str(self.get_parameter("base_frame").value)
        self.frontier_min_size = int(self.get_parameter("frontier_min_size").value)
        self.frontier_top_k = int(self.get_parameter("frontier_top_k").value)
        self.frontier_min_distance = float(self.get_parameter("frontier_min_distance").value)
        self.information_radius = float(self.get_parameter("information_radius").value)
        self.free_threshold = int(self.get_parameter("free_threshold").value)
        self.occupied_threshold = int(self.get_parameter("occupied_threshold").value)
        self.weights = {
            "information": float(self.get_parameter("information_gain_weight").value),
            "distance": float(self.get_parameter("distance_cost_weight").value),
            "revisit": float(self.get_parameter("revisit_penalty_weight").value),
            "failed": float(self.get_parameter("failed_goal_penalty_weight").value),
            "goal": float(self.get_parameter("goal_direction_bonus_weight").value),
        }
        self.visited_decay_rate = float(self.get_parameter("visited_decay_rate").value)
        self.blacklist_timeout = float(self.get_parameter("blacklist_timeout").value)
        self.blacklist_radius = float(self.get_parameter("blacklist_radius").value)
        self.goal_reached_radius = float(self.get_parameter("goal_reached_radius").value)
        self.replan_interval = float(self.get_parameter("replan_interval").value)
        self.autostart_exploration = bool(self.get_parameter("autostart_exploration").value)
        self.prefer_user_goal_path = bool(self.get_parameter("prefer_user_goal_path").value)
        self.allow_unknown_path = bool(self.get_parameter("allow_unknown_path").value)
        self.intermediate_goal_distance = float(self.get_parameter("intermediate_goal_distance").value)

        self.map_msg: Optional[OccupancyGrid] = None
        self.map_data: Optional[np.ndarray] = None
        self.visited: Optional[np.ndarray] = None
        self.odom_pose: Optional[Tuple[float, float, float]] = None
        self.final_goal: Optional[PoseStamped] = None
        self.active_goal: Optional[PoseStamped] = None
        self.active_goal_cell: Optional[Cell] = None
        self.active_path: List[PoseStamped] = []
        self.force_replan = True
        self.last_plan_sec = -1e9
        self.failed_frontiers: Dict[Cell, Tuple[int, float]] = {}

        self.goal_pub = self.create_publisher(
            PoseStamped, str(self.get_parameter("frontier_goal_topic").value), 10
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter("frontier_markers_topic").value), 10
        )
        self.path_pub = self.create_publisher(
            Path, str(self.get_parameter("global_plan_topic").value), 10
        )

        self.create_subscription(
            OccupancyGrid, str(self.get_parameter("map_topic").value), self.map_callback, 10
        )
        self.create_subscription(
            Odometry, str(self.get_parameter("odom_topic").value), self.odom_callback, 20
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("blacklist_frontier_topic").value),
            self.blacklist_callback,
            10,
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("final_goal_topic").value),
            self.final_goal_callback,
            10,
        )
        self.create_service(
            Trigger,
            str(self.get_parameter("request_new_frontier_service").value),
            self.request_new_frontier_callback,
        )

        if tf2_ros is not None:
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        else:
            self.tf_buffer = None

        period = float(self.get_parameter("planner_period").value)
        self.timer = self.create_timer(period, self.timer_callback)
        self.get_logger().info("Frontier global planner ready.")

    def map_callback(self, msg: OccupancyGrid) -> None:
        self.map_msg = msg
        grid = np.array(msg.data, dtype=np.int16).reshape((msg.info.height, msg.info.width))
        self.map_data = grid
        if self.visited is None or self.visited.shape != grid.shape:
            self.visited = np.zeros(grid.shape, dtype=np.float32)
            self.force_replan = True

    def odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        self.odom_pose = (p.x, p.y, yaw)

    def blacklist_callback(self, msg: PoseStamped) -> None:
        cell = self.world_to_map(msg.pose.position.x, msg.pose.position.y)
        if cell is None:
            return
        count, _ = self.failed_frontiers.get(cell, (0, 0.0))
        self.failed_frontiers[cell] = (count + 1, self.now_sec())
        self.force_replan = True
        self.get_logger().warn(f"Blacklisted frontier near cell={cell}, failures={count + 1}")

    def final_goal_callback(self, msg: PoseStamped) -> None:
        self.final_goal = msg
        self.force_replan = True
        robot_pose = self.robot_pose()
        if robot_pose is not None:
            self.publish_goal_path(robot_pose, msg.pose.position.x, msg.pose.position.y)
        else:
            self.get_logger().warn("Received /goal_pose but robot pose is not ready yet.")

    def request_new_frontier_callback(self, request, response):
        del request
        if self.active_goal_cell is not None:
            count, _ = self.failed_frontiers.get(self.active_goal_cell, (0, 0.0))
            self.failed_frontiers[self.active_goal_cell] = (count + 1, self.now_sec())
        self.active_goal = None
        self.active_goal_cell = None
        self.active_path = []
        self.force_replan = True
        response.success = True
        response.message = "Frontier replanning requested."
        return response

    def timer_callback(self) -> None:
        if self.map_msg is None or self.map_data is None:
            return

        robot_pose = self.robot_pose()
        if robot_pose is None:
            self.get_logger().warn("No robot pose yet; waiting for odom/tf.", throttle_duration_sec=5.0)
            return

        if not self.autostart_exploration and self.final_goal is None:
            self.active_goal = None
            self.active_goal_cell = None
            self.publish_markers([])
            self.get_logger().info(
                "Waiting for /goal_pose before selecting frontiers. "
                "Set autostart_exploration:=true for fully autonomous start.",
                throttle_duration_sec=5.0,
            )
            return

        robot_cell = self.world_to_map(robot_pose[0], robot_pose[1])
        if robot_cell is None:
            return
        self.record_visit(robot_cell)
        self.cleanup_failed_frontiers()

        now = self.now_sec()
        if self.active_goal is not None and self.distance_to_active_goal(robot_pose) < self.goal_reached_radius:
            self.force_replan = True
            self.active_goal = None
            self.active_goal_cell = None
            self.active_path = []

        if (
            self.active_goal is not None
            and not self.force_replan
            and (now - self.last_plan_sec) < self.replan_interval
        ):
            self.goal_pub.publish(self.active_goal)
            if self.active_path:
                self.publish_path(self.active_path)
            return

        if self.final_goal is not None and self.prefer_user_goal_path:
            if self.publish_goal_path(robot_pose, self.final_goal.pose.position.x, self.final_goal.pose.position.y):
                self.force_replan = False
                self.last_plan_sec = now
                candidates = self.compute_frontiers(robot_pose, robot_cell)
                self.publish_markers(candidates[: self.frontier_top_k])
                return

        candidates = self.compute_frontiers(robot_pose, robot_cell)
        if not candidates:
            self.publish_markers([])
            if self.final_goal is not None:
                if self.publish_goal_path(
                    robot_pose, self.final_goal.pose.position.x, self.final_goal.pose.position.y
                ):
                    self.force_replan = False
                    self.last_plan_sec = now
                    return
            self.get_logger().warn("No frontier candidates found.", throttle_duration_sec=5.0)
            return

        candidates.sort(key=lambda c: c.score, reverse=True)
        best = None
        path: List[PoseStamped] = []
        for candidate in candidates:
            candidate_path = self.plan_path_to_world(robot_pose, candidate.world_x, candidate.world_y)
            if candidate_path:
                best = candidate
                path = candidate_path
                break
            self.failed_frontiers[candidate.centroid] = (1, self.now_sec())

        if best is None:
            self.publish_markers(candidates[: self.frontier_top_k])
            self.get_logger().warn(
                "Frontiers found, but none has a valid A* path from the current map.",
                throttle_duration_sec=3.0,
            )
            return

        self.active_path = path
        self.publish_path(path)
        subgoal = self.lookahead_pose(path, robot_pose)
        self.active_goal = subgoal if subgoal is not None else self.make_goal(best.world_x, best.world_y)
        self.active_goal_cell = best.centroid
        self.force_replan = False
        self.last_plan_sec = now
        self.goal_pub.publish(self.active_goal)
        self.publish_markers(candidates[: self.frontier_top_k])
        self.get_logger().info(
            "Selected frontier: "
            f"cell={best.centroid} score={best.score:.3f} "
            f"gain={best.information_gain:.1f} dist={best.distance:.2f}"
        )

    def publish_goal_path(self, robot_pose: Tuple[float, float, float], goal_x: float, goal_y: float) -> bool:
        path = self.plan_path_to_world(robot_pose, goal_x, goal_y)
        if not path:
            return False
        self.active_path = path
        self.publish_path(path)
        subgoal = self.lookahead_pose(path, robot_pose)
        self.active_goal = subgoal if subgoal is not None else self.make_goal(goal_x, goal_y)
        self.active_goal_cell = self.world_to_map(self.active_goal.pose.position.x, self.active_goal.pose.position.y)
        self.goal_pub.publish(self.active_goal)
        self.force_replan = False
        self.last_plan_sec = self.now_sec()
        self.get_logger().info(
            "Published user-goal global plan: "
            f"poses={len(path)} subgoal=({self.active_goal.pose.position.x:.2f}, "
            f"{self.active_goal.pose.position.y:.2f})",
            throttle_duration_sec=1.0,
        )
        return True

    def robot_pose(self) -> Optional[Tuple[float, float, float]]:
        if self.tf_buffer is not None:
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.map_frame, self.base_frame, Time()
                )
                t = tf.transform.translation
                yaw = yaw_from_quaternion(tf.transform.rotation)
                return (t.x, t.y, yaw)
            except Exception:
                pass
        return self.odom_pose

    def compute_frontiers(
        self, robot_pose: Tuple[float, float, float], robot_cell: Cell
    ) -> List[FrontierCandidate]:
        assert self.map_data is not None
        grid = self.map_data
        free = (grid >= 0) & (grid <= self.free_threshold)
        unknown = grid == -1

        start = self.nearest_free_cell(robot_cell, free)
        if start is None:
            return []
        reachable = self.reachable_mask(start, free)
        unknown_neighbor = self.neighbor_mask(unknown)
        frontier_mask = reachable & free & unknown_neighbor

        clusters = self.cluster_frontiers(frontier_mask)
        candidates = []
        for cells in clusters:
            if len(cells) < self.frontier_min_size:
                continue
            candidate = self.score_cluster(cells, robot_pose, unknown)
            if candidate is not None:
                candidates.append(candidate)
        return candidates

    def score_cluster(
        self, cells: List[Cell], robot_pose: Tuple[float, float, float], unknown: np.ndarray
    ) -> Optional[FrontierCandidate]:
        mean_x = float(np.mean([c[0] for c in cells]))
        mean_y = float(np.mean([c[1] for c in cells]))
        mx, my = min(cells, key=lambda cell: (cell[0] - mean_x) ** 2 + (cell[1] - mean_y) ** 2)
        wx, wy = self.map_to_world(mx, my)
        distance = math.hypot(wx - robot_pose[0], wy - robot_pose[1])
        if distance < self.frontier_min_distance:
            return None

        information_gain = self.information_gain((mx, my), unknown)
        revisit_penalty = self.revisit_penalty((mx, my))
        failed_penalty = self.failed_penalty((mx, my))
        goal_bonus = self.goal_direction_bonus(robot_pose, wx, wy)

        resolution = self.map_msg.info.resolution if self.map_msg else 0.05
        diag = resolution * math.hypot(unknown.shape[0], unknown.shape[1])
        info_norm = np.clip(information_gain / 100.0, 0.0, 1.0)
        distance_norm = np.clip(distance / max(diag, 1e-3), 0.0, 1.0)
        score = (
            self.weights["information"] * info_norm
            - self.weights["distance"] * distance_norm
            - self.weights["revisit"] * revisit_penalty
            - self.weights["failed"] * failed_penalty
            + self.weights["goal"] * goal_bonus
        )
        return FrontierCandidate(
            cells=cells,
            centroid=(mx, my),
            world_x=wx,
            world_y=wy,
            information_gain=float(information_gain),
            distance=float(distance),
            revisit_penalty=float(revisit_penalty),
            failed_penalty=float(failed_penalty),
            goal_bonus=float(goal_bonus),
            score=float(score),
        )

    def reachable_mask(self, start: Cell, free: np.ndarray) -> np.ndarray:
        h, w = free.shape
        visited = np.zeros_like(free, dtype=bool)
        queue = deque([start])
        visited[start[1], start[0]] = True
        while queue:
            mx, my = queue.popleft()
            for nx, ny in self.neighbors4(mx, my):
                if 0 <= nx < w and 0 <= ny < h and free[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((nx, ny))
        return visited

    def cluster_frontiers(self, frontier_mask: np.ndarray) -> List[List[Cell]]:
        h, w = frontier_mask.shape
        visited = np.zeros_like(frontier_mask, dtype=bool)
        clusters: List[List[Cell]] = []
        ys, xs = np.nonzero(frontier_mask)
        for mx, my in zip(xs.tolist(), ys.tolist()):
            if visited[my, mx]:
                continue
            queue = deque([(mx, my)])
            visited[my, mx] = True
            cluster = []
            while queue:
                cx, cy = queue.popleft()
                cluster.append((cx, cy))
                for nx, ny in self.neighbors8(cx, cy):
                    if (
                        0 <= nx < w
                        and 0 <= ny < h
                        and frontier_mask[ny, nx]
                        and not visited[ny, nx]
                    ):
                        visited[ny, nx] = True
                        queue.append((nx, ny))
            clusters.append(cluster)
        return clusters

    def information_gain(self, cell: Cell, unknown: np.ndarray) -> float:
        radius = self.meter_to_cells(self.information_radius)
        mx, my = cell
        y0 = max(0, my - radius)
        y1 = min(unknown.shape[0], my + radius + 1)
        x0 = max(0, mx - radius)
        x1 = min(unknown.shape[1], mx + radius + 1)
        return float(np.count_nonzero(unknown[y0:y1, x0:x1]))

    def revisit_penalty(self, cell: Cell) -> float:
        if self.visited is None:
            return 0.0
        radius = max(1, self.meter_to_cells(0.75))
        mx, my = cell
        y0 = max(0, my - radius)
        y1 = min(self.visited.shape[0], my + radius + 1)
        x0 = max(0, mx - radius)
        x1 = min(self.visited.shape[1], mx + radius + 1)
        value = float(np.mean(self.visited[y0:y1, x0:x1]))
        return float(np.clip(value / 10.0, 0.0, 1.0))

    def failed_penalty(self, cell: Cell) -> float:
        now = self.now_sec()
        radius = max(1, self.meter_to_cells(self.blacklist_radius))
        penalty = 0.0
        for failed_cell, (count, timestamp) in self.failed_frontiers.items():
            if self.cell_distance(cell, failed_cell) <= radius:
                freshness = max(0.0, 1.0 - (now - timestamp) / max(self.blacklist_timeout, 1e-3))
                penalty = max(penalty, min(1.0, 0.35 * count) * freshness)
        return float(np.clip(penalty, 0.0, 1.0))

    def goal_direction_bonus(self, robot_pose: Tuple[float, float, float], wx: float, wy: float) -> float:
        if self.final_goal is None:
            return 0.0
        gx = self.final_goal.pose.position.x
        gy = self.final_goal.pose.position.y
        rgx = gx - robot_pose[0]
        rgy = gy - robot_pose[1]
        rfx = wx - robot_pose[0]
        rfy = wy - robot_pose[1]
        norm_goal = math.hypot(rgx, rgy)
        norm_frontier = math.hypot(rfx, rfy)
        if norm_goal < 1e-3 or norm_frontier < 1e-3:
            return 0.0
        alignment = (rgx * rfx + rgy * rfy) / (norm_goal * norm_frontier)
        distance_improvement = (norm_goal - math.hypot(gx - wx, gy - wy)) / max(norm_goal, 1e-3)
        return float(np.clip(0.5 * alignment + 0.5 * distance_improvement, -1.0, 1.0))

    def record_visit(self, robot_cell: Cell) -> None:
        if self.visited is None:
            return
        self.visited *= self.visited_decay_rate
        mx, my = robot_cell
        if 0 <= my < self.visited.shape[0] and 0 <= mx < self.visited.shape[1]:
            self.visited[my, mx] += 1.0

    def cleanup_failed_frontiers(self) -> None:
        now = self.now_sec()
        stale = [
            cell
            for cell, (_, timestamp) in self.failed_frontiers.items()
            if now - timestamp > self.blacklist_timeout
        ]
        for cell in stale:
            self.failed_frontiers.pop(cell, None)

    def nearest_free_cell(self, cell: Cell, free: np.ndarray, max_radius: int = 12) -> Optional[Cell]:
        mx, my = cell
        h, w = free.shape
        if 0 <= mx < w and 0 <= my < h and free[my, mx]:
            return cell
        for radius in range(1, max_radius + 1):
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    nx, ny = mx + dx, my + dy
                    if 0 <= nx < w and 0 <= ny < h and free[ny, nx]:
                        return (nx, ny)
        return None

    def neighbor_mask(self, mask: np.ndarray) -> np.ndarray:
        result = np.zeros_like(mask, dtype=bool)
        h, w = mask.shape
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                src_y0 = max(0, -dy)
                src_y1 = min(h, h - dy)
                src_x0 = max(0, -dx)
                src_x1 = min(w, w - dx)
                dst_y0 = max(0, dy)
                dst_y1 = min(h, h + dy)
                dst_x0 = max(0, dx)
                dst_x1 = min(w, w + dx)
                result[dst_y0:dst_y1, dst_x0:dst_x1] |= mask[src_y0:src_y1, src_x0:src_x1]
        return result

    def make_goal(self, x: float, y: float) -> PoseStamped:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.orientation.w = 1.0
        return msg

    def plan_path_to_world(
        self, robot_pose: Tuple[float, float, float], goal_x: float, goal_y: float
    ) -> List[PoseStamped]:
        start = self.world_to_map(robot_pose[0], robot_pose[1])
        goal = self.world_to_map(goal_x, goal_y)
        if self.map_data is None:
            return self.straight_line_path(robot_pose[0], robot_pose[1], goal_x, goal_y)
        if start is None or goal is None:
            return []
        free = (self.map_data >= 0) & (self.map_data <= self.free_threshold)
        start = self.nearest_free_cell(start, free, max_radius=20)
        goal = self.nearest_free_cell(goal, free, max_radius=8)
        if start is None or goal is None:
            return []

        cells = self.astar_cells(start, goal, allow_unknown=self.allow_unknown_path)
        if not cells:
            return []

        path = []
        for mx, my in cells:
            wx, wy = self.map_to_world(mx, my)
            path.append(self.make_goal(wx, wy))
        path[-1] = self.make_goal(goal_x, goal_y)
        return path

    def straight_line_path(self, start_x: float, start_y: float, goal_x: float, goal_y: float) -> List[PoseStamped]:
        distance = math.hypot(goal_x - start_x, goal_y - start_y)
        steps = max(2, int(math.ceil(distance / 0.25)))
        path = []
        for index in range(steps + 1):
            t = index / float(steps)
            path.append(
                self.make_goal(
                    start_x + t * (goal_x - start_x),
                    start_y + t * (goal_y - start_y),
                )
            )
        return path

    def astar_cells(self, start: Cell, goal: Cell, allow_unknown: bool) -> List[Cell]:
        assert self.map_data is not None
        h, w = self.map_data.shape
        if not self.in_bounds(start[0], start[1]) or not self.in_bounds(goal[0], goal[1]):
            return []

        open_heap = [(self.cell_distance(start, goal), 0.0, start)]
        came_from: Dict[Cell, Cell] = {}
        cost_so_far: Dict[Cell, float] = {start: 0.0}
        visited = set()

        while open_heap:
            _, current_cost, current = heapq.heappop(open_heap)
            if current in visited:
                continue
            visited.add(current)
            if current == goal:
                return self.reconstruct_path(came_from, current)

            for nx, ny in self.neighbors8(current[0], current[1]):
                if not self.in_bounds(nx, ny) or self.is_blocked(nx, ny, allow_unknown):
                    continue
                step = math.sqrt(2.0) if nx != current[0] and ny != current[1] else 1.0
                new_cost = current_cost + step * self.cell_traversal_cost(nx, ny, allow_unknown)
                neighbor = (nx, ny)
                if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                    cost_so_far[neighbor] = new_cost
                    priority = new_cost + self.cell_distance(neighbor, goal)
                    heapq.heappush(open_heap, (priority, new_cost, neighbor))
                    came_from[neighbor] = current
        return []

    def publish_path(self, poses: List[PoseStamped]) -> None:
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        for pose in poses:
            pose.header = msg.header
            msg.poses.append(pose)
        self.path_pub.publish(msg)

    def lookahead_pose(
        self, path: List[PoseStamped], robot_pose: Tuple[float, float, float]
    ) -> Optional[PoseStamped]:
        if not path:
            return None
        previous_x = robot_pose[0]
        previous_y = robot_pose[1]
        accumulated = 0.0
        for pose in path:
            x = pose.pose.position.x
            y = pose.pose.position.y
            accumulated += math.hypot(x - previous_x, y - previous_y)
            if accumulated >= self.intermediate_goal_distance:
                return pose
            previous_x = x
            previous_y = y
        return path[-1]

    def publish_markers(self, candidates: List[FrontierCandidate]) -> None:
        markers = []
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.append(clear)

        sphere = Marker()
        sphere.header.stamp = self.get_clock().now().to_msg()
        sphere.header.frame_id = self.map_frame
        sphere.ns = "frontier_candidates"
        sphere.id = 1
        sphere.type = Marker.SPHERE_LIST
        sphere.action = Marker.ADD
        sphere.scale.x = 0.18
        sphere.scale.y = 0.18
        sphere.scale.z = 0.18
        sphere.pose.orientation.w = 1.0

        if candidates:
            max_score = max(c.score for c in candidates)
            min_score = min(c.score for c in candidates)
            span = max(1e-6, max_score - min_score)
            for candidate in candidates:
                sphere.points.append(Point(x=candidate.world_x, y=candidate.world_y, z=0.12))
                t = (candidate.score - min_score) / span
                sphere.colors.append(ColorRGBA(r=float(1.0 - t), g=float(t), b=0.1, a=0.9))
        markers.append(sphere)

        if candidates:
            best = candidates[0]
            cube = Marker()
            cube.header.stamp = sphere.header.stamp
            cube.header.frame_id = self.map_frame
            cube.ns = "selected_frontier"
            cube.id = 2
            cube.type = Marker.CUBE
            cube.action = Marker.ADD
            cube.pose.position.x = best.world_x
            cube.pose.position.y = best.world_y
            cube.pose.position.z = 0.25
            cube.pose.orientation.w = 1.0
            cube.scale.x = 0.35
            cube.scale.y = 0.35
            cube.scale.z = 0.35
            cube.color = ColorRGBA(r=0.0, g=0.8, b=1.0, a=0.95)
            markers.append(cube)

        self.marker_pub.publish(MarkerArray(markers=markers))

    def distance_to_active_goal(self, robot_pose: Tuple[float, float, float]) -> float:
        if self.active_goal is None:
            return float("inf")
        p = self.active_goal.pose.position
        return math.hypot(p.x - robot_pose[0], p.y - robot_pose[1])

    def world_to_map(self, x: float, y: float) -> Optional[Cell]:
        if self.map_msg is None:
            return None
        info = self.map_msg.info
        origin = info.origin.position
        yaw = yaw_from_quaternion(info.origin.orientation)
        dx = x - origin.x
        dy = y - origin.y
        cos_yaw = math.cos(-yaw)
        sin_yaw = math.sin(-yaw)
        mx = int(math.floor((cos_yaw * dx - sin_yaw * dy) / info.resolution))
        my = int(math.floor((sin_yaw * dx + cos_yaw * dy) / info.resolution))
        if 0 <= mx < info.width and 0 <= my < info.height:
            return (mx, my)
        return None

    def map_to_world(self, mx: int, my: int) -> Tuple[float, float]:
        assert self.map_msg is not None
        info = self.map_msg.info
        origin = info.origin.position
        yaw = yaw_from_quaternion(info.origin.orientation)
        lx = (mx + 0.5) * info.resolution
        ly = (my + 0.5) * info.resolution
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        return (
            origin.x + cos_yaw * lx - sin_yaw * ly,
            origin.y + sin_yaw * lx + cos_yaw * ly,
        )

    def meter_to_cells(self, meters: float) -> int:
        if self.map_msg is None:
            return 1
        return max(1, int(round(meters / max(self.map_msg.info.resolution, 1e-6))))

    def in_bounds(self, mx: int, my: int) -> bool:
        if self.map_data is None:
            return False
        return 0 <= my < self.map_data.shape[0] and 0 <= mx < self.map_data.shape[1]

    def is_blocked(self, mx: int, my: int, allow_unknown: bool) -> bool:
        if self.map_data is None:
            return True
        value = int(self.map_data[my, mx])
        if value == -1:
            return not allow_unknown
        return value >= self.occupied_threshold

    def cell_traversal_cost(self, mx: int, my: int, allow_unknown: bool) -> float:
        if self.map_data is None:
            return 1.0
        value = int(self.map_data[my, mx])
        if value == -1:
            return 2.5 if allow_unknown else float("inf")
        if value <= self.free_threshold:
            return 1.0
        return 1.0 + 4.0 * (value / 100.0)

    @staticmethod
    def reconstruct_path(came_from: Dict[Cell, Cell], goal_node: Cell) -> List[Cell]:
        path = [goal_node]
        current = goal_node
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    @staticmethod
    def neighbors4(mx: int, my: int) -> Iterable[Cell]:
        yield mx + 1, my
        yield mx - 1, my
        yield mx, my + 1
        yield mx, my - 1

    @staticmethod
    def neighbors8(mx: int, my: int) -> Iterable[Cell]:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                yield mx + dx, my + dy

    @staticmethod
    def cell_distance(a: Cell, b: Cell) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FrontierGlobalPlannerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
