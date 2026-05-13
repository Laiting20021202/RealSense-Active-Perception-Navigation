"""Shared generated hospital layout for Isaac Sim and the static PGM map.

The boxes in this file are the single source of truth for the generated
hospital-like navigation world.  `create_simple_indoor_world.py` instantiates
them as USD collision/visual boxes, and `generate_hospital_map.py` rasterizes
the same boxes into `maps/isaac_hospital_map.pgm`.
"""

from dataclasses import dataclass
from typing import Iterable, Tuple


MAP_RESOLUTION = 0.05
MAP_WIDTH = 800
MAP_HEIGHT = 520
MAP_ORIGIN = (-20.0, -13.0, 0.0)

FLOOR_RECT = (0.0, 0.0, 36.0, 20.0)  # center_x, center_y, size_x, size_y
ROBOT_START = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class BoxSpec:
    name: str
    x: float
    y: float
    sx: float
    sy: float
    height: float = 1.7
    color: str = "wall"


WALL_BOXES = [
    # Outer shell.
    BoxSpec("outer_north", 0.0, 10.0, 36.0, 0.18),
    BoxSpec("outer_south", 0.0, -10.0, 36.0, 0.18),
    BoxSpec("outer_east", 18.0, 0.0, 0.18, 20.0),
    BoxSpec("outer_west", -18.0, 0.0, 0.18, 20.0),
    # Corridor dividers with door gaps into rooms.
    BoxSpec("upper_corridor_wall_w", -15.0, 2.0, 5.8, 0.16),
    BoxSpec("upper_corridor_wall_l", -7.8, 2.0, 4.4, 0.16),
    BoxSpec("upper_corridor_wall_c", 0.0, 2.0, 3.8, 0.16),
    BoxSpec("upper_corridor_wall_r", 7.8, 2.0, 4.4, 0.16),
    BoxSpec("upper_corridor_wall_e", 15.0, 2.0, 5.8, 0.16),
    BoxSpec("lower_corridor_wall_w", -15.0, -2.0, 5.8, 0.16),
    BoxSpec("lower_corridor_wall_l", -7.8, -2.0, 4.4, 0.16),
    BoxSpec("lower_corridor_wall_c", 0.0, -2.0, 3.8, 0.16),
    BoxSpec("lower_corridor_wall_r", 7.8, -2.0, 4.4, 0.16),
    BoxSpec("lower_corridor_wall_e", 15.0, -2.0, 5.8, 0.16),
    # Room dividers above and below the central corridor.
    BoxSpec("upper_room_divider_1", -12.0, 6.0, 0.16, 8.0),
    BoxSpec("upper_room_divider_2", -6.0, 6.0, 0.16, 8.0),
    BoxSpec("upper_room_divider_3", 0.0, 6.0, 0.16, 8.0),
    BoxSpec("upper_room_divider_4", 6.0, 6.0, 0.16, 8.0),
    BoxSpec("upper_room_divider_5", 12.0, 6.0, 0.16, 8.0),
    BoxSpec("lower_room_divider_1", -12.0, -6.0, 0.16, 8.0),
    BoxSpec("lower_room_divider_2", -6.0, -6.0, 0.16, 8.0),
    BoxSpec("lower_room_divider_3", 0.0, -6.0, 0.16, 8.0),
    BoxSpec("lower_room_divider_4", 6.0, -6.0, 0.16, 8.0),
    BoxSpec("lower_room_divider_5", 12.0, -6.0, 0.16, 8.0),
    # Two short pinch points in the main corridor for avoidance tests.
    BoxSpec("corridor_pinch_north", 3.2, 0.95, 0.18, 1.9),
    BoxSpec("corridor_pinch_south", -3.2, -0.95, 0.18, 1.9),
]


OBSTACLE_BOXES = [
    # Beds and cabinets in upper rooms.
    BoxSpec("bed_upper_1", -15.2, 6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("bed_upper_2", -9.2, 6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("bed_upper_3", -3.1, 6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("bed_upper_4", 3.1, 6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("bed_upper_5", 9.2, 6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("bed_upper_6", 15.2, 6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("cabinet_upper_1", -16.7, 8.9, 0.65, 0.55, 1.0, "cabinet"),
    BoxSpec("cabinet_upper_2", -4.5, 8.9, 0.65, 0.55, 1.0, "cabinet"),
    BoxSpec("cabinet_upper_3", 7.6, 8.9, 0.65, 0.55, 1.0, "cabinet"),
    BoxSpec("cabinet_upper_4", 16.7, 8.9, 0.65, 0.55, 1.0, "cabinet"),
    # Beds and cabinets in lower rooms.
    BoxSpec("bed_lower_1", -15.2, -6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("bed_lower_2", -9.2, -6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("bed_lower_3", -3.1, -6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("bed_lower_4", 3.1, -6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("bed_lower_5", 9.2, -6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("bed_lower_6", 15.2, -6.8, 2.2, 0.85, 0.55, "bed"),
    BoxSpec("cabinet_lower_1", -16.7, -8.9, 0.65, 0.55, 1.0, "cabinet"),
    BoxSpec("cabinet_lower_2", -4.5, -8.9, 0.65, 0.55, 1.0, "cabinet"),
    BoxSpec("cabinet_lower_3", 7.6, -8.9, 0.65, 0.55, 1.0, "cabinet"),
    BoxSpec("cabinet_lower_4", 16.7, -8.9, 0.65, 0.55, 1.0, "cabinet"),
    # Central navigation clutter that RealSense should see and avoid.
    BoxSpec("nurse_station_left", -1.35, 0.85, 1.55, 0.65, 0.95, "counter"),
    BoxSpec("nurse_station_right", 1.35, -0.85, 1.55, 0.65, 0.95, "counter"),
    BoxSpec("wheelchair_obstacle", 7.1, 0.85, 0.7, 0.7, 0.8, "wheelchair"),
    BoxSpec("supply_cart", -8.2, -0.85, 0.9, 0.55, 0.9, "cart"),
    BoxSpec("privacy_screen_upper_left", -10.3, 5.2, 0.16, 1.45, 1.45, "screen"),
    BoxSpec("privacy_screen_upper_right", 10.3, 5.2, 0.16, 1.45, 1.45, "screen"),
    BoxSpec("privacy_screen_lower_left", -10.3, -5.2, 0.16, 1.45, 1.45, "screen"),
    BoxSpec("privacy_screen_lower_right", 10.3, -5.2, 0.16, 1.45, 1.45, "screen"),
    BoxSpec("iv_stand_upper_1", -14.0, 5.85, 0.28, 0.28, 1.35, "iv"),
    BoxSpec("iv_stand_upper_2", 4.4, 5.85, 0.28, 0.28, 1.35, "iv"),
    BoxSpec("iv_stand_lower_1", -2.0, -5.85, 0.28, 0.28, 1.35, "iv"),
    BoxSpec("iv_stand_lower_2", 14.0, -5.85, 0.28, 0.28, 1.35, "iv"),
    # VLM / RoboPoint recognizable test objects.
    BoxSpec("blue_sofa_waiting_area", -14.8, 0.85, 2.5, 0.95, 0.82, "sofa"),
    BoxSpec("round_table_waiting_area", -11.3, 0.75, 0.85, 0.85, 0.70, "table"),
    BoxSpec("waiting_chair_1", -11.3, 1.68, 0.55, 0.55, 0.82, "chair"),
    BoxSpec("waiting_chair_2", -11.3, -0.18, 0.55, 0.55, 0.82, "chair"),
    BoxSpec("waiting_chair_3", -10.35, 0.75, 0.55, 0.55, 0.82, "chair"),
    BoxSpec("waiting_chair_4", -12.25, 0.75, 0.55, 0.55, 0.82, "chair"),
    BoxSpec("vending_machine_waiting_area", -16.9, 0.10, 0.62, 0.50, 1.65, "vending"),
    BoxSpec("orange_traffic_cone_1", -4.7, 0.72, 0.55, 0.55, 0.72, "cone"),
    BoxSpec("orange_traffic_cone_2", -4.05, 0.72, 0.55, 0.55, 0.72, "cone"),
    BoxSpec("orange_traffic_cone_3", 5.0, -0.72, 0.55, 0.55, 0.72, "cone"),
    BoxSpec("yellow_wet_floor_sign", 9.7, -0.85, 0.55, 0.45, 0.82, "sign"),
    BoxSpec("green_potted_plant_1", -16.0, -0.75, 0.65, 0.65, 1.15, "plant"),
    BoxSpec("green_potted_plant_2", 15.8, 0.75, 0.65, 0.65, 1.15, "plant"),
]


def occupied_boxes() -> Iterable[BoxSpec]:
    yield from WALL_BOXES
    yield from OBSTACLE_BOXES


def floor_bounds() -> Tuple[float, float, float, float]:
    cx, cy, sx, sy = FLOOR_RECT
    return cx - sx * 0.5, cy - sy * 0.5, cx + sx * 0.5, cy + sy * 0.5
