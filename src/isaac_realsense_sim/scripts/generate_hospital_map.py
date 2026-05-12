#!/usr/bin/env python3
"""Generate the PGM/YAML map that matches the generated hospital world."""

import argparse
import math
from pathlib import Path

import numpy as np

from hospital_layout import (
    MAP_HEIGHT,
    MAP_ORIGIN,
    MAP_RESOLUTION,
    MAP_WIDTH,
    floor_bounds,
    occupied_boxes,
)


UNKNOWN = 205
FREE = 254
OCCUPIED = 0


def world_to_image(x: float, y: float) -> tuple[int, int]:
    px = int(math.floor((x - MAP_ORIGIN[0]) / MAP_RESOLUTION))
    map_y = int(math.floor((y - MAP_ORIGIN[1]) / MAP_RESOLUTION))
    py = MAP_HEIGHT - 1 - map_y
    return px, py


def fill_rect(image: np.ndarray, x: float, y: float, sx: float, sy: float, value: int) -> None:
    min_x, max_y = world_to_image(x - sx * 0.5, y - sy * 0.5)
    max_x, min_y = world_to_image(x + sx * 0.5, y + sy * 0.5)
    x0 = max(0, min(min_x, max_x))
    x1 = min(MAP_WIDTH - 1, max(min_x, max_x))
    y0 = max(0, min(min_y, max_y))
    y1 = min(MAP_HEIGHT - 1, max(min_y, max_y))
    if x1 >= x0 and y1 >= y0:
        image[y0 : y1 + 1, x0 : x1 + 1] = np.uint8(value)


def generate_image() -> np.ndarray:
    image = np.full((MAP_HEIGHT, MAP_WIDTH), UNKNOWN, dtype=np.uint8)
    min_x, min_y, max_x, max_y = floor_bounds()
    fill_rect(image, (min_x + max_x) * 0.5, (min_y + max_y) * 0.5, max_x - min_x, max_y - min_y, FREE)
    for spec in occupied_boxes():
        fill_rect(image, spec.x, spec.y, spec.sx, spec.sy, OCCUPIED)
    return image


def write_pgm(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(f"P5\n{image.shape[1]} {image.shape[0]}\n255\n".encode("ascii"))
        stream.write(image.tobytes())


def write_yaml(path: Path, pgm_name: str) -> None:
    path.write_text(
        "\n".join(
            [
                f"image: {pgm_name}",
                "mode: trinary",
                f"resolution: {MAP_RESOLUTION:.3f}",
                f"origin: [{MAP_ORIGIN[0]:.3f}, {MAP_ORIGIN[1]:.3f}, {MAP_ORIGIN[2]:.3f}]",
                "negate: 0",
                "occupied_thresh: 0.65",
                "free_thresh: 0.196",
                "frame_id: odom",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> int:
    default_dir = Path(__file__).resolve().parents[1] / "maps"
    parser = argparse.ArgumentParser(description="Generate the Isaac hospital PGM/YAML map.")
    parser.add_argument("--output-dir", default=str(default_dir))
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    pgm_path = output_dir / "isaac_hospital_map.pgm"
    yaml_path = output_dir / "isaac_hospital_map.yaml"
    image = generate_image()
    write_pgm(pgm_path, image)
    write_yaml(yaml_path, pgm_path.name)
    occupied = int(np.count_nonzero(image == OCCUPIED))
    free = int(np.count_nonzero(image == FREE))
    unknown = int(np.count_nonzero(image == UNKNOWN))
    print(f"Wrote {pgm_path} ({MAP_WIDTH}x{MAP_HEIGHT}, free={free}, occupied={occupied}, unknown={unknown})")
    print(f"Wrote {yaml_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
