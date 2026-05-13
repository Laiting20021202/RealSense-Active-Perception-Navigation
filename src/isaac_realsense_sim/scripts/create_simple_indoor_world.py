#!/usr/bin/env python3
"""Create the generated hospital navigation world inside an Isaac Sim stage.

The world geometry comes from `hospital_layout.py`, which is also used to
generate the static PGM map.  Keeping both sides on the same source of truth is
what prevents the RViz map and Isaac scene from drifting apart.
"""

import argparse
import sys

from hospital_layout import FLOOR_RECT, OBSTACLE_BOXES, WALL_BOXES


def _make_material(stage, path, color):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color[:3]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.48)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _box(stage, path, xyz, size, color, collision=True):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    prim = stage.DefinePrim(path, "Cube")
    cube = UsdGeom.Cube(prim)
    cube.GetSizeAttr().Set(1.0)
    xform = UsdGeom.XformCommonAPI(prim)
    xform.SetTranslate(Gf.Vec3d(*xyz))
    xform.SetScale(Gf.Vec3f(*size))
    material = _make_material(stage, path + "_mat", color)
    UsdShade.MaterialBindingAPI(prim).Bind(material)
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim)
    return prim


def _wall_segment(stage, path, spec, wall_color, trim_color):
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    _box(stage, path, (x, y, h * 0.5), (sx, sy, h), wall_color)
    _box(stage, path + "_dark_baseboard", (x, y, 0.09), (sx * 1.01, sy * 1.08, 0.16), trim_color, collision=False)
    _box(stage, path + "_top_cap", (x, y, h - 0.04), (sx * 1.01, sy * 1.04, 0.08), (0.34, 0.44, 0.48), collision=False)


def _add_floor_tiles(stage, root_path, floor_rect, line_color):
    fx, fy, fsx, fsy = floor_rect
    min_x = fx - fsx * 0.5
    max_x = fx + fsx * 0.5
    min_y = fy - fsy * 0.5
    max_y = fy + fsy * 0.5
    idx = 0
    x = min_x + 2.0
    while x < max_x:
        _box(stage, f"{root_path}/floor_tile_x_{idx:02d}", (x, fy, 0.003), (0.018, fsy, 0.006), line_color, collision=False)
        x += 2.0
        idx += 1
    idx = 0
    y = min_y + 2.0
    while y < max_y:
        _box(stage, f"{root_path}/floor_tile_y_{idx:02d}", (fx, y, 0.004), (fsx, 0.018, 0.006), line_color, collision=False)
        y += 2.0
        idx += 1


def _cylinder(stage, path, xyz, radius, height, color, collision=True):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    prim = stage.DefinePrim(path, "Cylinder")
    cylinder = UsdGeom.Cylinder(prim)
    cylinder.CreateRadiusAttr(float(radius))
    cylinder.CreateHeightAttr(float(height))
    xform = UsdGeom.XformCommonAPI(prim)
    xform.SetTranslate(Gf.Vec3d(*xyz))
    material = _make_material(stage, path + "_mat", color)
    UsdShade.MaterialBindingAPI(prim).Bind(material)
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim)
    return prim


def _cone(stage, path, xyz, radius, height, color, collision=True):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    prim = stage.DefinePrim(path, "Cone")
    cone = UsdGeom.Cone(prim)
    cone.CreateRadiusAttr(float(radius))
    cone.CreateHeightAttr(float(height))
    xform = UsdGeom.XformCommonAPI(prim)
    xform.SetTranslate(Gf.Vec3d(*xyz))
    material = _make_material(stage, path + "_mat", color)
    UsdShade.MaterialBindingAPI(prim).Bind(material)
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim)
    return prim


def _sphere(stage, path, xyz, radius, color, collision=True):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    prim = stage.DefinePrim(path, "Sphere")
    sphere = UsdGeom.Sphere(prim)
    sphere.CreateRadiusAttr(float(radius))
    xform = UsdGeom.XformCommonAPI(prim)
    xform.SetTranslate(Gf.Vec3d(*xyz))
    material = _make_material(stage, path + "_mat", color)
    UsdShade.MaterialBindingAPI(prim).Bind(material)
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim)
    return prim


def _sofa(stage, path, spec, color):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    dark = (0.05, 0.14, 0.34)
    _box(stage, path + "/seat", (x, y, 0.23), (sx, sy, 0.34), color)
    _box(stage, path + "/back", (x, y + sy * 0.42, h * 0.55), (sx, sy * 0.18, h), color)
    _box(stage, path + "/left_arm", (x - sx * 0.46, y, h * 0.43), (sx * 0.10, sy, h * 0.72), color)
    _box(stage, path + "/right_arm", (x + sx * 0.46, y, h * 0.43), (sx * 0.10, sy, h * 0.72), color)
    for idx, dx in enumerate([-0.38, 0.38]):
        for idy, dy in enumerate([-0.30, 0.30]):
            _box(
                stage,
                f"{path}/leg_{idx}_{idy}",
                (x + dx * sx, y + dy * sy, 0.09),
                (0.10, 0.10, 0.18),
                dark,
            )


def _bed(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    _box(stage, path + "/dark_frame", (x, y, 0.20), (sx, sy, 0.24), (0.18, 0.22, 0.25))
    _box(stage, path + "/mattress", (x, y, 0.43), (sx * 0.92, sy * 0.92, 0.22), (0.72, 0.82, 0.92))
    _box(stage, path + "/blanket", (x + sx * 0.12, y, 0.58), (sx * 0.58, sy * 0.86, 0.08), (0.36, 0.56, 0.84), collision=False)
    _box(stage, path + "/white_pillow", (x - sx * 0.34, y, 0.62), (sx * 0.22, sy * 0.78, 0.12), (0.92, 0.93, 0.88), collision=False)
    _box(stage, path + "/headboard", (x - sx * 0.50, y, 0.62), (0.08, sy, h * 0.82), (0.55, 0.62, 0.66))
    _box(stage, path + "/side_rail_left", (x, y - sy * 0.50, 0.62), (sx * 0.78, 0.045, 0.36), (0.72, 0.76, 0.78), collision=False)
    _box(stage, path + "/side_rail_right", (x, y + sy * 0.50, 0.62), (sx * 0.78, 0.045, 0.36), (0.72, 0.76, 0.78), collision=False)


def _cabinet(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    _box(stage, path + "/cabinet_body", (x, y, h * 0.5), (sx, sy, h), (0.70, 0.55, 0.34))
    for idx, z in enumerate([0.28, 0.52, 0.76]):
        _box(stage, f"{path}/drawer_{idx}", (x, y - sy * 0.515, z), (sx * 0.84, 0.035, 0.12), (0.80, 0.65, 0.42), collision=False)
        _box(stage, f"{path}/handle_{idx}", (x, y - sy * 0.545, z), (sx * 0.42, 0.025, 0.025), (0.08, 0.08, 0.07), collision=False)


def _counter(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    _box(stage, path + "/counter_base", (x, y, h * 0.42), (sx, sy, h * 0.84), (0.48, 0.58, 0.62))
    _box(stage, path + "/dark_countertop", (x, y, h * 0.90), (sx * 1.05, sy * 1.08, 0.08), (0.16, 0.18, 0.19), collision=False)
    _box(stage, path + "/computer_screen", (x + sx * 0.22, y, h * 1.14), (0.08, sy * 0.45, 0.28), (0.02, 0.03, 0.04), collision=False)
    _box(stage, path + "/keyboard", (x + sx * 0.05, y, h * 0.96), (0.34, sy * 0.40, 0.025), (0.04, 0.04, 0.04), collision=False)


def _chair(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    seat_color = (0.55, 0.24, 0.20)
    frame_color = (0.08, 0.08, 0.08)
    _box(stage, path + "/seat", (x, y, 0.36), (sx, sy, 0.12), seat_color)
    _box(stage, path + "/back", (x, y + sy * 0.42, h * 0.68), (sx, sy * 0.12, h * 0.62), seat_color)
    for idx, dx in enumerate([-0.38, 0.38]):
        for idy, dy in enumerate([-0.35, 0.35]):
            _box(stage, f"{path}/leg_{idx}_{idy}", (x + dx * sx, y + dy * sy, 0.18), (0.055, 0.055, 0.36), frame_color)


def _privacy_screen(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    _box(stage, path + "/teal_panel", (x, y, h * 0.52), (sx, sy, h), (0.30, 0.58, 0.64))
    _box(stage, path + "/metal_foot", (x, y, 0.05), (sx * 3.2, sy * 0.85, 0.08), (0.20, 0.22, 0.22), collision=False)


def _iv_stand(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    _cylinder(stage, path + "/pole", (x, y, h * 0.50), 0.025, h, (0.68, 0.70, 0.70))
    _box(stage, path + "/crossbar", (x, y, h * 0.93), (sx * 1.3, 0.035, 0.035), (0.68, 0.70, 0.70), collision=False)
    _sphere(stage, path + "/fluid_bag", (x + sx * 0.32, y, h * 0.75), sx * 0.18, (0.80, 0.92, 0.96), collision=False)


def _wheelchair(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    _box(stage, path + "/seat", (x, y, 0.33), (sx * 0.72, sy * 0.68, 0.16), (0.05, 0.05, 0.06))
    _box(stage, path + "/back", (x - sx * 0.28, y, h * 0.62), (0.10, sy * 0.68, h * 0.62), (0.05, 0.05, 0.06))
    _cylinder(stage, path + "/left_wheel", (x, y + sy * 0.46, 0.32), sx * 0.25, 0.055, (0.02, 0.02, 0.02))
    _cylinder(stage, path + "/right_wheel", (x, y - sy * 0.46, 0.32), sx * 0.25, 0.055, (0.02, 0.02, 0.02))
    _box(stage, path + "/silver_frame", (x + sx * 0.12, y, 0.48), (sx * 0.08, sy, 0.08), (0.64, 0.66, 0.66), collision=False)


def _cart(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    for idx, z in enumerate([0.28, 0.58, 0.88]):
        _box(stage, f"{path}/shelf_{idx}", (x, y, z), (sx, sy, 0.08), (0.86, 0.60, 0.28))
    for idx, dx in enumerate([-0.42, 0.42]):
        for idy, dy in enumerate([-0.38, 0.38]):
            _cylinder(stage, f"{path}/caster_{idx}_{idy}", (x + dx * sx, y + dy * sy, 0.08), 0.055, 0.04, (0.03, 0.03, 0.03))


def _vending_machine(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    _box(stage, path + "/red_body", (x, y, h * 0.5), (sx, sy, h), (0.55, 0.08, 0.06))
    _box(stage, path + "/glass_front", (x, y - sy * 0.52, h * 0.55), (sx * 0.72, 0.035, h * 0.58), (0.05, 0.12, 0.18), collision=False)
    _box(stage, path + "/white_label", (x, y - sy * 0.55, h * 0.88), (sx * 0.60, 0.03, 0.16), (0.95, 0.95, 0.88), collision=False)


def _traffic_cone(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    _box(stage, path + "/black_base", (x, y, 0.025), (sx, sy, 0.05), (0.03, 0.03, 0.03))
    _cone(stage, path + "/orange_body", (x, y, h * 0.50), min(sx, sy) * 0.38, h, (1.0, 0.36, 0.02))
    _cylinder(stage, path + "/white_band", (x, y, h * 0.46), min(sx, sy) * 0.22, 0.045, (1.0, 1.0, 1.0), collision=False)


def _plant(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    _cylinder(stage, path + "/brown_pot", (x, y, 0.22), min(sx, sy) * 0.34, 0.44, (0.42, 0.22, 0.10))
    _sphere(stage, path + "/green_leaf_ball", (x, y, h * 0.78), min(sx, sy) * 0.48, (0.05, 0.42, 0.14), collision=False)
    _sphere(stage, path + "/green_leaf_side", (x + sx * 0.18, y - sy * 0.12, h * 0.63), min(sx, sy) * 0.32, (0.06, 0.52, 0.18), collision=False)


def _round_table(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    radius = min(sx, sy) * 0.48
    _cylinder(stage, path + "/table_top", (x, y, h), radius, 0.08, (0.64, 0.42, 0.24))
    _cylinder(stage, path + "/center_leg", (x, y, h * 0.48), 0.08, h * 0.9, (0.28, 0.24, 0.20))


def _wet_floor_sign(stage, path, spec):
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, path)
    x, y, sx, sy, h = spec.x, spec.y, spec.sx, spec.sy, spec.height
    _box(stage, path + "/yellow_panel", (x, y, h * 0.48), (sx, 0.06, h * 0.90), (1.0, 0.82, 0.05))
    _box(stage, path + "/black_base", (x, y, 0.03), (sx * 1.05, sy, 0.06), (0.03, 0.03, 0.03))


def _spawn_object(stage, root_path, spec, colors):
    path = f"{root_path}/{spec.name}"
    if spec.color == "sofa":
        _sofa(stage, path, spec, colors["sofa"])
    elif spec.color == "bed":
        _bed(stage, path, spec)
    elif spec.color == "cabinet":
        _cabinet(stage, path, spec)
    elif spec.color == "counter":
        _counter(stage, path, spec)
    elif spec.color == "cone":
        _traffic_cone(stage, path, spec)
    elif spec.color == "plant":
        _plant(stage, path, spec)
    elif spec.color == "table":
        _round_table(stage, path, spec)
    elif spec.color == "sign":
        _wet_floor_sign(stage, path, spec)
    elif spec.color == "chair":
        _chair(stage, path, spec)
    elif spec.color == "screen":
        _privacy_screen(stage, path, spec)
    elif spec.color == "iv":
        _iv_stand(stage, path, spec)
    elif spec.color == "wheelchair":
        _wheelchair(stage, path, spec)
    elif spec.color == "cart":
        _cart(stage, path, spec)
    elif spec.color == "vending":
        _vending_machine(stage, path, spec)
    else:
        _box(
            stage,
            path,
            (spec.x, spec.y, spec.height * 0.5),
            (spec.sx, spec.sy, spec.height),
            colors.get(spec.color, colors["accent"]),
        )


def add_navigation_lighting(stage, root_path="/World/NavigationLighting"):
    """Add bright neutral lighting for camera/depth debugging."""

    from pxr import Gf, UsdGeom, UsdLux

    UsdGeom.Xform.Define(stage, root_path)

    dome = UsdLux.DomeLight.Define(stage, root_path + "/Dome")
    dome.CreateIntensityAttr(1800.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

    sun = UsdLux.DistantLight.Define(stage, root_path + "/SoftSun")
    sun.CreateIntensityAttr(1800.0)
    sun.CreateAngleAttr(0.7)
    UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate((-45.0, 0.0, 35.0))

    light_positions = [
        (-12.0, 0.0, 4.0),
        (-4.0, 0.0, 4.0),
        (4.0, 0.0, 4.0),
        (12.0, 0.0, 4.0),
        (-9.0, 6.0, 4.0),
        (9.0, 6.0, 4.0),
        (-9.0, -6.0, 4.0),
        (9.0, -6.0, 4.0),
    ]
    for idx, xyz in enumerate(light_positions):
        light = UsdLux.SphereLight.Define(stage, f"{root_path}/CeilingLight_{idx:02d}")
        light.CreateIntensityAttr(8500.0)
        light.CreateRadiusAttr(0.85)
        light.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.90))
        UsdGeom.XformCommonAPI(light.GetPrim()).SetTranslate(Gf.Vec3d(*xyz))


def create_simple_indoor_world(stage, root_path="/World/FallbackIndoor"):
    """Create a hospital-like world with corridors, rooms, furniture, and lights."""

    from pxr import UsdGeom, UsdPhysics

    UsdGeom.Xform.Define(stage, root_path)
    if not stage.GetPrimAtPath("/World/PhysicsScene").IsValid():
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

    floor_color = (0.42, 0.45, 0.43)
    floor_line_color = (0.28, 0.31, 0.30)
    wall_color = (0.48, 0.62, 0.66)
    trim_color = (0.16, 0.24, 0.28)
    bed_color = (0.60, 0.72, 0.86)
    cabinet_color = (0.76, 0.66, 0.52)
    counter_color = (0.70, 0.76, 0.78)
    accent_color = (0.92, 0.58, 0.22)
    sofa_color = (0.06, 0.20, 0.55)
    colors = {
        "wall": wall_color,
        "bed": bed_color,
        "cabinet": cabinet_color,
        "counter": counter_color,
        "accent": accent_color,
        "sofa": sofa_color,
        "chair": (0.55, 0.24, 0.20),
        "screen": (0.30, 0.58, 0.64),
        "iv": (0.68, 0.70, 0.70),
        "wheelchair": (0.05, 0.05, 0.06),
        "cart": (0.86, 0.60, 0.28),
        "vending": (0.55, 0.08, 0.06),
    }

    fx, fy, fsx, fsy = FLOOR_RECT
    _box(stage, root_path + "/floor", (fx, fy, -0.025), (fsx, fsy, 0.05), floor_color)
    _add_floor_tiles(stage, root_path, FLOOR_RECT, floor_line_color)

    for spec in WALL_BOXES:
        _wall_segment(
            stage,
            f"{root_path}/{spec.name}",
            spec,
            colors.get(spec.color, wall_color),
            trim_color,
        )

    for spec in OBSTACLE_BOXES:
        _spawn_object(stage, root_path, spec, colors)

    add_navigation_lighting(stage)


def main():
    parser = argparse.ArgumentParser(description="Create a generated Isaac Sim hospital world USD.")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": True})
    import omni
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, "/World")
    create_simple_indoor_world(stage)
    if args.output:
        stage.Export(args.output)
        print(f"Saved generated hospital world to {args.output}")
    simulation_app.close()


if __name__ == "__main__":
    sys.exit(main())
