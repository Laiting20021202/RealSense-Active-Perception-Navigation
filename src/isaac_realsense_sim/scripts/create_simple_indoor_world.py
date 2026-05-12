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
    elif spec.color == "cone":
        _traffic_cone(stage, path, spec)
    elif spec.color == "plant":
        _plant(stage, path, spec)
    elif spec.color == "table":
        _round_table(stage, path, spec)
    elif spec.color == "sign":
        _wet_floor_sign(stage, path, spec)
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

    floor_color = (0.62, 0.64, 0.62)
    wall_color = (0.88, 0.90, 0.86)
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
    }

    fx, fy, fsx, fsy = FLOOR_RECT
    _box(stage, root_path + "/floor", (fx, fy, -0.025), (fsx, fsy, 0.05), floor_color)

    for spec in WALL_BOXES:
        _box(
            stage,
            f"{root_path}/{spec.name}",
            (spec.x, spec.y, spec.height * 0.5),
            (spec.sx, spec.sy, spec.height),
            colors.get(spec.color, wall_color),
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
