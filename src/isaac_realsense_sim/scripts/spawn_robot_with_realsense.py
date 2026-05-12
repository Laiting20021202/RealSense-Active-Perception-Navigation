#!/usr/bin/env python3
"""Spawn a simple mobile base, RealSense-like camera, and ROS2 camera graph."""

import math


def _make_material(stage, path, color):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color[:3]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _cube(stage, path, xyz, size, color):
    from pxr import Gf, UsdGeom, UsdShade

    prim = stage.DefinePrim(path, "Cube")
    cube = UsdGeom.Cube(prim)
    cube.GetSizeAttr().Set(1.0)
    xform = UsdGeom.XformCommonAPI(prim)
    xform.SetTranslate(Gf.Vec3d(*xyz))
    xform.SetScale(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI(prim).Bind(_make_material(stage, path + "_mat", color))
    return prim


def create_simple_robot(stage, robot_path="/World/Robot", camera_height=0.38, camera_pitch_deg=-7.0):
    """Create a kinematic differential-base visual with a camera prim."""

    from pxr import Gf, UsdGeom

    robot = UsdGeom.Xform.Define(stage, robot_path)
    UsdGeom.XformCommonAPI(robot).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))

    _cube(stage, robot_path + "/base_body", (0.0, 0.0, 0.14), (0.52, 0.36, 0.22), (0.10, 0.12, 0.14))
    _cube(stage, robot_path + "/front_bumper", (0.31, 0.0, 0.17), (0.08, 0.34, 0.12), (0.12, 0.30, 0.42))
    _cube(stage, robot_path + "/left_wheel", (0.0, 0.235, 0.085), (0.16, 0.055, 0.16), (0.02, 0.02, 0.02))
    _cube(stage, robot_path + "/right_wheel", (0.0, -0.235, 0.085), (0.16, 0.055, 0.16), (0.02, 0.02, 0.02))
    _cube(stage, robot_path + "/caster", (-0.22, 0.0, 0.055), (0.08, 0.08, 0.08), (0.45, 0.45, 0.45))
    _cube(stage, robot_path + "/camera_body", (0.31, 0.0, camera_height), (0.04, 0.11, 0.04), (0.06, 0.16, 0.38))

    camera_path = robot_path + "/realsense_camera"
    camera_prim = stage.DefinePrim(camera_path, "Camera")
    camera = UsdGeom.Camera(camera_prim)
    camera.GetProjectionAttr().Set("perspective")
    camera.GetHorizontalApertureAttr().Set(20.955)
    camera.GetVerticalApertureAttr().Set(15.7)
    camera.GetFocalLengthAttr().Set(10.5)
    camera.GetFocusDistanceAttr().Set(1.5)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.2, 8.0))
    xform = UsdGeom.XformCommonAPI(camera_prim)
    xform.SetTranslate(Gf.Vec3d(0.34, 0.0, camera_height))
    # USD cameras look along local -Z with local +Y as image up. This rotation
    # points the camera forward along robot +X, keeps image up near robot +Z,
    # and then applies the requested downward pitch without rolling the image.
    xform.SetRotate(
        (90.0 + float(camera_pitch_deg), 0.0, -90.0),
        UsdGeom.XformCommonAPI.RotationOrderXYZ,
    )
    return robot_path, camera_path


def create_camera_ros2_graph(
    graph_path,
    camera_prim_path,
    width=640,
    height=480,
    fps=30.0,
    sim_render_hz=60.0,
):
    """Create ROS2 image/depth/pointcloud publishers for the camera prim."""

    import omni.graph.core as og

    try:
        import usdrt.Sdf as Sdf
    except Exception:
        from pxr import Sdf

    frame_skip = max(0, int(round(max(sim_render_hz, 1.0) / max(fps, 1.0))) - 1)
    keys = og.Controller.Keys
    graph, _, _, _ = og.Controller.edit(
        {"graph_path": graph_path, "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                ("CreateRenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("ColorImage", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("ColorInfo", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
                ("DepthImage", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("DepthInfo", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
                ("PointCloud", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("AlignedDepth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("AlignedDepthInfo", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
            ],
            keys.SET_VALUES: [
                ("CreateRenderProduct.inputs:cameraPrim", [Sdf.Path(camera_prim_path)]),
                ("CreateRenderProduct.inputs:width", int(width)),
                ("CreateRenderProduct.inputs:height", int(height)),
                ("ColorImage.inputs:topicName", "/camera/color/image_raw"),
                ("ColorImage.inputs:type", "rgb"),
                ("ColorImage.inputs:frameId", "camera_color_optical_frame"),
                ("ColorImage.inputs:frameSkipCount", frame_skip),
                ("ColorInfo.inputs:topicName", "/camera/color/camera_info"),
                ("ColorInfo.inputs:frameId", "camera_color_optical_frame"),
                ("ColorInfo.inputs:frameSkipCount", frame_skip),
                ("DepthImage.inputs:topicName", "/camera/depth/image_rect_raw"),
                ("DepthImage.inputs:type", "depth"),
                ("DepthImage.inputs:frameId", "camera_depth_optical_frame"),
                ("DepthImage.inputs:frameSkipCount", frame_skip),
                ("DepthInfo.inputs:topicName", "/camera/depth/camera_info"),
                ("DepthInfo.inputs:frameId", "camera_depth_optical_frame"),
                ("DepthInfo.inputs:frameSkipCount", frame_skip),
                ("PointCloud.inputs:topicName", "/camera/depth/color/points"),
                ("PointCloud.inputs:type", "depth_pcl"),
                ("PointCloud.inputs:frameId", "camera_depth_optical_frame"),
                ("PointCloud.inputs:frameSkipCount", frame_skip),
                ("AlignedDepth.inputs:topicName", "/camera/aligned_depth_to_color/image_raw"),
                ("AlignedDepth.inputs:type", "depth"),
                ("AlignedDepth.inputs:frameId", "camera_color_optical_frame"),
                ("AlignedDepth.inputs:frameSkipCount", frame_skip),
                ("AlignedDepthInfo.inputs:topicName", "/camera/aligned_depth_to_color/camera_info"),
                ("AlignedDepthInfo.inputs:frameId", "camera_color_optical_frame"),
                ("AlignedDepthInfo.inputs:frameSkipCount", frame_skip),
            ],
            keys.CONNECT: [
                ("OnPlaybackTick.outputs:tick", "CreateRenderProduct.inputs:execIn"),
                ("CreateRenderProduct.outputs:execOut", "ColorImage.inputs:execIn"),
                ("CreateRenderProduct.outputs:execOut", "ColorInfo.inputs:execIn"),
                ("CreateRenderProduct.outputs:execOut", "DepthImage.inputs:execIn"),
                ("CreateRenderProduct.outputs:execOut", "DepthInfo.inputs:execIn"),
                ("CreateRenderProduct.outputs:execOut", "PointCloud.inputs:execIn"),
                ("CreateRenderProduct.outputs:execOut", "AlignedDepth.inputs:execIn"),
                ("CreateRenderProduct.outputs:execOut", "AlignedDepthInfo.inputs:execIn"),
                ("CreateRenderProduct.outputs:renderProductPath", "ColorImage.inputs:renderProductPath"),
                ("CreateRenderProduct.outputs:renderProductPath", "ColorInfo.inputs:renderProductPath"),
                ("CreateRenderProduct.outputs:renderProductPath", "DepthImage.inputs:renderProductPath"),
                ("CreateRenderProduct.outputs:renderProductPath", "DepthInfo.inputs:renderProductPath"),
                ("CreateRenderProduct.outputs:renderProductPath", "PointCloud.inputs:renderProductPath"),
                ("CreateRenderProduct.outputs:renderProductPath", "AlignedDepth.inputs:renderProductPath"),
                ("CreateRenderProduct.outputs:renderProductPath", "AlignedDepthInfo.inputs:renderProductPath"),
            ],
        },
    )
    og.Controller.evaluate_sync(graph)
    return graph


def create_clock_graph(graph_path="/World/ROS_Clock"):
    import omni.graph.core as og

    keys = og.Controller.Keys
    graph, _, _, _ = og.Controller.edit(
        {"graph_path": graph_path, "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
            ],
            keys.SET_VALUES: [
                ("PublishClock.inputs:topicName", "/clock"),
            ],
            keys.CONNECT: [
                ("OnPlaybackTick.outputs:tick", "PublishClock.inputs:execIn"),
                ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"),
            ],
        },
    )
    return graph


def main():
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": False})
    import omni
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, "/World")
    _, camera_path = create_simple_robot(stage)
    create_camera_ros2_graph("/World/ROS_Camera", camera_path)
    create_clock_graph()
    print("Spawned simple RealSense robot. Press Ctrl+C to exit.")
    while simulation_app.is_running():
        simulation_app.update()
    simulation_app.close()


if __name__ == "__main__":
    main()
