"""Build a self-contained, Z-up Isaac Sim stage from the local Techman TM20S."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import collada
import numpy as np
from scipy.spatial.transform import Rotation
from stl import mesh as stl_mesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tm2_ros2/tm_description"
MESHES = SOURCE / "meshes/tm20s"
MODEL = SOURCE / "xacro/macro.tm20s-nominal.urdf.xacro"
OUTPUT = ROOT / "scenes/TM20S.usd"
ARM = "/World/TM20S"
# A bent display pose in degrees, not a calibrated home position.
POSE = (0, -23, 112, 1, 80, 0)
EYE, TARGET = (1.67, -2.55, 1.35), (0.065, -0.11, 0.43)


def vec(v):
    return Gf.Vec3f(*map(float, v))


def quat(r):
    x, y, z, w = r.as_quat()
    return Gf.Quatf(float(w), vec((x, y, z)))


def material(stage, name, rgb, roughness, metallic):
    m = UsdShade.Material.Define(stage, "/World/Looks/" + name)
    s = UsdShade.Shader.Define(stage, m.GetPath().AppendChild("Surface"))
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(vec(rgb))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def bind(obj, mat):
    UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat)


def mesh(stage, path, vertices, faces):
    m = UsdGeom.Mesh.Define(stage, path)
    v = np.ascontiguousarray(vertices, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
    m.CreateExtentAttr([vec(v.min(0)), vec(v.max(0))])
    m.CreateSubdivisionSchemeAttr("none")
    return m


def geometry(stage, path, i, paint):
    doc = collada.Collada(str(MESHES / f"visual/link{i}.dae"))
    assert doc.assetInfo.upaxis == "Z_UP" and doc.assetInfo.unitmeter == 1
    visual = UsdGeom.Xform.Define(stage, path + "/Visual")
    for obj in doc.scene.objects("geometry"):
        for k, p in enumerate(obj.primitives()):
            ids, idx = np.unique(p.vertex_index.ravel(), return_inverse=True)
            m = mesh(stage, f"{visual.GetPath()}/Part_{k}", p.vertex[ids], idx.reshape(-1, 3))
            n = np.ascontiguousarray(p.normal[p.normal_index.ravel()], dtype=np.float32)
            m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n))
            m.SetNormalsInterpolation("faceVarying")
            rgb = p.material.effect.diffuse[:3]
            # Preserve the separate housing, trim, fastener and flange finishes.
            key = tuple(round(float(x), 2) for x in rgb)
            if key not in paint:
                paint[key] = material(stage, f"Finish_{len(paint)}", key, 0.32, 0.27)
            bind(m, paint[key])
            m.CreateDisplayColorAttr([vec(key)])
    triangles = stl_mesh.Mesh.from_file(str(MESHES / f"collision/link{i}_c.stl")).vectors
    points, idx = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    col = mesh(stage, path + "/Collision", points, idx.reshape(-1, 3))
    col.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("convexHull")


def robot(stage, arm_path=ARM, base_pos=(0.0, 0.0, 0.0), base_yaw_deg=0.0, pose_deg=POSE):
    src = MODEL.read_text(encoding="utf-8")
    macro = ET.fromstring(src).find("{http://www.ros.org/wiki/xacro}macro")
    props = {e.get("name"): e.get("value") for e in macro if e.tag.endswith("}property")}
    limits = {k: float(v) for k, v in re.findall(
        r"joint_(\d_\w+_limit):=\$\{(?:radians\()?(-?[\d.]+)", macro.get("params"))}
    joints = macro.findall("joint[@type='revolute']")
    assert len(joints) == len(pose_deg) == 6
    root = UsdGeom.Xform.Define(stage, arm_path).GetPrim()
    root.SetDocumentation("Techman TM20S nominal Xacro. Simulation-only display pose and drive gains.")
    UsdGeom.Scope.Define(stage, arm_path + "/Joints")
    pos = np.array(base_pos, dtype=float)
    rot = Rotation.from_euler("z", base_yaw_deg, degrees=True)
    fixed = UsdPhysics.FixedJoint.Define(stage, arm_path + "/Joints/base_fixed_joint")
    fixed.CreateBody1Rel().SetTargets([arm_path + "/link_0"])
    if np.any(pos != 0.0) or base_yaw_deg != 0.0:
        fixed.CreateLocalPos0Attr(vec(pos))
        fixed.CreateLocalRot0Attr(quat(rot))
    UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
    paint = {}
    link_poses = {}
    for i in range(7):
        path = arm_path + f"/link_{i}"
        if i:
            j = joints[i - 1]
            assert j.find("axis").get("xyz") == "0 0 1"
            assert j.find("child").get("link").endswith(f"link_{i}")
            origin = j.find("origin")
            offset = np.fromstring(origin.get("xyz"), sep=" ")
            frame = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
            angle = pose_deg[i - 1]
            pos = pos + rot.apply(offset)
            rot = rot * frame * Rotation.from_euler("z", angle, degrees=True)
            joint = UsdPhysics.RevoluteJoint.Define(stage, arm_path + f"/Joints/joint_{i}")
            joint.CreateBody0Rel().SetTargets([arm_path + f"/link_{i-1}"])
            joint.CreateBody1Rel().SetTargets([path])
            joint.CreateLocalPos0Attr(vec(offset))
            joint.CreateLocalRot0Attr(quat(frame))
            joint.CreateAxisAttr("Z")
            joint.CreateLowerLimitAttr(limits[f"{i}_lower_limit"])
            joint.CreateUpperLimitAttr(limits[f"{i}_upper_limit"])
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
            drive.CreateTypeAttr("force")
            drive.CreateTargetPositionAttr(angle)
            drive.CreateTargetVelocityAttr(0)
            drive.CreateMaxForceAttr(limits[f"{i}_effort_limit"])
            drive.CreateStiffnessAttr([1800, 2400, 1300, 350, 250, 150][i-1])
            drive.CreateDampingAttr([25, 35, 18, 3, 2, 1][i-1])
            prim = joint.GetPrim()
            prim.AddAppliedSchema("PhysxJointAPI")
            prim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float,
                                 custom=False).Set(limits[f"{i}_velocity_limit"])
        body = UsdGeom.Xform.Define(stage, path)
        body.AddTranslateOp().Set(Gf.Vec3d(*pos))
        body.AddOrientOp().Set(quat(rot))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.CreateMassAttr(float(props[f"mass_{i}"]))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
        if i:
            inertia = [float(props[f"i{a}{a}_{i}"].split("*")[0][2:]) *
                       float(props["unit_factor"]) for a in "xyz"]
        else:
            # Base cylinder in the source macro, mass 1 kg.
            inertia = [(3 * .06**2 + .05**2) / 12] * 2 + [.06**2 / 2]
        mass.CreateDiagonalInertiaAttr(vec(inertia))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1))
        geometry(stage, path, i, paint)
        link_poses[f"link_{i}"] = (pos.copy(), rot)
        print(f"link_{i} at {pos.round(5)} m")
    UsdGeom.Xform.Define(stage, arm_path + "/link_6/flange")
    return link_poses


def studio(stage):
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityMagnitudeAttr(9.81)
    floor = UsdGeom.Cube.Define(stage, "/World/Ground")
    floor.CreateSizeAttr(1)
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.04))
    floor.AddScaleOp().Set(Gf.Vec3f(100, 100, 0.08))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    bind(floor, material(stage, "Ground", (0.16, 0.20, 0.26), 0.65, 0.05))
    UsdGeom.Scope.Define(stage, "/World/Lights")
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Fill")
    dome.CreateIntensityAttr(560)
    dome.CreateColorAttr(Gf.Vec3f(.84, .91, 1))
    for name, loc, energy, size, color in [
        ("Key", (-1.35, -2.2, 2.5), 1650, 1.9, (1, .95, .9)),
        ("Front", (1.8, -1.8, 1.3), 900, 1.65, (.87, .94, 1)),
        ("Rim", (0.8, 1.4, 2.2), 1650, 1.3, (.8, .9, 1)),
    ]:
        lamp = UsdLux.RectLight.Define(stage, "/World/Lights/" + name)
        lamp.CreateIntensityAttr(energy)
        lamp.CreateWidthAttr(size)
        lamp.CreateHeightAttr(size)
        lamp.CreateColorAttr(vec(color))
        lamp.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*loc), Gf.Vec3d(*TARGET), Gf.Vec3d.ZAxis()).GetInverse())
    cam = UsdGeom.Camera.Define(stage, "/World/Overview")
    cam.CreateHorizontalApertureAttr(36)
    cam.CreateVerticalApertureAttr(20.25)
    cam.CreateFocalLengthAttr(51)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 200))
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(*EYE), Gf.Vec3d(*TARGET), Gf.Vec3d.ZAxis()).GetInverse())
    stage.GetRootLayer().customLayerData = {"cameraSettings": {
        "boundCamera": "/World/Overview",
        "Perspective": {"position": Gf.Vec3d(*EYE), "target": Gf.Vec3d(*TARGET)}}}


def main():
    OUTPUT.parent.mkdir(exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    stage.SetTimeCodesPerSecond(60)
    stage.SetFramesPerSecond(60)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(3600)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Looks")
    robot(stage)
    studio(stage)
    assert stage.GetRootLayer().Export(str(OUTPUT))
    check = Usd.Stage.Open(str(OUTPUT))
    assert sum(p.IsA(UsdPhysics.RevoluteJoint) for p in check.Traverse()) == 6
    assert sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in check.Traverse()) == 7
    assert len(check.GetUsedLayers()) == 2  # the file and the anonymous session
    print("Saved", OUTPUT)


if __name__ == "__main__":
    main()
