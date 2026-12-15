"""Build a self-contained, Z-up, SI-unit Isaac Sim formwork construction site stage
around the local Techman TM20S robot arm, following Isaac-Sim-Formwork-Simulation.md.

Supports multiple workcell layouts via `--layout`:
  - A (default): Unit A on -X side (pedestal 0.55 m), worker waiting on +X/+Y aisle
                 -> scenes/FormworkSite.usd
  - B          : Unit B on +X side (elevated pedestal 0.80 m), worker in oblique
                 -X/+Y left-flank waiting/approach stance
                 -> scenes/FormworkSite_LayoutB.usd

All placeholder assets are explicitly tagged PROXY in USD custom attributes and in the
companion JSON manifest.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

import build_tm20s as tm

ROOT = Path(__file__).resolve().parents[1]
ARM = "/World/TM20S"

# ---------------------------------------------------------------------------
# Shared Formwork & Tooling Constants (SI units, Z-up)
# ---------------------------------------------------------------------------
# Drive gains sized to hold the 3.5 kg gripper + 12 kg proxy panel within <= 1.5 deg
# while respecting manufacturer TM20S maxForce effort limits (459..34 N*m).
ARM_DRIVE_STIFFNESS = [6000.0, 9000.0, 6000.0, 2200.0, 1800.0, 1000.0]
ARM_DRIVE_DAMPING = [150.0, 220.0, 150.0, 55.0, 45.0, 25.0]

PANEL_WIDTH = 0.60       # m (local X)
PANEL_THICKNESS = 0.05   # m (local Y; +Y is outer/suction face, -Y faces rebar)
PANEL_HEIGHT = 1.20      # m (local Z)
PANEL_MASS_KG = 12.0     # kg (PROXY)
PANEL_COG_LOCAL = (0.0, 0.0, 0.0)

PANEL_CAGE_GAP = 0.035
PANEL_BOTTOM_Z = 0.020   # sits on bottom seating rail of independent restraint fixture
PANEL_FINAL_POS = (
    0.0,
    PANEL_CAGE_GAP + PANEL_THICKNESS / 2.0,
    PANEL_BOTTOM_Z + PANEL_HEIGHT / 2.0,
)
PANEL_FINAL_RPY_DEG = (0.0, 0.0, 0.0)

FIXING_POINTS_LOCAL = {
    "Fix_BL": (-0.24, PANEL_THICKNESS / 2.0, -0.42),
    "Fix_BR": (0.24, PANEL_THICKNESS / 2.0, -0.42),
    "Fix_TL": (-0.24, PANEL_THICKNESS / 2.0, 0.42),
    "Fix_TR": (0.24, PANEL_THICKNESS / 2.0, 0.42),
}
GRIP_POINT_ALIGN_LOCAL = (0.26, PANEL_THICKNESS / 2.0, 0.0)
SUCTION_CENTER_LOCAL = (0.0, PANEL_THICKNESS / 2.0, 0.0)

GRIPPER_MASS_KG = 3.5
GRIPPER_CUP_XY = [(-0.18, -0.24), (0.18, -0.24), (-0.18, 0.24), (0.18, 0.24)]
GRIPPER_TIP_Z = 0.175

ARM_LIDAR_PARENT = ARM + "/link_3"
ARM_LIDAR_LOCAL_POS = (0.26, -0.088, -0.058)
ARM_LIDAR_LOCAL_RPY_DEG = (-90.0, 0.0, 0.0)

WRIST_CAM_PARENT = ARM + "/link_6"
WRIST_CAM_LOCAL_POS = (0.0, -0.072, 0.025)
WRIST_CAM_LOCAL_RPY_DEG = (180.0, 0.0, 0.0)

WORKER_HEIGHT_M = 1.80

# ---------------------------------------------------------------------------
# Layout Presets (A = baseline left-side arm; B = elevated right-side arm + oblique worker)
# ---------------------------------------------------------------------------
LAYOUTS = {
    "A": {
        "label": "Layout A (Unit A -X stand 0.55 m, worker +X/+Y front-right waiting)",
        "output_usd": ROOT / "scenes/FormworkSite.usd",
        "output_manifest": ROOT / "scenes/FormworkSite_manifest.json",
        "active_unit": "A",
        "robot_a_base_pos": (-0.62, 0.85, 0.55),
        "robot_a_base_yaw_deg": 180.0,
        "robot_b_base_pos": (0.65, 0.85, 0.80),
        "robot_b_base_yaw_deg": 0.0,
        "robot_pose_deg": (11.0, 2.0, 98.0, -10.0, 90.0, -79.0),
        "stages_deg": {
            "Home": [11.0, 2.0, 98.0, -10.0, 90.0, -79.0],
            "I1_Pickup": [10.928, 27.579, 124.191, -61.770, 90.0, -79.072],
            "I2_LiftClear": [10.928, 4.070, 105.660, -19.730, 90.0, -79.072],
            "I2_ClearOut": [8.460, 21.830, 82.940, -14.770, 90.0, -81.540],
            "I2_SpinHoriz": [8.460, 21.830, 82.940, -14.770, 90.0, -171.540],
            "I2_HalfRotate": [10.150, 0.640, 102.870, -58.050, 82.840, -172.790],
            "I2_Rotate": [11.890, -0.640, 94.920, 85.720, -78.110, -180.0],
            "I2_Transport1": [-45.640, -32.900, 119.430, 93.470, -45.640, -180.0],
            "I2_Transport2": [-130.900, -10.340, 128.280, 62.060, -25.900, -180.0],
            "I3_PrePlaceApproach": [-187.067, 29.710, 111.710, 38.580, -7.067, -180.0],
            "I3_PrePlaceAligned": [-202.603, 35.920, 99.440, 44.640, -22.603, -180.0],
            "I3_Seat": [-202.603, 42.890, 100.920, 36.180, -22.603, -180.0],
            "I7_BackOff": [-187.067, 37.820, 113.290, 28.890, -7.067, -180.0],
        },
        "stage_sequences": {
            "Home (Above Pickup)": ["Home"],
            "I1 Pickup Touch": ["I1_Pickup"],
            "I2 Lift & Rotate": [
                "I2_LiftClear", "I2_ClearOut", "I2_SpinHoriz",
                "I2_HalfRotate", "I2_Rotate", "I2_Transport1", "I2_Transport2",
            ],
            "I3 Place Vertical": ["I3_PrePlaceApproach", "I3_PrePlaceAligned", "I3_Seat"],
            "I7 Retract Home": ["I7_BackOff", "I2_Transport1", "Home"],
        },
        "presets_deg": {
            "Home (Above Pickup)": [11.0, 2.0, 98.0, -10.0, 90.0, -79.0],
            "I1 Pickup Touch": [10.928, 27.579, 124.191, -61.770, 90.0, -79.072],
            "I2 Lift & Rotate": [-130.900, -10.340, 128.280, 62.060, -25.900, -180.0],
            "I3 Place Vertical": [-202.603, 42.890, 100.920, 36.180, -22.603, -180.0],
        },
        "pickup_table_xy": (-1.32, 0.90),
        "pickup_table_top_z": 0.45,
        "adjacent_panel_side": "left",  # -X side X in [-1.22, -0.32]
        "worker_foot_xy": (0.55, 2.20),
        "worker_yaw_deg": -90.0,
        "worker_posture": "waiting",
        "exclusion_rect": (-1.85, 0.45, 0.05, 1.65),
        "waiting_rect": (-0.35, 1.45, 1.75, 2.95),
        "corridor_rect": (-0.35, 1.15, 0.20, 1.75),
        "column_xy": (2.10, 0.30),
        "pallet_xy": (2.05, 2.10),
        "sun_azimuth_deg": 60.0,
        "sun_elevation_deg": 48.0,
        "overview_eye": (-2.65, 3.85, 2.55),
        "overview_target": (-0.15, 0.95, 0.72),
        "topdown_eye": (0.05, 1.25, 8.40),
        "topdown_target": (0.05, 1.24, 0.0),
        "closeup_eye": (1.35, 1.85, 1.25),
        "closeup_target": (-0.20, 0.20, 0.65),
    },
    "B": {
        "label": "Layout B (Unit B +X elevated stand 0.80 m, worker -X/+Y oblique approach)",
        "output_usd": ROOT / "scenes/FormworkSite_LayoutB.usd",
        "output_manifest": ROOT / "scenes/FormworkSite_LayoutB_manifest.json",
        "active_unit": "B",
        "robot_a_base_pos": (-0.62, 0.85, 0.55),
        "robot_a_base_yaw_deg": 180.0,
        "robot_b_base_pos": (0.65, 0.85, 0.80),
        "robot_b_base_yaw_deg": 0.0,
        "robot_pose_deg": (19.1, 6.3, 110.19, -26.49, 90.0, 109.1),
        "stages_deg": {
            "Home": [19.1, 6.3, 110.19, -26.49, 90.0, 109.1],
            "I1_Pickup": [19.100, 39.807, 125.048, -74.855, 90.0, 109.100],
            "I2_LiftClear": [19.100, 9.770, 114.800, -34.570, 90.0, 109.100],
            "I2_ClearOut": [14.820, 26.070, 91.530, -27.600, 90.0, 104.820],
            "I2_SpinHoriz": [14.820, 26.070, 91.530, -27.600, 90.0, 194.820],
            "I2_HalfRotate": [22.260, 5.100, 111.560, -69.450, 74.460, 196.140],
            "I2_Rotate": [25.920, 2.100, 104.190, 73.710, -64.080, 180.0],
            "I2_Transport1": [130.480, -28.060, 133.870, 74.190, -49.520, 180.0],
            "I2_Transport2": [184.590, 13.050, 139.710, 27.240, -100.410, 180.0],
            "I3_PrePlaceApproach": [216.856, 52.220, 108.780, 19.000, -143.144, 180.0],
            "I3_PrePlaceAligned": [228.240, 55.740, 96.670, 27.600, -131.760, 180.0],
            "I3_Seat": [228.240, 63.950, 93.880, 22.170, -131.760, 180.0],
            "I7_BackOff": [216.856, 61.300, 105.880, 12.820, -143.144, 180.0],
        },
        "stage_sequences": {
            "Home (Above Pickup)": ["Home"],
            "I1 Pickup Touch": ["I1_Pickup"],
            "I2 Lift & Rotate": [
                "I2_LiftClear", "I2_ClearOut", "I2_SpinHoriz",
                "I2_HalfRotate", "I2_Rotate", "I2_Transport1", "I2_Transport2",
            ],
            "I3 Place Vertical": ["I3_PrePlaceApproach", "I3_PrePlaceAligned", "I3_Seat"],
            "I7 Retract Home": ["I7_BackOff", "I2_Transport1", "Home"],
        },
        "presets_deg": {
            "Home (Above Pickup)": [19.1, 6.3, 110.19, -26.49, 90.0, 109.1],
            "I1 Pickup Touch": [19.100, 39.807, 125.048, -74.855, 90.0, 109.100],
            "I2 Lift & Rotate": [184.590, 13.050, 139.710, 27.240, -100.410, 180.0],
            "I3 Place Vertical": [228.240, 63.950, 93.880, 22.170, -131.760, 180.0],
        },
        "pickup_table_xy": (1.35, 0.90),
        "pickup_table_top_z": 0.58,
        "adjacent_panel_side": "right",  # +X side X in [+0.32, +1.22]
        "worker_foot_xy": (-0.75, 2.05),
        "worker_yaw_deg": -62.0,
        "worker_posture": "ready_approach",
        "exclusion_rect": (-0.45, 1.88, 0.05, 1.80),
        "waiting_rect": (-1.45, 0.25, 1.85, 2.95),
        "corridor_rect": (-1.25, 0.35, 0.20, 1.85),
        "column_xy": (-2.15, 0.30),
        "pallet_xy": (-2.05, 2.10),
        "sun_azimuth_deg": 120.0,
        "sun_elevation_deg": 48.0,
        "overview_eye": (2.75, 3.85, 2.60),
        "overview_target": (0.10, 0.95, 0.78),
        "topdown_eye": (-0.05, 1.25, 8.40),
        "topdown_target": (-0.05, 1.24, 0.0),
        "closeup_eye": (-1.15, 1.28, 1.08),
        "closeup_target": (0.15, 0.20, 0.65),
    },
}

# Backwards-compatible module constants (Layout A)
OUTPUT_USD = LAYOUTS["A"]["output_usd"]
OUTPUT_MANIFEST = LAYOUTS["A"]["output_manifest"]
ROBOT_A_BASE_POS = LAYOUTS["A"]["robot_a_base_pos"]
ROBOT_A_BASE_YAW_DEG = LAYOUTS["A"]["robot_a_base_yaw_deg"]
ROBOT_A_POSE_DEG = LAYOUTS["A"]["robot_pose_deg"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def vec3f(v):
    return Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))


def vec3d(v):
    return Gf.Vec3d(float(v[0]), float(v[1]), float(v[2]))


def quatf_from_rot(r: Rotation):
    x, y, z, w = r.as_quat()
    return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))


def rpy_to_rot(rpy_deg) -> Rotation:
    return Rotation.from_euler("xyz", rpy_deg, degrees=True)


def set_provenance(prim, source: str, note: str = ""):
    prim.CreateAttribute("safety:provenance", Sdf.ValueTypeNames.String, custom=True).Set(source)
    prim.CreateAttribute("proxy:isPlaceholder", Sdf.ValueTypeNames.Bool, custom=True).Set(source == "PROXY")
    if note:
        prim.SetDocumentation(note)


def make_material(stage, name: str, rgb, roughness: float = 0.6, metallic: float = 0.0, opacity: float = 1.0):
    path = "/World/Looks/" + name
    existing = stage.GetPrimAtPath(path)
    if existing.IsValid():
        return UsdShade.Material(existing)
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, m.GetPath().AppendChild("Surface"))
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(vec3f(rgb))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if opacity < 1.0:
        s.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def add_box(stage, path: str, center, size, mat, collide: bool = True, rpy_deg=(0.0, 0.0, 0.0)):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(vec3d(center))
    if any(abs(a) > 1e-6 for a in rpy_deg):
        cube.AddOrientOp().Set(quatf_from_rot(rpy_to_rot(rpy_deg)))
    cube.AddScaleOp().Set(vec3f(size))
    tm.bind(cube, mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def add_cylinder(stage, path: str, center, radius: float, height: float, axis: str, mat,
                 collide: bool = True, rpy_deg=(0.0, 0.0, 0.0)):
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    cyl.CreateAxisAttr(axis)
    cyl.AddTranslateOp().Set(vec3d(center))
    if any(abs(a) > 1e-6 for a in rpy_deg):
        cyl.AddOrientOp().Set(quatf_from_rot(rpy_to_rot(rpy_deg)))
    tm.bind(cyl, mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    return cyl


def add_capsule(stage, path: str, center, radius: float, height: float, axis: str, mat,
                collide: bool = True, rpy_deg=(0.0, 0.0, 0.0)):
    cap = UsdGeom.Capsule.Define(stage, path)
    cap.CreateRadiusAttr(float(radius))
    cap.CreateHeightAttr(float(height))
    cap.CreateAxisAttr(axis)
    cap.AddTranslateOp().Set(vec3d(center))
    if any(abs(a) > 1e-6 for a in rpy_deg):
        cap.AddOrientOp().Set(quatf_from_rot(rpy_to_rot(rpy_deg)))
    tm.bind(cap, mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
    return cap


def add_sphere(stage, path: str, center, radius: float, mat, collide: bool = True):
    sph = UsdGeom.Sphere.Define(stage, path)
    sph.CreateRadiusAttr(float(radius))
    sph.AddTranslateOp().Set(vec3d(center))
    tm.bind(sph, mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(sph.GetPrim())
    return sph


def add_xform(stage, path: str, pos, rpy_deg=(0.0, 0.0, 0.0)):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(vec3d(pos))
    if any(abs(a) > 1e-6 for a in rpy_deg):
        xf.AddOrientOp().Set(quatf_from_rot(rpy_to_rot(rpy_deg)))
    return xf


def box_inertia(mass_kg: float, size_xyz):
    sx, sy, sz = size_xyz
    return (
        mass_kg * (sy**2 + sz**2) / 12.0,
        mass_kg * (sx**2 + sz**2) / 12.0,
        mass_kg * (sx**2 + sy**2) / 12.0,
    )


def create_materials(stage):
    return {
        "concrete": make_material(stage, "ConcreteSlab", (0.33, 0.34, 0.33), 0.90, 0.02),
        "concrete_col": make_material(stage, "ConcreteColumn", (0.42, 0.43, 0.41), 0.86, 0.02),
        "steel_dark": make_material(stage, "SteelDark", (0.14, 0.16, 0.18), 0.45, 0.78),
        "steel_frame": make_material(stage, "SteelFrame", (0.24, 0.28, 0.32), 0.40, 0.72),
        "rebar": make_material(stage, "RebarSteel", (0.20, 0.17, 0.15), 0.62, 0.72),
        "plywood": make_material(stage, "FormworkPlywood", (0.44, 0.26, 0.12), 0.58, 0.04),
        "plywood_old": make_material(stage, "ExistingFormworkPlywood", (0.34, 0.22, 0.11), 0.68, 0.03),
        "aluminum": make_material(stage, "AluminumRail", (0.68, 0.70, 0.72), 0.28, 0.85),
        "safety_yellow": make_material(stage, "SafetyYellow", (0.86, 0.66, 0.04), 0.40, 0.10),
        "safety_orange": make_material(stage, "SafetyOrange", (0.88, 0.28, 0.04), 0.42, 0.08),
        "safety_green": make_material(stage, "SafetyGreen", (0.10, 0.58, 0.22), 0.44, 0.05),
        "safety_red": make_material(stage, "SafetyRed", (0.78, 0.10, 0.08), 0.40, 0.08),
        "safety_blue": make_material(stage, "SafetyBlue", (0.10, 0.36, 0.76), 0.40, 0.08),
        "rubber": make_material(stage, "VacuumRubber", (0.10, 0.10, 0.11), 0.78, 0.04),
        "cup_orange": make_material(stage, "VacuumCupOrange", (0.84, 0.36, 0.06), 0.62, 0.05),
        "sensor_body": make_material(stage, "SensorHousing", (0.12, 0.14, 0.17), 0.30, 0.55),
        "sensor_lens": make_material(stage, "SensorLens", (0.04, 0.08, 0.16), 0.08, 0.20),
        "worker_vest": make_material(stage, "WorkerHiVisVest", (0.76, 0.88, 0.06), 0.58, 0.02),
        "worker_shirt": make_material(stage, "WorkerShirt", (0.18, 0.26, 0.38), 0.78, 0.02),
        "worker_pants": make_material(stage, "WorkerPants", (0.12, 0.15, 0.24), 0.82, 0.02),
        "worker_skin": make_material(stage, "WorkerSkin", (0.70, 0.52, 0.40), 0.68, 0.0),
        "worker_boot": make_material(stage, "WorkerBoot", (0.14, 0.10, 0.08), 0.72, 0.05),
        "worker_glove": make_material(stage, "WorkerGlove", (0.18, 0.20, 0.22), 0.70, 0.05),
        "tool_body": make_material(stage, "ToolBody", (0.06, 0.40, 0.52), 0.35, 0.25),
        "ghost_guide": make_material(stage, "FinalPoseGuide", (0.12, 0.68, 0.86), 0.20, 0.0, opacity=0.22),
        "tool_env": make_material(stage, "ToolWorkingEnvelope", (0.90, 0.48, 0.08), 0.25, 0.0, opacity=0.18),
    }


def active_base(cfg):
    if cfg["active_unit"] == "A":
        return cfg["robot_a_base_pos"], cfg["robot_a_base_yaw_deg"]
    return cfg["robot_b_base_pos"], cfg["robot_b_base_yaw_deg"]


def panel_initial_pose(cfg):
    tx, ty = cfg["pickup_table_xy"]
    tz = cfg["pickup_table_top_z"]
    return (tx, ty, tz + PANEL_THICKNESS / 2.0 + 0.002), (90.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Scene Builders
# ---------------------------------------------------------------------------

def build_lighting_and_cameras(stage, cfg):
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityMagnitudeAttr(9.81)
    UsdGeom.Scope.Define(stage, "/World/Lights")

    az_deg = cfg["sun_azimuth_deg"]
    el_deg = cfg["sun_elevation_deg"]
    az, el = math.radians(az_deg), math.radians(el_deg)
    sun_dir = np.array([
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    ])
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(1900.0)
    sun.CreateAngleAttr(0.53)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.88))
    sun.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(vec3d(sun_dir * 10.0), Gf.Vec3d(0.0, 0.0, 0.0), Gf.Vec3d.ZAxis()).GetInverse()
    )
    sun_prim = sun.GetPrim()
    sun_prim.CreateAttribute("site:sunAzimuthDeg", Sdf.ValueTypeNames.Float, custom=True).Set(az_deg)
    sun_prim.CreateAttribute("site:sunElevationDeg", Sdf.ValueTypeNames.Float, custom=True).Set(el_deg)
    set_provenance(sun_prim, "PROXY", "Sunny construction site baseline sun light.")

    sky = UsdLux.DomeLight.Define(stage, "/World/Lights/Sky")
    sky.CreateIntensityAttr(420.0)
    sky.CreateColorAttr(Gf.Vec3f(0.70, 0.84, 1.0))

    UsdGeom.Scope.Define(stage, "/World/Cameras")

    def add_camera(path: str, eye, target, focal_mm: float = 32.0):
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateVerticalApertureAttr(20.25)
        cam.CreateFocalLengthAttr(focal_mm)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(vec3d(eye), vec3d(target), Gf.Vec3d.ZAxis()).GetInverse()
        )
        return cam

    add_camera("/World/Cameras/Overview", cfg["overview_eye"], cfg["overview_target"], focal_mm=30.0)
    add_camera("/World/Cameras/TopDown", cfg["topdown_eye"], cfg["topdown_target"], focal_mm=34.0)
    add_camera("/World/Cameras/FixingZoneCloseUp", cfg["closeup_eye"], cfg["closeup_target"], focal_mm=38.0)

    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {
            "boundCamera": "/World/Cameras/Overview",
            "Perspective": {"position": vec3d(cfg["overview_eye"]), "target": vec3d(cfg["overview_target"])},
        },
        "studyMetadata": {
            "study": "Isaac Sim robot-assisted formwork placement",
            "layout": cfg["label"],
            "provenance": "PROXY",
            "sunAzimuthDeg": az_deg,
            "sunElevationDeg": el_deg,
            "units": "SI (m, kg, s, N, N*m), Z-up",
        },
    }


def build_reference_frames(stage, mats, cfg):
    ref_root = UsdGeom.Scope.Define(stage, "/World/ReferenceFrames").GetPrim()
    set_provenance(ref_root, "PROXY", "Recorded coordinate frames for bases, panel poses, and fixing locations.")

    UsdGeom.Xform.Define(stage, "/World/ReferenceFrames/OriginTriad")
    add_box(stage, "/World/ReferenceFrames/OriginTriad/Axis_PlusX", (0.30, 0.0, 0.004), (0.60, 0.025, 0.006),
            mats["safety_red"], collide=False)
    add_box(stage, "/World/ReferenceFrames/OriginTriad/Axis_PlusY", (0.0, 0.30, 0.004), (0.025, 0.60, 0.006),
            mats["safety_green"], collide=False)
    add_box(stage, "/World/ReferenceFrames/OriginTriad/Axis_PlusZ", (0.0, 0.0, 0.12), (0.02, 0.02, 0.24),
            mats["safety_blue"], collide=False)

    add_xform(stage, "/World/ReferenceFrames/RobotBase_A", cfg["robot_a_base_pos"], (0.0, 0.0, cfg["robot_a_base_yaw_deg"]))
    add_xform(stage, "/World/ReferenceFrames/RobotBase_B", cfg["robot_b_base_pos"], (0.0, 0.0, cfg["robot_b_base_yaw_deg"]))

    init_pos, init_rpy = panel_initial_pose(cfg)
    add_xform(stage, "/World/ReferenceFrames/PanelInitialPose", init_pos, init_rpy)
    add_xform(stage, "/World/ReferenceFrames/PanelFinalPose", PANEL_FINAL_POS, PANEL_FINAL_RPY_DEG)

    UsdGeom.Scope.Define(stage, "/World/ReferenceFrames/FixingPoints")
    final_rot = rpy_to_rot(PANEL_FINAL_RPY_DEG)
    fixing_world = {}
    for name, local_pt in FIXING_POINTS_LOCAL.items():
        wpt = np.array(PANEL_FINAL_POS) + final_rot.apply(local_pt)
        add_xform(stage, f"/World/ReferenceFrames/FixingPoints/{name}", wpt)
        fixing_world[name] = [round(float(x), 4) for x in wpt]
    return fixing_world


def build_site_ground_and_markings(stage, mats, cfg):
    UsdGeom.Scope.Define(stage, "/World/Site")
    add_box(stage, "/World/Site/Ground", (0.0, 0.8, -0.10), (30.0, 30.0, 0.20), mats["concrete"], collide=True)
    UsdGeom.Xform.Define(stage, "/World/Site/FloorMarkings")

    def add_rect_outline(prefix: str, rect, mat, width: float = 0.045):
        x_min, x_max, y_min, y_max = rect
        z = 0.002
        cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
        lx, ly = x_max - x_min, y_max - y_min
        add_box(stage, f"{prefix}_South", (cx, y_min, z), (lx + width, width, 0.003), mat, collide=False)
        add_box(stage, f"{prefix}_North", (cx, y_max, z), (lx + width, width, 0.003), mat, collide=False)
        add_box(stage, f"{prefix}_West", (x_min, cy, z), (width, ly, 0.003), mat, collide=False)
        add_box(stage, f"{prefix}_East", (x_max, cy, z), (width, ly, 0.003), mat, collide=False)

    add_rect_outline("/World/Site/FloorMarkings/RobotExclusionZone", cfg["exclusion_rect"], mats["safety_yellow"])
    add_rect_outline("/World/Site/FloorMarkings/WorkerWaitingZone", cfg["waiting_rect"], mats["safety_green"])
    add_rect_outline("/World/Site/FloorMarkings/ApproachCorridor", cfg["corridor_rect"], mats["safety_blue"], width=0.03)


def build_robot_pedestal_and_pickup_table(stage, mats, cfg):
    (bx, by, bz), _ = active_base(cfg)
    ped = UsdGeom.Xform.Define(stage, "/World/Site/RobotPedestal").GetPrim()
    set_provenance(ped, "PROXY", f"Fixed bolted steel robot mounting pedestal for Unit {cfg['active_unit']} (height {bz:.2f} m).")
    add_box(stage, "/World/Site/RobotPedestal/BasePlate", (bx, by, 0.015), (0.44, 0.44, 0.03), mats["steel_dark"])
    col_h = bz - 0.06
    add_box(stage, "/World/Site/RobotPedestal/Column", (bx, by, 0.03 + col_h / 2.0), (0.22, 0.22, col_h), mats["safety_yellow"])
    add_box(stage, "/World/Site/RobotPedestal/TopFlange", (bx, by, bz - 0.015), (0.26, 0.26, 0.03), mats["steel_dark"])

    tx, ty = cfg["pickup_table_xy"]
    sz = cfg["pickup_table_top_z"]
    sx, sy = 0.76, 1.32
    tbl = UsdGeom.Xform.Define(stage, "/World/Site/PickupTable").GetPrim()
    set_provenance(tbl, "PROXY", "Horizontal staging rack for formwork panel pickup (I1).")
    top_t = 0.04
    add_box(stage, "/World/Site/PickupTable/TopDeck", (tx, ty, sz - top_t / 2.0), (sx, sy, top_t), mats["steel_frame"])
    leg_h = sz - top_t
    for i, (dx, dy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
        lx = tx + dx * (sx / 2.0 - 0.05)
        ly = ty + dy * (sy / 2.0 - 0.05)
        add_box(stage, f"/World/Site/PickupTable/Leg_{i}", (lx, ly, leg_h / 2.0), (0.06, 0.06, leg_h), mats["steel_dark"])


def build_rebar_cage_and_existing_formwork(stage, mats, cfg):
    cage_root = UsdGeom.Xform.Define(stage, "/World/Site/RebarCage").GetPrim()
    set_provenance(
        cage_root,
        "PROXY",
        "Wall rebar cage; front bar outer surface lies on Y=0.0. Do not assume cage supports panel.",
    )

    bar_r = 0.010
    cage_x_min, cage_x_max = -1.20, 1.20
    cage_z_max = 2.20
    front_y = -bar_r
    back_y = -0.350

    xs = np.linspace(cage_x_min, cage_x_max, 17)
    for idx, x in enumerate(xs):
        add_cylinder(stage, f"/World/Site/RebarCage/VertFront_{idx:02d}",
                     (float(x), front_y, cage_z_max / 2.0), bar_r, cage_z_max, "Z", mats["rebar"], collide=True)
        add_cylinder(stage, f"/World/Site/RebarCage/VertBack_{idx:02d}",
                     (float(x), back_y, cage_z_max / 2.0), bar_r, cage_z_max, "Z", mats["rebar"], collide=True)

    zs = np.arange(0.15, cage_z_max, 0.20)
    span_x = cage_x_max - cage_x_min + 0.04
    for idx, z in enumerate(zs):
        add_cylinder(stage, f"/World/Site/RebarCage/HorizFront_{idx:02d}",
                     (0.0, front_y - 0.018, float(z)), 0.008, span_x, "X", mats["rebar"], collide=True)
        add_cylinder(stage, f"/World/Site/RebarCage/HorizBack_{idx:02d}",
                     (0.0, back_y + 0.018, float(z)), 0.008, span_x, "X", mats["rebar"], collide=True)

    tie_len = abs(front_y - back_y)
    tie_y = 0.5 * (front_y + back_y)
    for ix, x in enumerate(xs[::2]):
        for iz, z in enumerate(zs[::2]):
            add_cylinder(stage, f"/World/Site/RebarCage/CrossTie_{ix:02d}_{iz:02d}",
                         (float(x), tie_y, float(z)), 0.006, tie_len, "Y", mats["rebar"], collide=False)

    add_box(stage, "/World/Site/RebarCage/MarkedEnd_PlusX", (cage_x_max + 0.03, -0.18, 1.35),
            (0.04, 0.26, 0.30), mats["safety_orange"], collide=False)

    ex_root = UsdGeom.Xform.Define(stage, "/World/Site/ExistingFormwork").GetPrim()
    set_provenance(ex_root, "PROXY", "Back formwork wall and adjacent installed formwork creating realistic edge clearances.")
    add_box(stage, "/World/Site/ExistingFormwork/BackWall", (0.0, -0.43, 0.90),
            (2.60, 0.06, 1.80), mats["plywood_old"], collide=True)

    if cfg["adjacent_panel_side"] == "left":
        p_x_min, p_x_max = -1.22, -0.32
        edge_x = p_x_max - 0.015
        panel_name = "LeftPanel"
    else:
        p_x_min, p_x_max = 0.32, 1.22
        edge_x = p_x_min + 0.015
        panel_name = "RightPanel"

    p_cx = 0.5 * (p_x_min + p_x_max)
    p_w = p_x_max - p_x_min
    p_y = PANEL_FINAL_POS[1]
    p_h = PANEL_HEIGHT + PANEL_BOTTOM_Z
    add_box(stage, f"/World/Site/ExistingFormwork/{panel_name}_Face", (p_cx, p_y, p_h / 2.0),
            (p_w, PANEL_THICKNESS, p_h), mats["plywood_old"], collide=True)
    add_box(stage, f"/World/Site/ExistingFormwork/{panel_name}_EdgeFrame", (edge_x, p_y + 0.005, p_h / 2.0),
            (0.03, PANEL_THICKNESS + 0.01, p_h), mats["aluminum"], collide=False)


def build_restraint_fixture(stage, mats, cfg):
    fix_root = UsdGeom.Xform.Define(stage, "/World/Site/RestraintFixture").GetPrim()
    set_provenance(
        fix_root,
        "PROXY",
        "Independent fall/slide/tip restraint fixture for final panel bay. Does not rely on rebar cage.",
    )
    fix_root.CreateAttribute("safety:restraintEngaged", Sdf.ValueTypeNames.Bool, custom=True).Set(False)
    fix_root.CreateAttribute("safety:loadSupported", Sdf.ValueTypeNames.Bool, custom=True).Set(False)
    fix_root.CreateAttribute("safety:latchesCommandedClosed", Sdf.ValueTypeNames.Bool, custom=True).Set(False)
    fix_root.CreateAttribute("safety:maxTipMomentNm", Sdf.ValueTypeNames.Float, custom=True).Set(250.0)
    fix_root.CreateAttribute("safety:maxVerticalLoadN", Sdf.ValueTypeNames.Float, custom=True).Set(500.0)

    py = PANEL_FINAL_POS[1]
    p_front_y = py + PANEL_THICKNESS / 2.0  # 0.085 m
    post_h = 1.15

    # Bottom seating rail (top surface strictly at Z = PANEL_BOTTOM_Z = 0.020 m)
    add_box(stage, "/World/Site/RestraintFixture/BottomSeatingRail",
            (0.0, py - 0.0025, PANEL_BOTTOM_Z / 2.0), (PANEL_WIDTH + 0.06, PANEL_THICKNESS + 0.025, PANEL_BOTTOM_Z),
            mats["steel_dark"], collide=True)
    # Front kick-stop lip (5 mm clear in front of panel front Y = 0.085; Z = 0..0.068 m)
    add_box(stage, "/World/Site/RestraintFixture/FrontKickLip",
            (0.0, p_front_y + 0.021, 0.034), (PANEL_WIDTH + 0.08, 0.032, 0.068),
            mats["safety_yellow"], collide=True)

    # Independent rear tip-stops (Y in [0.014, 0.030]: 5 mm behind panel back, 14 mm clear of rebar!)
    add_box(stage, "/World/Site/RestraintFixture/RearStopBar_Lower",
            (0.0, 0.022, 0.050), (PANEL_WIDTH + 0.04, 0.016, 0.060), mats["steel_dark"], collide=True)
    add_box(stage, "/World/Site/RestraintFixture/RearStopBar_Upper",
            (0.0, 0.022, 0.970), (PANEL_WIDTH + 0.04, 0.016, 0.060), mats["steel_dark"], collide=True)

    # Side guide posts clear of panel footprint (|X| <= 0.300 m)
    open_sign = +1.0 if cfg["adjacent_panel_side"] == "left" else -1.0
    ox = open_sign * 0.340  # inner face at |X| = 0.318 (18 mm lateral clearance)
    ax = -open_sign * 0.326  # inner face at |X| = 0.312 (12 mm lateral clearance)

    add_box(stage, "/World/Site/RestraintFixture/OpenSideGuidePost",
            (ox, 0.055, post_h / 2.0), (0.044, 0.082, post_h), mats["steel_frame"], collide=True)
    # Base plate shifted outward (|X| in [0.325, 0.465]) and below seating rail (Z <= 0.018 m): ZERO panel overlap!
    add_box(stage, "/World/Site/RestraintFixture/OpenSidePostBase",
            (open_sign * 0.395, 0.1125, 0.009), (0.140, 0.215, 0.018), mats["steel_dark"], collide=True)

    add_box(stage, "/World/Site/RestraintFixture/AdjacentGuideBracket",
            (ax, p_front_y + 0.019, post_h / 2.0), (0.028, 0.032, post_h), mats["steel_frame"], collide=True)

    # Kinematic actuatable TipCatch latches: start OPEN (|X| clear of bay), slide inward to ENGAGED across Y in [0.090, 0.116]
    def make_tip_catch(name: str, open_pos, engaged_pos):
        xf = add_xform(stage, f"/World/Site/RestraintFixture/{name}", open_pos)
        prim = xf.GetPrim()
        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
        rb.CreateKinematicEnabledAttr(True)
        prim.CreateAttribute("restraint:openPos", Sdf.ValueTypeNames.Float3, custom=True).Set(vec3f(open_pos))
        prim.CreateAttribute("restraint:engagedPos", Sdf.ValueTypeNames.Float3, custom=True).Set(vec3f(engaged_pos))
        add_box(stage, f"/World/Site/RestraintFixture/{name}/Arm",
                (0.0, 0.0, 0.0), (0.110, 0.026, 0.045), mats["safety_orange"], collide=True)

    make_tip_catch(
        "TipCatch_OpenSide",
        open_pos=(open_sign * 0.390, p_front_y + 0.018, 0.980),
        engaged_pos=(open_sign * 0.285, p_front_y + 0.018, 0.980),
    )
    make_tip_catch(
        "TipCatch_AdjacentSide",
        open_pos=(-open_sign * 0.380, p_front_y + 0.018, 0.980),
        engaged_pos=(-open_sign * 0.285, p_front_y + 0.018, 0.980),
    )

    add_cylinder(stage, "/World/Site/RestraintFixture/StatusBeacon",
                 (ox, 0.055, post_h + 0.045), 0.03, 0.09, "Z", mats["safety_red"], collide=False)


def build_site_obstructions(stage, mats, cfg):
    obs_root = UsdGeom.Xform.Define(stage, "/World/Site/Obstructions").GetPrim()
    set_provenance(obs_root, "PROXY", "Site access boundaries, column, and material stack representing trapping/occlusion hazards.")

    rail_y = 3.25
    add_box(stage, "/World/Site/Obstructions/RearGuardrail_Top", (0.0, rail_y, 1.05), (4.60, 0.045, 0.045), mats["safety_yellow"])
    add_box(stage, "/World/Site/Obstructions/RearGuardrail_Mid", (0.0, rail_y, 0.55), (4.60, 0.04, 0.04), mats["safety_yellow"])
    add_box(stage, "/World/Site/Obstructions/RearGuardrail_Toe", (0.0, rail_y, 0.08), (4.60, 0.03, 0.16), mats["steel_dark"])
    for idx, px in enumerate([-2.25, -0.75, 0.75, 2.25]):
        add_box(stage, f"/World/Site/Obstructions/RearGuardrail_Post_{idx}",
                (px, rail_y, 0.55), (0.05, 0.05, 1.10), mats["steel_dark"])

    cx, cy = cfg["column_xy"]
    add_box(stage, "/World/Site/Obstructions/SiteColumn", (cx, cy, 1.40),
            (0.45, 0.45, 2.80), mats["concrete_col"])

    px, py = cfg["pallet_xy"]
    add_box(stage, "/World/Site/Obstructions/MaterialPallet_Base", (px, py, 0.07),
            (0.85, 1.25, 0.14), mats["steel_dark"])
    for k in range(5):
        add_box(stage, f"/World/Site/Obstructions/SparePanel_{k}", (px, py, 0.14 + 0.025 + k * 0.055),
                (0.60, 1.20, 0.05), mats["plywood_old"])


def build_formwork_panel(stage, mats, cfg):
    UsdGeom.Scope.Define(stage, "/World/Workpiece")
    init_pos, init_rpy = panel_initial_pose(cfg)

    panel = UsdGeom.Xform.Define(stage, "/World/Workpiece/FormworkPanel")
    panel.AddTranslateOp().Set(vec3d(init_pos))
    panel.AddOrientOp().Set(quatf_from_rot(rpy_to_rot(init_rpy)))
    p_prim = panel.GetPrim()
    set_provenance(p_prim, "PROXY", "Dynamic rigid-body formwork panel (0.60 x 0.05 x 1.20 m, 12.0 kg).")

    UsdPhysics.RigidBodyAPI.Apply(p_prim)
    p_prim.AddAppliedSchema("PhysxContactReportAPI")
    p_prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
    mass_api = UsdPhysics.MassAPI.Apply(p_prim)
    mass_api.CreateMassAttr(PANEL_MASS_KG)
    mass_api.CreateCenterOfMassAttr(vec3f(PANEL_COG_LOCAL))
    mass_api.CreateDiagonalInertiaAttr(vec3f(box_inertia(PANEL_MASS_KG, (PANEL_WIDTH, PANEL_THICKNESS, PANEL_HEIGHT))))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf(1.0))

    col = add_box(stage, "/World/Workpiece/FormworkPanel/Collision", (0.0, 0.0, 0.0),
                  (PANEL_WIDTH, PANEL_THICKNESS, PANEL_HEIGHT), mats["plywood"], collide=True)
    col.CreateVisibilityAttr("invisible")

    add_box(stage, "/World/Workpiece/FormworkPanel/Visual_Core", (0.0, 0.0, 0.0),
            (PANEL_WIDTH - 0.04, PANEL_THICKNESS - 0.004, PANEL_HEIGHT - 0.04), mats["plywood"], collide=False)
    frame_t = 0.024
    add_box(stage, "/World/Workpiece/FormworkPanel/Frame_Left", (-(PANEL_WIDTH - frame_t) / 2.0, 0.0, 0.0),
            (frame_t, PANEL_THICKNESS, PANEL_HEIGHT), mats["aluminum"], collide=False)
    add_box(stage, "/World/Workpiece/FormworkPanel/Frame_Right", ((PANEL_WIDTH - frame_t) / 2.0, 0.0, 0.0),
            (frame_t, PANEL_THICKNESS, PANEL_HEIGHT), mats["aluminum"], collide=False)
    add_box(stage, "/World/Workpiece/FormworkPanel/Frame_Top", (0.0, 0.0, (PANEL_HEIGHT - frame_t) / 2.0),
            (PANEL_WIDTH, PANEL_THICKNESS, frame_t), mats["aluminum"], collide=False)
    add_box(stage, "/World/Workpiece/FormworkPanel/Frame_Bottom", (0.0, 0.0, -(PANEL_HEIGHT - frame_t) / 2.0),
            (PANEL_WIDTH, PANEL_THICKNESS, frame_t), mats["aluminum"], collide=False)
    for idx, rz in enumerate([-0.30, 0.0, 0.30]):
        add_box(stage, f"/World/Workpiece/FormworkPanel/Rib_{idx}", (0.0, PANEL_THICKNESS / 2.0 - 0.003, rz),
                (PANEL_WIDTH - 0.05, 0.008, 0.025), mats["aluminum"], collide=False)

    UsdGeom.Scope.Define(stage, "/World/Workpiece/FormworkPanel/FixingPoints")
    for name, pt in FIXING_POINTS_LOCAL.items():
        add_cylinder(stage, f"/World/Workpiece/FormworkPanel/FixingPoints/{name}",
                     (pt[0], pt[1] + 0.003, pt[2]), 0.018, 0.006, "Y", mats["safety_red"], collide=False)

    add_box(stage, "/World/Workpiece/FormworkPanel/GripPoint_Align",
            (GRIP_POINT_ALIGN_LOCAL[0], GRIP_POINT_ALIGN_LOCAL[1] + 0.004, GRIP_POINT_ALIGN_LOCAL[2]),
            (0.035, 0.008, 0.14), mats["safety_blue"], collide=False)
    add_cylinder(stage, "/World/Workpiece/FormworkPanel/SuctionZoneCenter",
                 (SUCTION_CENTER_LOCAL[0], SUCTION_CENTER_LOCAL[1] + 0.002, SUCTION_CENTER_LOCAL[2]),
                 0.045, 0.004, "Y", mats["safety_yellow"], collide=False)

    add_box(stage, "/World/Workpiece/FinalPoseGuide", PANEL_FINAL_POS,
            (PANEL_WIDTH, PANEL_THICKNESS, PANEL_HEIGHT), mats["ghost_guide"], collide=False,
            rpy_deg=PANEL_FINAL_RPY_DEG)


def build_robot_with_tooling_and_sensors(stage, mats, cfg):
    bpos, byaw = active_base(cfg)
    link_poses = tm.robot(
        stage,
        arm_path=ARM,
        base_pos=bpos,
        base_yaw_deg=byaw,
        pose_deg=cfg["robot_pose_deg"],
    )

    for i in range(1, 7):
        jprim = stage.GetPrimAtPath(f"{ARM}/Joints/joint_{i}")
        drive = UsdPhysics.DriveAPI.Get(jprim, "angular")
        drive.GetStiffnessAttr().Set(ARM_DRIVE_STIFFNESS[i - 1])
        drive.GetDampingAttr().Set(ARM_DRIVE_DAMPING[i - 1])
    for i in range(7):
        lprim = stage.GetPrimAtPath(f"{ARM}/link_{i}")
        lprim.AddAppliedSchema("PhysxContactReportAPI")
        lprim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)

    arm_prim = stage.GetPrimAtPath(ARM)
    set_provenance(arm_prim, "manufacturer", f"Techman TM20S Unit {cfg['active_unit']} nominal Xacro with proxy drive gains.")

    l6_pos, l6_rot = link_poses["link_6"]
    grip_path = ARM + "/vacuum_gripper"
    grip = UsdGeom.Xform.Define(stage, grip_path)
    grip.AddTranslateOp().Set(vec3d(l6_pos))
    grip.AddOrientOp().Set(quatf_from_rot(l6_rot))
    g_prim = grip.GetPrim()
    set_provenance(g_prim, "PROXY", "4-cup vacuum gripper tooling mounted on link_6 flange (3.5 kg).")
    g_prim.CreateAttribute("vacuum:cupCount", Sdf.ValueTypeNames.Int, custom=True).Set(len(GRIPPER_CUP_XY))
    g_prim.CreateAttribute("vacuum:nominalPullOffN", Sdf.ValueTypeNames.Float, custom=True).Set(600.0)
    g_prim.CreateAttribute("vacuum:nominalShearN", Sdf.ValueTypeNames.Float, custom=True).Set(300.0)
    g_prim.CreateAttribute("vacuum:nominalMomentNm", Sdf.ValueTypeNames.Float, custom=True).Set(90.0)
    g_prim.CreateAttribute("vacuum:nominalPressureKPa", Sdf.ValueTypeNames.Float, custom=True).Set(-65.0)
    g_prim.CreateAttribute("safety:vacuumAttached", Sdf.ValueTypeNames.Bool, custom=True).Set(False)

    UsdPhysics.RigidBodyAPI.Apply(g_prim)
    g_prim.AddAppliedSchema("PhysxContactReportAPI")
    g_prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
    g_mass = UsdPhysics.MassAPI.Apply(g_prim)
    g_mass.CreateMassAttr(GRIPPER_MASS_KG)
    g_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.095))
    g_mass.CreateDiagonalInertiaAttr(vec3f(box_inertia(GRIPPER_MASS_KG, (0.42, 0.56, 0.16))))
    g_mass.CreatePrincipalAxesAttr(Gf.Quatf(1.0))

    fj = UsdPhysics.FixedJoint.Define(stage, ARM + "/Joints/flange_fixed_joint")
    fj.CreateBody0Rel().SetTargets([ARM + "/link_6"])
    fj.CreateBody1Rel().SetTargets([grip_path])
    fj.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    fj.CreateLocalRot0Attr(Gf.Quatf(1.0))
    fj.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    fj.CreateLocalRot1Attr(Gf.Quatf(1.0))

    add_cylinder(stage, grip_path + "/FlangeRiser", (0.0, 0.0, 0.032), 0.041, 0.064, "Z", mats["steel_dark"], collide=True)
    add_box(stage, grip_path + "/VacuumManifold", (0.0, 0.0, 0.082), (0.11, 0.11, 0.040), mats["safety_blue"], collide=True)
    add_box(stage, grip_path + "/CenterSpine", (0.0, 0.0, 0.108), (0.04, 0.54, 0.028), mats["aluminum"], collide=True)
    add_box(stage, grip_path + "/CrossBar_NegY", (0.0, -0.24, 0.108), (0.42, 0.035, 0.028), mats["aluminum"], collide=True)
    add_box(stage, grip_path + "/CrossBar_PosY", (0.0, 0.24, 0.108), (0.42, 0.035, 0.028), mats["aluminum"], collide=True)

    for idx, (cx, cy) in enumerate(GRIPPER_CUP_XY, start=1):
        add_cylinder(stage, f"{grip_path}/Cup_{idx}_Stem", (cx, cy, 0.132), 0.014, 0.035, "Z", mats["steel_dark"], collide=False)
        add_cylinder(stage, f"{grip_path}/Cup_{idx}_Bellows", (cx, cy, 0.158), 0.042, 0.034, "Z", mats["cup_orange"], collide=True)
        add_xform(stage, f"{grip_path}/Cup_{idx}_Tip", (cx, cy, GRIPPER_TIP_Z))
    add_xform(stage, grip_path + "/SurfaceGripperAnchor", (0.0, 0.0, GRIPPER_TIP_Z))

    lidar = add_xform(stage, ARM_LIDAR_PARENT + "/ArmLiDAR", ARM_LIDAR_LOCAL_POS, ARM_LIDAR_LOCAL_RPY_DEG)
    lidar_prim = lidar.GetPrim()
    set_provenance(lidar_prim, "PROXY", "Arm-mounted 3D LiDAR proxy on link_3 forearm.")
    lidar_prim.CreateAttribute("sensor:type", Sdf.ValueTypeNames.String, custom=True).Set("RTX_LiDAR_PROXY")
    lidar_prim.CreateAttribute("sensor:rangeM", Sdf.ValueTypeNames.Float, custom=True).Set(20.0)
    lidar_prim.CreateAttribute("sensor:scanRateHz", Sdf.ValueTypeNames.Float, custom=True).Set(10.0)
    lidar_prim.CreateAttribute("sensor:horizontalFovDeg", Sdf.ValueTypeNames.Float, custom=True).Set(360.0)
    lidar_prim.CreateAttribute("sensor:verticalFovDeg", Sdf.ValueTypeNames.Float, custom=True).Set(45.0)
    add_box(stage, ARM_LIDAR_PARENT + "/ArmLiDAR/Bracket", (0.0, 0.0, -0.020), (0.06, 0.06, 0.022), mats["steel_dark"], collide=False)
    add_cylinder(stage, ARM_LIDAR_PARENT + "/ArmLiDAR/Housing", (0.0, 0.0, 0.015), 0.038, 0.050, "Z", mats["sensor_body"], collide=True)
    add_cylinder(stage, ARM_LIDAR_PARENT + "/ArmLiDAR/OpticalBand", (0.0, 0.0, 0.015), 0.039, 0.020, "Z", mats["sensor_lens"], collide=False)
    add_xform(stage, ARM_LIDAR_PARENT + "/ArmLiDAR/SensorFrame", (0.0, 0.0, 0.015))

    wcam = add_xform(stage, WRIST_CAM_PARENT + "/WristDepthCamera", WRIST_CAM_LOCAL_POS, WRIST_CAM_LOCAL_RPY_DEG)
    wcam_prim = wcam.GetPrim()
    set_provenance(wcam_prim, "PROXY", "Arm-mounted stereo depth camera proxy on link_6 wrist.")
    wcam_prim.CreateAttribute("sensor:type", Sdf.ValueTypeNames.String, custom=True).Set("RGBD_Camera_PROXY")
    wcam_prim.CreateAttribute("sensor:frameRateHz", Sdf.ValueTypeNames.Float, custom=True).Set(30.0)
    wcam_prim.CreateAttribute("sensor:depthRangeMinM", Sdf.ValueTypeNames.Float, custom=True).Set(0.25)
    wcam_prim.CreateAttribute("sensor:depthRangeMaxM", Sdf.ValueTypeNames.Float, custom=True).Set(10.0)
    add_box(stage, WRIST_CAM_PARENT + "/WristDepthCamera/Housing", (0.0, 0.0, 0.0), (0.095, 0.028, 0.028), mats["sensor_body"], collide=True)
    add_box(stage, WRIST_CAM_PARENT + "/WristDepthCamera/LensFace", (0.0, 0.0, -0.015), (0.080, 0.018, 0.004), mats["sensor_lens"], collide=False)
    cam = UsdGeom.Camera.Define(stage, WRIST_CAM_PARENT + "/WristDepthCamera/Camera")
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(22.5)
    cam.CreateFocalLengthAttr(19.3)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.10, 50.0))

    return link_poses


def build_worker_180cm(stage, mats, cfg):
    wx, wy = cfg["worker_foot_xy"]
    wyaw = cfg["worker_yaw_deg"]
    w_root = add_xform(stage, "/World/Worker", (wx, wy, 0.0), (0.0, 0.0, wyaw))
    w_prim = w_root.GetPrim()
    set_provenance(w_prim, "PROXY", "1.80 m articulated kinematic worker with separate body segments and fixing tool.")
    w_prim.CreateAttribute("worker:statureM", Sdf.ValueTypeNames.Float, custom=True).Set(WORKER_HEIGHT_M)
    w_prim.CreateAttribute("worker:handedness", Sdf.ValueTypeNames.String, custom=True).Set("right")
    w_prim.CreateAttribute("worker:posture", Sdf.ValueTypeNames.String, custom=True).Set(cfg["worker_posture"])

    add_xform(stage, "/World/Worker/FootMidpoint", (0.0, 0.0, 0.0))

    def make_kinematic_segment(name: str, local_pos, rpy_deg=(0.0, 0.0, 0.0)):
        seg = add_xform(stage, f"/World/Worker/{name}", local_pos, rpy_deg)
        rb = UsdPhysics.RigidBodyAPI.Apply(seg.GetPrim())
        rb.CreateKinematicEnabledAttr(True)
        return seg.GetPath().pathString

    # Shift body X by -0.04 m so geometric midpoint of LeftFoot and RightFoot
    # projects onto floor at EXACTLY (0.0, 0.0, 0.0) = /World/Worker/FootMidpoint.
    x_off = -0.04
    p = make_kinematic_segment("Pelvis", (x_off, 0.0, 0.92))
    add_box(stage, p + "/Geom", (0.0, 0.0, 0.0), (0.20, 0.34, 0.16), mats["worker_pants"], collide=True)

    p = make_kinematic_segment("Torso", (x_off, 0.0, 1.25))
    add_box(stage, p + "/Geom", (0.0, 0.0, 0.0), (0.24, 0.40, 0.50), mats["worker_vest"], collide=True)
    add_box(stage, p + "/ReflectiveStripe_1", (0.0, 0.0, -0.08), (0.246, 0.406, 0.045), mats["aluminum"], collide=False)
    add_box(stage, p + "/ReflectiveStripe_2", (0.0, 0.0, 0.08), (0.246, 0.406, 0.045), mats["aluminum"], collide=False)

    p = make_kinematic_segment("Head", (x_off, 0.0, 1.69))
    add_cylinder(stage, p + "/Neck", (0.0, 0.0, -0.14), 0.055, 0.10, "Z", mats["worker_skin"], collide=False)
    add_sphere(stage, p + "/Skull", (0.0, 0.0, 0.0), 0.11, mats["worker_skin"], collide=True)
    add_sphere(stage, p + "/HardHatDome", (0.0, 0.0, 0.045), 0.122, mats["safety_yellow"], collide=True)
    add_box(stage, p + "/HardHatBrim", (0.085, 0.0, 0.015), (0.09, 0.20, 0.012), mats["safety_yellow"], collide=False)

    # Slight stride stance when in ready_approach posture (midpoint strictly at (0,0,0))
    stride = 0.08 if cfg["worker_posture"] == "ready_approach" else 0.0
    for side, sy, sx in [("Left", 0.105, stride), ("Right", -0.105, -stride)]:
        p = make_kinematic_segment(f"{side}Thigh", (x_off + sx * 0.45, sy, 0.65))
        add_capsule(stage, p + "/Geom", (0.0, 0.0, 0.0), 0.072, 0.34, "Z", mats["worker_pants"], collide=True)
        p = make_kinematic_segment(f"{side}Shin", (x_off + sx * 0.85, sy, 0.27))
        add_capsule(stage, p + "/Geom", (0.0, 0.0, 0.0), 0.055, 0.34, "Z", mats["worker_pants"], collide=True)
        p = make_kinematic_segment(f"{side}Foot", (sx, sy, 0.045))
        add_box(stage, p + "/Geom", (0.0, 0.0, 0.0), (0.26, 0.105, 0.09), mats["worker_boot"], collide=True)

    p = make_kinematic_segment("LeftUpperArm", (x_off, 0.255, 1.31))
    add_capsule(stage, p + "/Geom", (0.0, 0.0, 0.0), 0.048, 0.24, "Z", mats["worker_shirt"], collide=True)
    p = make_kinematic_segment("LeftForearm", (x_off + 0.04, 0.255, 1.04), (0.0, -18.0, 0.0))
    add_capsule(stage, p + "/Geom", (0.0, 0.0, 0.0), 0.040, 0.22, "Z", mats["worker_skin"], collide=True)
    p = make_kinematic_segment("LeftHand", (x_off + 0.09, 0.255, 0.88))
    add_box(stage, p + "/Geom", (0.0, 0.0, 0.0), (0.08, 0.05, 0.11), mats["worker_glove"], collide=True)

    p = make_kinematic_segment("RightUpperArm", (x_off + 0.02, -0.255, 1.31), (0.0, -15.0, 0.0))
    add_capsule(stage, p + "/Geom", (0.0, 0.0, 0.0), 0.048, 0.24, "Z", mats["worker_shirt"], collide=True)
    p = make_kinematic_segment("RightForearm", (x_off + 0.16, -0.255, 1.12), (0.0, -72.0, 0.0))
    add_capsule(stage, p + "/Geom", (0.0, 0.0, 0.0), 0.040, 0.22, "Z", mats["worker_skin"], collide=True)
    p = make_kinematic_segment("RightHand", (x_off + 0.31, -0.255, 1.15))
    add_box(stage, p + "/Geom", (0.0, 0.0, 0.0), (0.09, 0.06, 0.09), mats["worker_glove"], collide=True)

    p = make_kinematic_segment("FixingTool", (x_off + 0.36, -0.255, 1.18))
    tool_prim = stage.GetPrimAtPath(p)
    set_provenance(tool_prim, "PROXY", "Generic twist-and-fix driver tool and its working envelope.")
    add_box(stage, p + "/Handle", (0.0, 0.0, -0.04), (0.045, 0.040, 0.13), mats["tool_body"], collide=True)
    add_cylinder(stage, p + "/MotorBody", (0.04, 0.0, 0.03), 0.036, 0.16, "X", mats["tool_body"], collide=True)
    add_cylinder(stage, p + "/DriveSpindle", (0.15, 0.0, 0.03), 0.012, 0.08, "X", mats["aluminum"], collide=True)
    add_xform(stage, p + "/ToolTip", (0.19, 0.0, 0.03))
    add_cylinder(stage, p + "/WorkingEnvelope", (0.08, 0.0, 0.03), 0.11, 0.26, "X", mats["tool_env"], collide=False)


# ---------------------------------------------------------------------------
# Manifest Export
# ---------------------------------------------------------------------------

def write_manifest(layout_id: str, cfg, link_poses, fixing_world):
    l3_pos, l3_rot = link_poses["link_3"]
    l6_pos, l6_rot = link_poses["link_6"]
    gripper_tip_world = l6_pos + l6_rot.apply([0.0, 0.0, GRIPPER_TIP_Z])
    lidar_world = l3_pos + l3_rot.apply(ARM_LIDAR_LOCAL_POS)
    wcam_world = l6_pos + l6_rot.apply(WRIST_CAM_LOCAL_POS)
    init_pos, init_rpy = panel_initial_pose(cfg)
    active = cfg["active_unit"]

    manifest = {
        "layoutId": layout_id,
        "layoutLabel": cfg["label"],
        "scene": str(cfg["output_usd"].relative_to(ROOT).as_posix()),
        "units": {"length": "m", "mass": "kg", "time": "s", "force": "N", "torque": "N*m", "upAxis": "Z"},
        "coordinateFrame": {
            "origin": "Ground midpoint of rebar cage front face beside final panel",
            "plusX": "Along rebar cage face toward marked end (/World/Site/RebarCage/MarkedEnd_PlusX)",
            "plusY": "Outward into worker approach aisle",
            "plusZ": "Vertical up",
        },
        "site": {
            "provenance": "PROXY",
            "lighting": {
                "baseline": "sunny_construction_site",
                "sunAzimuthDeg": cfg["sun_azimuth_deg"],
                "sunElevationDeg": cfg["sun_elevation_deg"],
            },
            "rebarCage": {
                "prim": "/World/Site/RebarCage",
                "frontFaceY": 0.0,
                "xSpan": [-1.20, 1.20],
                "ySpan": [-0.36, 0.0],
                "zSpan": [0.0, 2.20],
            },
            "pickupTable": {
                "prim": "/World/Site/PickupTable",
                "centerXY": list(cfg["pickup_table_xy"]),
                "topZ": cfg["pickup_table_top_z"],
                "sizeXYZ": [0.76, 1.32, cfg["pickup_table_top_z"]],
            },
            "restraintFixture": {
                "prim": "/World/Site/RestraintFixture",
                "provenance": "PROXY",
                "seatingZ": PANEL_BOTTOM_Z,
                "panelToCageGapM": PANEL_CAGE_GAP,
                "adjacentFormworkSide": cfg["adjacent_panel_side"],
            },
        },
        "robots": {
            "activeUnit": active,
            "stagesDeg": cfg["stages_deg"],
            "stageSequences": cfg["stage_sequences"],
            "presetsDeg": cfg["presets_deg"],
            "unitA": {
                "prim": ARM if active == "A" else "/World/ReferenceFrames/RobotBase_A",
                "model": "Techman TM20S",
                "provenance": "manufacturer_nominal_xacro_with_proxy_gains" if active == "A" else "PROXY",
                "basePos": list(cfg["robot_a_base_pos"]),
                "baseYawDeg": cfg["robot_a_base_yaw_deg"],
                "instantiated": active == "A",
            },
            "unitB": {
                "prim": ARM if active == "B" else "/World/ReferenceFrames/RobotBase_B",
                "model": "Techman TM20S",
                "provenance": "manufacturer_nominal_xacro_with_proxy_gains" if active == "B" else "PROXY",
                "basePos": list(cfg["robot_b_base_pos"]),
                "baseYawDeg": cfg["robot_b_base_yaw_deg"],
                "instantiated": active == "B",
            },
            "activeInitialState": {
                "poseDeg": list(cfg["robot_pose_deg"]),
                "flangeWorldPos": [round(float(x), 4) for x in l6_pos],
                "gripperTipWorldPos": [round(float(x), 4) for x in gripper_tip_world],
            },
        },
        "vacuumGripper": {
            "prim": ARM + "/vacuum_gripper",
            "provenance": "PROXY",
            "massKg": GRIPPER_MASS_KG,
            "cupCount": len(GRIPPER_CUP_XY),
            "cupLocalXY": [list(c) for c in GRIPPER_CUP_XY],
            "tipOffsetZ": GRIPPER_TIP_Z,
            "nominalPullOffN": 600.0,
            "nominalShearN": 300.0,
            "nominalMomentNm": 90.0,
            "nominalPressureKPa": -65.0,
        },
        "sensors": {
            "armLiDAR": {
                "prim": ARM_LIDAR_PARENT + "/ArmLiDAR",
                "parentLink": ARM_LIDAR_PARENT,
                "provenance": "PROXY",
                "localPos": list(ARM_LIDAR_LOCAL_POS),
                "localRpyDeg": list(ARM_LIDAR_LOCAL_RPY_DEG),
                "initialWorldPos": [round(float(x), 4) for x in lidar_world],
                "rangeM": 20.0,
                "scanRateHz": 10.0,
            },
            "wristDepthCamera": {
                "prim": WRIST_CAM_PARENT + "/WristDepthCamera/Camera",
                "parentLink": WRIST_CAM_PARENT,
                "provenance": "PROXY",
                "localPos": list(WRIST_CAM_LOCAL_POS),
                "localRpyDeg": list(WRIST_CAM_LOCAL_RPY_DEG),
                "initialWorldPos": [round(float(x), 4) for x in wcam_world],
                "focalLengthMm": 19.3,
                "horizontalApertureMm": 36.0,
                "frameRateHz": 30.0,
            },
        },
        "panel": {
            "prim": "/World/Workpiece/FormworkPanel",
            "provenance": "PROXY",
            "dimensionsM": {"width": PANEL_WIDTH, "thickness": PANEL_THICKNESS, "height": PANEL_HEIGHT},
            "massKg": PANEL_MASS_KG,
            "weightN": round(PANEL_MASS_KG * 9.81, 3),
            "cogLocalM": list(PANEL_COG_LOCAL),
            "diagonalInertiaKgM2": [round(v, 5) for v in box_inertia(PANEL_MASS_KG, (PANEL_WIDTH, PANEL_THICKNESS, PANEL_HEIGHT))],
            "initialPose": {"pos": [round(float(v), 4) for v in init_pos], "rpyDeg": list(init_rpy)},
            "finalPose": {"pos": [round(float(v), 4) for v in PANEL_FINAL_POS], "rpyDeg": list(PANEL_FINAL_RPY_DEG)},
            "fixingPointsWorldAtFinalPose": fixing_world,
        },
        "worker": {
            "prim": "/World/Worker",
            "provenance": "PROXY",
            "statureM": WORKER_HEIGHT_M,
            "posture": cfg["worker_posture"],
            "initialFootMidpointXY": list(cfg["worker_foot_xy"]),
            "initialYawDeg": cfg["worker_yaw_deg"],
            "segments": [
                "Pelvis", "Torso", "Head",
                "LeftThigh", "LeftShin", "LeftFoot",
                "RightThigh", "RightShin", "RightFoot",
                "LeftUpperArm", "LeftForearm", "LeftHand",
                "RightUpperArm", "RightForearm", "RightHand",
                "FixingTool",
            ],
        },
    }
    cfg["output_manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Saved manifest", cfg["output_manifest"])


def build_layout(layout_id: str):
    cfg = LAYOUTS[layout_id]
    cfg["output_usd"].parent.mkdir(exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(60)
    stage.SetFramesPerSecond(60)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(3600)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Looks")

    mats = create_materials(stage)
    build_lighting_and_cameras(stage, cfg)
    fixing_world = build_reference_frames(stage, mats, cfg)
    build_site_ground_and_markings(stage, mats, cfg)
    build_robot_pedestal_and_pickup_table(stage, mats, cfg)
    build_rebar_cage_and_existing_formwork(stage, mats, cfg)
    build_restraint_fixture(stage, mats, cfg)
    build_site_obstructions(stage, mats, cfg)
    build_formwork_panel(stage, mats, cfg)
    link_poses = build_robot_with_tooling_and_sensors(stage, mats, cfg)
    build_worker_180cm(stage, mats, cfg)

    assert stage.GetRootLayer().Export(str(cfg["output_usd"]))
    write_manifest(layout_id, cfg, link_poses, fixing_world)

    check = Usd.Stage.Open(str(cfg["output_usd"]))
    assert sum(p.IsA(UsdPhysics.RevoluteJoint) for p in check.Traverse()) == 6
    assert check.GetPrimAtPath(ARM + "/vacuum_gripper/SurfaceGripperAnchor").IsValid()
    assert check.GetPrimAtPath(ARM_LIDAR_PARENT + "/ArmLiDAR/SensorFrame").IsValid()
    assert check.GetPrimAtPath(WRIST_CAM_PARENT + "/WristDepthCamera/Camera").IsValid()
    assert check.GetPrimAtPath("/World/Workpiece/FormworkPanel").IsValid()
    assert check.GetPrimAtPath("/World/Site/RebarCage").IsValid()
    assert check.GetPrimAtPath("/World/Site/RestraintFixture").IsValid()
    assert check.GetPrimAtPath("/World/Worker/FootMidpoint").IsValid()
    print(f"Saved layout {layout_id}:", cfg["output_usd"])


def main():
    parser = argparse.ArgumentParser(description="Build Isaac Sim formwork construction site USD scene.")
    parser.add_argument("--layout", choices=["A", "B", "all"], default="A",
                        help="Layout variant to build (A=left stand 0.55m, B=right elevated stand 0.80m, all=both).")
    args = parser.parse_args()
    targets = ["A", "B"] if args.layout == "all" else [args.layout]
    for lid in targets:
        build_layout(lid)


if __name__ == "__main__":
    main()
