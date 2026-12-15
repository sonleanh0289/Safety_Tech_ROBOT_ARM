r"""Launch FormworkSite USD (Layout A or B) in Isaac Sim with physics-time robot control,
run the quick smoke test (--check / --smoke), or run the full-cycle regression (--regression)
with camera rendering (MP4 replay + keyframes, and optional live GUI window via --show).

Simulation-only proxy model: results do not validate real hardware or worker safety.

Usage:
  python scripts\formwork_scene.py                                    # Layout A interactive GUI
  python scripts\formwork_scene.py --layout B                         # Layout B interactive GUI
  python scripts\formwork_scene.py --layout A --check                 # Smoke test (load, Home, drift, renders)
  python scripts\formwork_scene.py --layout A --regression            # Headless full-cycle + MP4/keyframe render
  python scripts\formwork_scene.py --layout A --regression --show     # Live GUI window + MP4/keyframe render
  python scripts\formwork_scene.py --layout B --regression --camera Wrist
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import xbox_input as xb

CAMERA_MAP = {
    "Overview": "/World/Cameras/Overview",
    "TopDown": "/World/Cameras/TopDown",
    "CloseUp": "/World/Cameras/FixingZoneCloseUp",
    "Wrist": "/World/TM20S/link_6/WristDepthCamera/Camera",
}

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--layout", choices=["A", "B"], default="A")
parser.add_argument("--check", "--smoke", dest="smoke", action="store_true")
parser.add_argument("--regression", action="store_true")
parser.add_argument("--show", action="store_true", help="Show live Isaac Sim GUI viewport while running --regression.")
parser.add_argument("--camera", choices=list(CAMERA_MAP.keys()), default="Overview",
                    help="Main viewport camera (Overview, TopDown, CloseUp, Wrist).")
parser.add_argument("--pip-camera", choices=list(CAMERA_MAP.keys()), default="Wrist",
                    help="Secondary live camera window in GUI mode (default: Wrist).")
parser.add_argument("--no-pip", action="store_true", help="Disable the secondary live camera window in GUI mode.")
parser.add_argument("--no-record", action="store_true", help="Skip MP4/keyframe capture during --regression.")
cli_args, _unknown = parser.parse_known_args(sys.argv[1:])

LAYOUT = cli_args.layout
SMOKE = cli_args.smoke
REGRESSION = cli_args.regression
SHOW_GUI = cli_args.show
CAMERA_NAME = cli_args.camera
CAMERA_PATH = CAMERA_MAP[CAMERA_NAME]
PIP_CAMERA_NAME = cli_args.pip_camera
PIP_CAMERA_PATH = CAMERA_MAP[PIP_CAMERA_NAME]
ENABLE_PIP = (not cli_args.no_pip) and (not (SMOKE or (REGRESSION and not SHOW_GUI)))
RECORD_REPLAY = REGRESSION and (not cli_args.no_record)
HEADLESS = SMOKE or (REGRESSION and not SHOW_GUI)

SCENE = ROOT / ("scenes/FormworkSite.usd" if LAYOUT == "A" else f"scenes/FormworkSite_Layout{LAYOUT}.usd")
MANIFEST = ROOT / ("scenes/FormworkSite_manifest.json" if LAYOUT == "A" else f"scenes/FormworkSite_Layout{LAYOUT}_manifest.json")
IMG_PREFIX = "FormworkSite" if LAYOUT == "A" else f"FormworkSite_Layout{LAYOUT}"
REGRESSION_REPORT = ROOT / f"scenes/FormworkSite_Layout{LAYOUT}_regression.json"
REPLAY_DIR = ROOT / "scenes/replays"

if not SCENE.is_file():
    raise FileNotFoundError(f"{SCENE} not found. Run: python scripts/build_formwork_scene.py --layout {LAYOUT}")
if not MANIFEST.is_file():
    raise FileNotFoundError(f"{MANIFEST} not found. Run: python scripts/build_formwork_scene.py --layout {LAYOUT}")

MANIFEST_DATA = json.loads(MANIFEST.read_text(encoding="utf-8"))

from isaacsim import SimulationApp

app = SimulationApp({
    "headless": HEADLESS,
    "open_usd": SCENE.as_posix(),
    "width": 1280,
    "height": 720,
    "multi_gpu": False,
    "renderer": "RaytracedLighting",
    "hide_ui": HEADLESS,
})

import carb.input
import omni.appwindow
import omni.physx
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from omni.kit.viewport.utility import capture_viewport_to_file, create_viewport_window, get_active_viewport
from pxr import Gf, PhysicsSchemaTools, Sdf, UsdGeom, UsdPhysics

# ---------------------------------------------------------------------------
# Prim paths & Documented Simulation Tolerances
# ---------------------------------------------------------------------------
ARM = "/World/TM20S"
GRIPPER_PRIM = ARM + "/vacuum_gripper"
GRIPPER_ANCHOR = GRIPPER_PRIM + "/SurfaceGripperAnchor"
VACUUM_JOINT_PATH = ARM + "/Joints/vacuum_panel_joint"
PANEL_PRIM = "/World/Workpiece/FormworkPanel"
PANEL_SUCTION = PANEL_PRIM + "/SuctionZoneCenter"
FIXTURE_PRIM = "/World/Site/RestraintFixture"
TIP_CATCH_PRIMS = [
    FIXTURE_PRIM + "/TipCatch_OpenSide",
    FIXTURE_PRIM + "/TipCatch_AdjacentSide",
]

# Settling & motion parameters (physics simulation time)
RAMP_RATE_DEG_S = 40.0
JOG_RATE_DEG_S = 35.0
JOG_FINE_RATE_DEG_S = 10.0
SETTLE_JOINT_POS_TOL_DEG = 1.5
SETTLE_JOINT_VEL_TOL_DEG_S = 2.0
SETTLE_GRIPPER_POS_TOL_M = 0.015
SETTLE_GRIPPER_ROT_TOL_DEG = 2.0
SETTLE_WINDOW_S = 0.35
STAGE_TIMEOUT_S = 22.0

# Vacuum attachment criteria (simulated cup contact/gap + normal alignment; proxy model)
VACUUM_MAX_CUP_GAP_M = 0.015
VACUUM_MIN_CUP_GAP_M = -0.012
VACUUM_MAX_MEAN_GAP_M = 0.012
VACUUM_MAX_NORMAL_ERR_DEG = 5.0
VACUUM_CONTACT_RECENCY_S = 0.25

# Restraint & support evidence criteria (simulated evidence; proxy fixture)
SUPPORT_MAX_X_ERR_M = 0.025
SUPPORT_MAX_Y_ERR_M = 0.020
SUPPORT_MAX_BOTTOM_GAP_M = 0.012
SUPPORT_MAX_TILT_DEG = 3.0
SUPPORT_CONTACT_RECENCY_S = 0.30
CATCH_POS_TOL_M = 0.008

# Final placement regression criteria (not relaxed)
FINAL_PANEL_POS_TOL_M = 0.025
FINAL_PANEL_ROT_TOL_DEG = 3.0
FINAL_PANEL_VEL_TOL_M_S = 0.015

JOINT_LIMITS_DEG = [
    (-355.0, 355.0),
    (-355.0, 355.0),
    (-160.0, 160.0),
    (-355.0, 355.0),
    (-355.0, 355.0),
    (-355.0, 355.0),
]

# ---------------------------------------------------------------------------
# TM20S Exact Nominal FK (for gripper target verification)
# ---------------------------------------------------------------------------
TM_XACRO = ROOT / "tm2_ros2/tm_description/xacro/macro.tm20s-nominal.urdf.xacro"
_macro = ET.fromstring(TM_XACRO.read_text(encoding="utf-8")).find("{http://www.ros.org/wiki/xacro}macro")
_joints = _macro.findall("joint[@type='revolute']")
TM_OFFSETS = [np.fromstring(j.find("origin").get("xyz"), sep=" ") for j in _joints]
TM_FRAMES = [Rotation.from_euler("xyz", np.fromstring(j.find("origin").get("rpy"), sep=" ")) for j in _joints]
GRIPPER_TIP_Z = float(MANIFEST_DATA["vacuumGripper"]["tipOffsetZ"])


def load_active_robot_base():
    active = MANIFEST_DATA["robots"]["activeUnit"]
    unit = MANIFEST_DATA["robots"]["unitA" if active == "A" else "unitB"]
    return np.array(unit["basePos"], dtype=float), float(unit["baseYawDeg"])


BASE_POS, BASE_YAW_DEG = load_active_robot_base()
STAGES_DEG = {k: np.array(v, dtype=float) for k, v in MANIFEST_DATA["robots"]["stagesDeg"].items()}
STAGE_SEQUENCES = MANIFEST_DATA["robots"]["stageSequences"]
PANEL_DIM = MANIFEST_DATA["panel"]["dimensionsM"]
PANEL_WIDTH = float(PANEL_DIM["width"])
PANEL_THICKNESS = float(PANEL_DIM["thickness"])
PANEL_HEIGHT = float(PANEL_DIM["height"])
PANEL_MASS_KG = float(MANIFEST_DATA["panel"]["massKg"])
PANEL_FINAL_POS = np.array(MANIFEST_DATA["panel"]["finalPose"]["pos"], dtype=float)
PANEL_SEATING_Z = float(MANIFEST_DATA["site"]["restraintFixture"]["seatingZ"])


def fk_tip_pose(q_deg: np.ndarray) -> tuple[np.ndarray, Rotation]:
    p = BASE_POS.copy()
    r = Rotation.from_euler("z", BASE_YAW_DEG, degrees=True)
    for i in range(6):
        p = p + r.apply(TM_OFFSETS[i])
        r = r * TM_FRAMES[i] * Rotation.from_euler("z", float(q_deg[i]), degrees=True)
    tip = p + r.apply([0.0, 0.0, GRIPPER_TIP_Z])
    return tip, r


def fk_jacobian_tip(q_deg: np.ndarray) -> tuple[np.ndarray, Rotation, np.ndarray]:
    """Compute exact 6x6 geometric Jacobian of the TM20S vacuum gripper tip in world frame."""
    p = BASE_POS.copy()
    r = Rotation.from_euler("z", BASE_YAW_DEG, degrees=True)
    j_pos = []
    j_axis = []
    for i in range(6):
        p = p + r.apply(TM_OFFSETS[i])
        r = r * TM_FRAMES[i]
        j_pos.append(p.copy())
        j_axis.append(r.apply([0.0, 0.0, 1.0]))
        r = r * Rotation.from_euler("z", float(q_deg[i]), degrees=True)
    tip = p + r.apply([0.0, 0.0, GRIPPER_TIP_Z])
    J = np.zeros((6, 6), dtype=float)
    for i in range(6):
        J[:3, i] = np.cross(j_axis[i], tip - j_pos[i])
        J[3:, i] = j_axis[i]
    return tip, r, J


def gf_tf_to_pos_rot(tf: Gf.Matrix4d) -> tuple[np.ndarray, Rotation]:
    pos = np.array(tf.ExtractTranslation(), dtype=float)
    q = tf.ExtractRotationQuat()
    im = q.GetImaginary()
    rot = Rotation.from_quat([float(im[0]), float(im[1]), float(im[2]), float(q.GetReal())])
    return pos, rot


def rot_error_deg(r_actual: Rotation, r_target: Rotation) -> float:
    return float(np.rad2deg(np.linalg.norm((r_actual.inv() * r_target).as_rotvec())))


# ---------------------------------------------------------------------------
# Keyboard Mapping
# ---------------------------------------------------------------------------
KI = carb.input.KeyboardInput
DIRECT_JOG_KEYS = {
    KI.U: (0, +1.0), KI.J: (0, -1.0),
    KI.I: (1, +1.0), KI.K: (1, -1.0),
    KI.O: (2, +1.0), KI.L: (2, -1.0),
    KI.P: (3, +1.0), KI.SEMICOLON: (3, -1.0),
    KI.LEFT_BRACKET: (4, +1.0), KI.APOSTROPHE: (4, -1.0),
    KI.RIGHT_BRACKET: (5, +1.0), KI.BACKSLASH: (5, -1.0),
}
SELECT_JOINT_KEYS = {
    KI.KEY_1: 0, KI.KEY_2: 1, KI.KEY_3: 2,
    KI.KEY_4: 3, KI.KEY_5: 4, KI.KEY_6: 5,
}
SEQUENCE_KEYS = {
    KI.KEY_7: "I1 Pickup Touch",
    KI.KEY_8: "I2 Lift & Rotate",
    KI.KEY_9: "I3 Place Vertical",
}

HELP_TEXT = f"""
========== TM20S & Worker Controls (Layout {LAYOUT} — PROXY) ==========
  [Xbox Gamepad — cam tay cam la dung duoc ngay]
    BEN TRAI (Cong nhan 1.80 m + Camera):
      Left Stick        Di bo 360 deg theo goc nhin camera (tu xoay mat)
      LB + Left Stick X Xoay huong dung tai cho (chinh goc tiep can)
      LT (giu)          Che do cham / tinh chinh (ca nguoi & robot)
      L3 (nhan can)     Dua cong nhan ve lai vung cho ban dau
      D-Pad Up / Down   Chuyen tu the cong nhan (Dung <-> Vuon tay thao tac)
      D-Pad Left/Right  Doi nhanh 4 goc camera (Overview/TopDown/CloseUp/Wrist)

    BEN PHAI (Tay may TM20S — Cartesian IK & Tac vu):
      Right Stick       Di chuyen dau giac hut theo X / Y (bam R3 doi sang Xoay Pitch/Yaw)
      RT (co phai)      Nang dau giac hut len (+Z)
      RB (vai phai)     Ha dau giac hut xuong (-Z)
      A                 Bat / Tat hut chan khong (co kiem tra tiep xuc & khoa lien dong)
      X                 Chay buoc tiep theo trong chu trinh (I1 -> I2 -> I3 -> I7)
      Y                 Dong / Mo chot ham lat doc lap (TipCatch latches)
      B                 Dung khan cap (Freeze) / Bam lan nua ve Home
      Start             Play / Pause mo phong
      Back + A          [FAULT S5] Tiem loi mat chan khong co chu y

  [Ban phim — du phong / tinh chinh khop]
    J1..J6: U/J, I/K, O/L, P/;, [/', ]/\\ | Chon khop: 1..6 + <- / -> (Shift = cham)
    Chu trinh: 7 (I1 Pickup), 8 (I2 Lift/Rotate), 9 (I3 Place), 0 (I7 Retract/Home)
    G (Hut/Nha) | T (Chot giu) | V (Loi S5) | C (Doi camera cua so phu) | H (Huong dan)
=======================================================================
"""


# ---------------------------------------------------------------------------
# Core Physics-Time Formwork Controller (shared by GUI and Headless Regression)
# ---------------------------------------------------------------------------
class FormworkController:
    def __init__(self, stage, timeline, viewport=None, pip_viewport=None, enable_keyboard: bool = False, enable_xbox: bool = False):
        self.stage = stage
        self.timeline = timeline
        self.viewport = viewport
        self.pip_viewport = pip_viewport
        self.xform_cache = UsdGeom.XformCache()
        self.drive_attrs = [
            stage.GetAttributeAtPath(f"{ARM}/Joints/joint_{i}.drive:angular:physics:targetPosition")
            for i in range(1, 7)
        ]

        # Separated commanded vs measured state
        self.commanded_deg = np.array([float(a.Get()) for a in self.drive_attrs], dtype=float)
        self.measured_deg = self.commanded_deg.copy()
        self.measured_vel_deg_s = np.zeros(6, dtype=float)
        self.measured_gripper_pos = np.zeros(3, dtype=float)
        self.measured_gripper_rot = Rotation.identity()

        # Worker kinematic pose state (controlled by Xbox Left Stick)
        self.worker_prim = stage.GetPrimAtPath("/World/Worker")
        w_init_xy = MANIFEST_DATA["worker"]["initialFootMidpointXY"]
        self.worker_init_xy = np.array([float(w_init_xy[0]), float(w_init_xy[1])], dtype=float)
        self.worker_init_yaw_deg = float(MANIFEST_DATA["worker"]["initialYawDeg"])
        self.worker_xy = self.worker_init_xy.copy()
        self.worker_yaw_deg = self.worker_init_yaw_deg
        self.worker_reaching = False

        # Camera cycle order & Xbox state
        self._camera_names = list(CAMERA_MAP.keys())
        self._camera_idx = self._camera_names.index(CAMERA_NAME) if CAMERA_NAME in self._camera_names else 0
        self._pip_camera_idx = self._camera_names.index(PIP_CAMERA_NAME) if PIP_CAMERA_NAME in self._camera_names else 3
        self.right_stick_rotate_mode = False  # False = XYZ Cartesian, True = Pitch/Yaw orientation
        self._cycle_step_idx = 0
        self._cycle_order = ["I1 Pickup Touch", "I2 Lift & Rotate", "I3 Place Vertical", "I7 Retract Home"]
        self.xbox = xb.XboxController() if enable_xbox else None
        if enable_xbox and self.xbox is not None:
            print(f"[Xbox] XInput ready (available={self.xbox.available}). Plug in an Xbox controller anytime.", flush=True)

        # Stage queue & settling tracker (strictly physics simulation time)
        self.stage_queue: list[str] = []
        self.active_stage: str | None = None
        self.active_goal_deg: np.ndarray | None = None
        self.active_goal_tip_pos: np.ndarray | None = None
        self.active_goal_tip_rot: Rotation | None = None
        self.stage_start_sim_t: float = 0.0
        self.settle_start_sim_t: float | None = None
        self.last_move_status: str = "IDLE"
        self.last_move_diagnostics: dict = {}

        # Vacuum & restraint state (derived from simulated evidence)
        self.vacuum_attached = False
        self.latches_commanded_closed = False
        self.load_supported = False
        self.restraint_engaged = False
        self.support_evidence: dict = {}

        # Proxy vacuum load monitoring
        g_prim = stage.GetPrimAtPath(GRIPPER_PRIM)
        self.vac_limit_pull_n = float(g_prim.GetAttribute("vacuum:nominalPullOffN").Get())
        self.vac_limit_shear_n = float(g_prim.GetAttribute("vacuum:nominalShearN").Get())
        self.vac_limit_moment_nm = float(g_prim.GetAttribute("vacuum:nominalMomentNm").Get())
        self._prev_panel_pos: np.ndarray | None = None
        self._prev_panel_vel = np.zeros(3, dtype=float)
        self.peak_vacuum_demand = {"pull_n": 0.0, "shear_n": 0.0, "moment_nm": 0.0, "ratio": 0.0}

        # Physics view & contact tracing
        self._arm_view = None
        self._prev_sim_t: float | None = None
        self.active_contacts: set[tuple[str, str]] = set()
        self.last_contact_time: dict[tuple[str, str], float] = {}
        self.contact_history: list[tuple[float, str, str, float]] = []
        self._physx = omni.physx.get_physx_simulation_interface()
        self._contact_sub = self._physx.subscribe_contact_report_events(self._on_contact_report)

        # Keyboard state (interactive mode only)
        self.selected_joint = 0
        self.pressed = set()
        self._input = None
        self._keyboard = None
        self._key_sub = None
        if enable_keyboard:
            self._input = carb.input.acquire_input_interface()
            self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
            self._key_sub = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_key_event)
            print(HELP_TEXT, flush=True)
            self.print_status("Ready")

    def shutdown(self):
        if self._key_sub is not None and self._input is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._key_sub)
            self._key_sub = None
        if self._contact_sub is not None:
            self._contact_sub.unsubscribe()
            self._contact_sub = None

    def get_sim_time(self) -> float:
        sim_view = SimulationManager.get_physics_simulation_view()
        if sim_view is not None:
            return float(SimulationManager.get_simulation_time())
        return float(self.timeline.get_current_time())

    def _ensure_arm_view(self):
        if self._arm_view is None:
            sim_view = SimulationManager.get_physics_simulation_view()
            if sim_view is not None:
                self._arm_view = sim_view.create_articulation_view(ARM + "/link_0")
        return self._arm_view

    def _ensure_playing(self):
        if not self.timeline.is_playing():
            self.timeline.play()
            print("[Sim] Auto-started timeline Play.", flush=True)

    # --- PhysX Contact Reporting ---
    def _on_contact_report(self, contact_headers, contact_data):
        sim_t = self.get_sim_time()
        lost_type = omni.physx.bindings._physx.ContactEventType.CONTACT_LOST
        for h in contact_headers:
            p0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
            p1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            if not ("TM20S" in p0 or "TM20S" in p1 or "FormworkPanel" in p0 or "FormworkPanel" in p1):
                continue
            pair = tuple(sorted((p0, p1)))
            if h.type == lost_type:
                self.active_contacts.discard(pair)
                continue
            max_imp = 0.0
            for idx in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                cd = contact_data[idx]
                imp = float(np.linalg.norm([cd.impulse[0], cd.impulse[1], cd.impulse[2]]))
                if imp > max_imp:
                    max_imp = imp
            self.active_contacts.add(pair)
            self.last_contact_time[pair] = sim_t
            self.contact_history.append((round(sim_t, 4), pair[0], pair[1], round(max_imp, 5)))

    def is_in_contact(self, substr_a: str, substr_b: str, recent_window_s: float = 0.25) -> bool:
        for a, b in self.active_contacts:
            if (substr_a in a and substr_b in b) or (substr_b in a and substr_a in b):
                return True
        now = self.get_sim_time()
        for (a, b), t_c in self.last_contact_time.items():
            if (now - t_c) <= recent_window_s:
                if (substr_a in a and substr_b in b) or (substr_b in a and substr_a in b):
                    return True
        return False

    def recent_contacts(self, window_s: float = 0.5) -> list[tuple[str, str]]:
        now = self.get_sim_time()
        return sorted({
            (a, b) for (a, b), t_c in self.last_contact_time.items() if (now - t_c) <= window_s
        })

    # --- Live State Measurement ---
    def read_measured_state(self, sim_dt: float):
        arm = self._ensure_arm_view()
        if arm is not None:
            pos = arm.get_dof_positions()
            vel = arm.get_dof_velocities()
            if hasattr(pos, "numpy"):
                pos = pos.numpy()
            if hasattr(vel, "numpy"):
                vel = vel.numpy()
            self.measured_deg = np.rad2deg(pos[0]).astype(float)
            self.measured_vel_deg_s = np.rad2deg(vel[0]).astype(float)

        self.xform_cache.Clear()
        anchor_tf = self.xform_cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(GRIPPER_ANCHOR))
        self.measured_gripper_pos, self.measured_gripper_rot = gf_tf_to_pos_rot(anchor_tf)

        # Monitor proxy vacuum loads while attached
        panel_tf = self.xform_cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(PANEL_PRIM))
        panel_pos, _ = gf_tf_to_pos_rot(panel_tf)
        if self._prev_panel_pos is not None and sim_dt > 1e-4:
            panel_vel = (panel_pos - self._prev_panel_pos) / sim_dt
            panel_acc = (panel_vel - self._prev_panel_vel) / sim_dt
            # Clamp numerical derivative spike on first step after joint creation
            panel_acc = np.clip(panel_acc, -25.0, 25.0)
            self._prev_panel_vel = panel_vel
            if self.vacuum_attached:
                self._evaluate_proxy_vacuum_load(panel_pos, panel_acc)
        self._prev_panel_pos = panel_pos

        self.update_restraint_evidence()

    def _evaluate_proxy_vacuum_load(self, panel_pos: np.ndarray, panel_acc: np.ndarray):
        """Simulation-only proxy load demand on the 4-cup vacuum gripper."""
        # Force exerted BY panel ON gripper = m * (g - a)
        f_world = PANEL_MASS_KG * (np.array([0.0, 0.0, -9.81]) - panel_acc)
        f_grip = self.measured_gripper_rot.inv().apply(f_world)
        r_world = panel_pos - self.measured_gripper_pos
        r_grip = self.measured_gripper_rot.inv().apply(r_world)
        m_grip = np.cross(r_grip, f_grip)

        pull_n = max(0.0, float(f_grip[2]))  # tension pulling panel away along +Z_gripper
        shear_n = float(np.hypot(f_grip[0], f_grip[1]))
        moment_nm = float(np.linalg.norm(m_grip))
        ratio = (
            pull_n / self.vac_limit_pull_n
            + shear_n / self.vac_limit_shear_n
            + moment_nm / self.vac_limit_moment_nm
        )
        self.peak_vacuum_demand["pull_n"] = max(self.peak_vacuum_demand["pull_n"], pull_n)
        self.peak_vacuum_demand["shear_n"] = max(self.peak_vacuum_demand["shear_n"], shear_n)
        self.peak_vacuum_demand["moment_nm"] = max(self.peak_vacuum_demand["moment_nm"], moment_nm)
        self.peak_vacuum_demand["ratio"] = max(self.peak_vacuum_demand["ratio"], ratio)
        if ratio > 1.0:
            print(
                f"[PROXY VACUUM OVERLOAD] ratio={ratio:.2f} (pull={pull_n:.1f}N, shear={shear_n:.1f}N, M={moment_nm:.1f}Nm) -> releasing!",
                flush=True,
            )
            self.inject_vacuum_loss_fault(reason="proxy_overload")

    # --- Simulated Support & Restraint Evidence ---
    def set_restraint_latches(self, closed: bool):
        self.latches_commanded_closed = bool(closed)
        fix_prim = self.stage.GetPrimAtPath(FIXTURE_PRIM)
        fix_prim.GetAttribute("safety:latchesCommandedClosed").Set(self.latches_commanded_closed)
        attr_name = "restraint:engagedPos" if closed else "restraint:openPos"
        for path in TIP_CATCH_PRIMS:
            prim = self.stage.GetPrimAtPath(path)
            target_pos = prim.GetAttribute(attr_name).Get()
            xf = UsdGeom.Xformable(prim)
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    op.Set(Gf.Vec3d(float(target_pos[0]), float(target_pos[1]), float(target_pos[2])))
                    break
        print(f"[Restraint] Independent tip-catch latches commanded {'CLOSED' if closed else 'OPEN'}.", flush=True)

    def update_restraint_evidence(self):
        panel_prim = self.stage.GetPrimAtPath(PANEL_PRIM)
        panel_tf = self.xform_cache.GetLocalToWorldTransform(panel_prim)
        p_pos, p_rot = gf_tf_to_pos_rot(panel_tf)

        # Uprightness & orientation alignment with final vertical pose (+Z up, +Y outward)
        z_axis = p_rot.apply([0.0, 0.0, 1.0])
        y_axis = p_rot.apply([0.0, 1.0, 0.0])
        tilt_z_deg = float(np.rad2deg(np.arccos(np.clip(z_axis[2], -1.0, 1.0))))
        tilt_y_deg = float(np.rad2deg(np.arccos(np.clip(y_axis[1], -1.0, 1.0))))
        orient_err_deg = max(tilt_z_deg, tilt_y_deg)

        # Panel bottom Z (lowest corner along Z)
        half = np.array([PANEL_WIDTH / 2.0, PANEL_THICKNESS / 2.0, PANEL_HEIGHT / 2.0])
        corners_local = np.array([[sx, sy, sz] for sx in (-half[0], half[0]) for sy in (-half[1], half[1]) for sz in (-half[2], half[2])])
        corners_world = p_pos + p_rot.apply(corners_local)
        panel_bottom_z = float(corners_world[:, 2].min())
        bottom_gap = panel_bottom_z - PANEL_SEATING_Z

        x_err = abs(float(p_pos[0]) - float(PANEL_FINAL_POS[0]))
        y_err = abs(float(p_pos[1]) - float(PANEL_FINAL_POS[1]))
        rail_contact = self.is_in_contact("FormworkPanel", "BottomSeatingRail", SUPPORT_CONTACT_RECENCY_S)
        seated_geom = (
            x_err <= SUPPORT_MAX_X_ERR_M
            and y_err <= SUPPORT_MAX_Y_ERR_M
            and (-0.006 <= bottom_gap <= SUPPORT_MAX_BOTTOM_GAP_M)
            and orient_err_deg <= SUPPORT_MAX_TILT_DEG
        )
        # Require BOTH seated bay geometry AND active PhysX contact with BottomSeatingRail
        self.load_supported = bool(seated_geom and rail_contact)

        # Check actual simulated catch positions against engagedPos AND panel pocket containment
        catches_closed_phys = True
        for path in TIP_CATCH_PRIMS:
            cprim = self.stage.GetPrimAtPath(path)
            engaged_pos = np.array(cprim.GetAttribute("restraint:engagedPos").Get(), dtype=float)
            c_pos = np.array(self.xform_cache.GetLocalToWorldTransform(cprim).ExtractTranslation(), dtype=float)
            if float(np.linalg.norm(c_pos - engaged_pos)) > CATCH_POS_TOL_M:
                catches_closed_phys = False

        panel_front_y = float(corners_world[:, 1].max())
        panel_back_y = float(corners_world[:, 1].min())
        inside_pocket = (panel_back_y >= 0.025) and (panel_front_y <= 0.098)
        self.restraint_engaged = bool(self.load_supported and catches_closed_phys and inside_pocket)

        fix_prim = self.stage.GetPrimAtPath(FIXTURE_PRIM)
        fix_prim.GetAttribute("safety:loadSupported").Set(self.load_supported)
        fix_prim.GetAttribute("safety:restraintEngaged").Set(self.restraint_engaged)

        self.support_evidence = {
            "x_err_m": round(x_err, 4),
            "y_err_m": round(y_err, 4),
            "bottom_gap_m": round(bottom_gap, 4),
            "orient_err_deg": round(orient_err_deg, 3),
            "rail_contact": rail_contact,
            "catches_closed_phys": catches_closed_phys,
            "inside_pocket": inside_pocket,
            "load_supported": self.load_supported,
            "restraint_engaged": self.restraint_engaged,
        }

    # --- Physics-Grounded Vacuum Attach / Interlocked Release / Separate Fault ---
    def evaluate_vacuum_contact(self) -> tuple[bool, dict]:
        self.xform_cache.Clear()
        panel_prim = self.stage.GetPrimAtPath(PANEL_PRIM)
        panel_tf = self.xform_cache.GetLocalToWorldTransform(panel_prim)
        p_pos, p_rot = gf_tf_to_pos_rot(panel_tf)

        anchor_tf = self.xform_cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(GRIPPER_ANCHOR))
        _, g_rot = gf_tf_to_pos_rot(anchor_tf)

        # Normal alignment: gripper +Z must oppose panel outer face normal (+Y_panel)
        grip_z_world = g_rot.apply([0.0, 0.0, 1.0])
        panel_outer_normal = p_rot.apply([0.0, 1.0, 0.0])
        cos_align = float(np.clip(np.dot(grip_z_world, -panel_outer_normal), -1.0, 1.0))
        normal_err_deg = float(np.rad2deg(np.arccos(cos_align)))

        cup_gaps = []
        cups_in_bounds = True
        for i in range(1, 5):
            cup_tf = self.xform_cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(f"{GRIPPER_PRIM}/Cup_{i}_Tip"))
            cup_w = np.array(cup_tf.ExtractTranslation(), dtype=float)
            cup_local = p_rot.inv().apply(cup_w - p_pos)
            gap = float(cup_local[1] - PANEL_THICKNESS / 2.0)
            cup_gaps.append(gap)
            if abs(float(cup_local[0])) > (PANEL_WIDTH / 2.0 - 0.03) or abs(float(cup_local[2])) > (PANEL_HEIGHT / 2.0 - 0.03):
                cups_in_bounds = False

        max_gap = float(max(cup_gaps))
        min_gap = float(min(cup_gaps))
        mean_abs_gap = float(np.mean(np.abs(cup_gaps)))
        physx_contact = self.is_in_contact("vacuum_gripper", "FormworkPanel", VACUUM_CONTACT_RECENCY_S)

        ok = (
            cups_in_bounds
            and (min_gap >= VACUUM_MIN_CUP_GAP_M)
            and (max_gap <= VACUUM_MAX_CUP_GAP_M)
            and (mean_abs_gap <= VACUUM_MAX_MEAN_GAP_M)
            and (normal_err_deg <= VACUUM_MAX_NORMAL_ERR_DEG)
            and physx_contact
        )
        diag = {
            "cups_in_bounds": cups_in_bounds,
            "cup_gaps_mm": [round(g * 1000.0, 2) for g in cup_gaps],
            "mean_abs_gap_mm": round(mean_abs_gap * 1000.0, 2),
            "normal_err_deg": round(normal_err_deg, 3),
            "physx_contact": physx_contact,
            "ok": ok,
        }
        return ok, diag

    def attach_vacuum(self) -> tuple[bool, dict]:
        self._ensure_playing()
        if self.vacuum_attached:
            return True, {"already_attached": True}
        ok, diag = self.evaluate_vacuum_contact()
        if not ok:
            print(f"[Vacuum] ATTACH REFUSED (cup contact/alignment check failed): {diag}", flush=True)
            return False, diag

        g_prim = self.stage.GetPrimAtPath(GRIPPER_PRIM)
        p_prim = self.stage.GetPrimAtPath(PANEL_PRIM)
        self.xform_cache.Clear()
        tf_grip = self.xform_cache.GetLocalToWorldTransform(g_prim)
        tf_panel = self.xform_cache.GetLocalToWorldTransform(p_prim)
        rel = tf_panel * tf_grip.GetInverse()
        rel_pos = rel.ExtractTranslation()
        rel_rot = rel.ExtractRotationQuat()
        rel_rotf = Gf.Quatf(float(rel_rot.GetReal()), Gf.Vec3f(*[float(c) for c in rel_rot.GetImaginary()]))

        joint = UsdPhysics.FixedJoint.Define(self.stage, VACUUM_JOINT_PATH)
        joint.CreateBody0Rel().SetTargets([GRIPPER_PRIM])
        joint.CreateBody1Rel().SetTargets([PANEL_PRIM])
        joint.CreateLocalPos0Attr(Gf.Vec3f(float(rel_pos[0]), float(rel_pos[1]), float(rel_pos[2])))
        joint.CreateLocalRot0Attr(rel_rotf)
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0))

        self.vacuum_attached = True
        g_prim.GetAttribute("safety:vacuumAttached").Set(True)
        self.peak_vacuum_demand = {"pull_n": 0.0, "shear_n": 0.0, "moment_nm": 0.0, "ratio": 0.0}
        self.print_status(f"Vacuum ATTACHED (mean_gap={diag['mean_abs_gap_mm']}mm, align={diag['normal_err_deg']}deg)")
        return True, diag

    def release_vacuum(self) -> tuple[bool, dict]:
        """Normal handover release: BLOCKED unless simulated loadSupported & restraintEngaged are True."""
        if not self.vacuum_attached:
            return True, {"already_released": True}
        self.xform_cache.Clear()
        self.update_restraint_evidence()
        if not (self.load_supported and self.restraint_engaged):
            print(
                f"[Interlock] Normal vacuum release REFUSED: loadSupported={self.load_supported}, "
                f"restraintEngaged={self.restraint_engaged} | evidence={self.support_evidence}",
                flush=True,
            )
            return False, dict(self.support_evidence)

        if self.stage.GetPrimAtPath(VACUUM_JOINT_PATH).IsValid():
            self.stage.RemovePrim(VACUUM_JOINT_PATH)
        self.vacuum_attached = False
        self.stage.GetPrimAtPath(GRIPPER_PRIM).GetAttribute("safety:vacuumAttached").Set(False)
        self.print_status("Vacuum RELEASED (interlock verified)")
        return True, dict(self.support_evidence)

    def inject_vacuum_loss_fault(self, reason: str = "intentional_s5"):
        """Separate intentional vacuum-loss fault path (S5); never used for normal release."""
        if self.stage.GetPrimAtPath(VACUUM_JOINT_PATH).IsValid():
            self.stage.RemovePrim(VACUUM_JOINT_PATH)
        self.vacuum_attached = False
        self.stage.GetPrimAtPath(GRIPPER_PRIM).GetAttribute("safety:vacuumAttached").Set(False)
        self.print_status(f"FAULT S5 Vacuum Loss ({reason})")

    # --- Staged Motion Control (strictly physics simulation time) ---
    def queue_stages(self, stage_names: list[str], label: str = ""):
        self._ensure_playing()
        self.stage_queue = list(stage_names)
        self.active_stage = None
        self.active_goal_deg = None
        self.last_move_status = "RUNNING"
        self._start_next_stage()
        if label:
            print(f"[TM20S Layout {LAYOUT}] Queued {label}: {stage_names}", flush=True)

    def _start_next_stage(self):
        if not self.stage_queue:
            self.active_stage = None
            self.active_goal_deg = None
            self.active_goal_tip_pos = None
            self.active_goal_tip_rot = None
            self.settle_start_sim_t = None
            self.last_move_status = "COMPLETED"
            return
        name = self.stage_queue.pop(0)
        self.active_stage = name
        self.active_goal_deg = STAGES_DEG[name].copy()
        self.active_goal_tip_pos, self.active_goal_tip_rot = fk_tip_pose(self.active_goal_deg)
        self.stage_start_sim_t = self.get_sim_time()
        self.settle_start_sim_t = None
        print(f"  -> Stage [{name}] started at sim_t={self.stage_start_sim_t:.2f}s", flush=True)

    def _write_commanded(self):
        for i in range(6):
            lo, hi = JOINT_LIMITS_DEG[i]
            self.commanded_deg[i] = float(np.clip(self.commanded_deg[i], lo, hi))
            self.drive_attrs[i].Set(float(self.commanded_deg[i]))

    def emergency_freeze(self, reason: str = "manual_stop"):
        """Immediately halt queued stages and hold current measured joint pose."""
        self.stage_queue.clear()
        self.active_stage = None
        self.active_goal_deg = None
        self.active_goal_tip_pos = None
        self.active_goal_tip_rot = None
        self.settle_start_sim_t = None
        self.commanded_deg = self.measured_deg.copy()
        self._write_commanded()
        self.last_move_status = "STOPPED"
        self.print_status(f"FREEZE ({reason})")

    def _get_camera_floor_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Return unit (forward_xy, right_xy) vectors on the floor plane matching active viewport camera."""
        cam_path = str(self.viewport.camera_path) if self.viewport is not None else CAMERA_PATH
        cam_prim = self.stage.GetPrimAtPath(cam_path)
        if not cam_prim.IsValid():
            return np.array([0.0, -1.0]), np.array([1.0, 0.0])
        self.xform_cache.Clear()
        _, cam_rot = gf_tf_to_pos_rot(self.xform_cache.GetLocalToWorldTransform(cam_prim))
        fwd3 = cam_rot.apply([0.0, 0.0, -1.0])
        right3 = cam_rot.apply([1.0, 0.0, 0.0])
        fwd2 = np.array([fwd3[0], fwd3[1]], dtype=float)
        if np.linalg.norm(fwd2) < 0.15:
            # Top-down camera: use camera +Y projected to floor as forward
            up3 = cam_rot.apply([0.0, 1.0, 0.0])
            fwd2 = np.array([up3[0], up3[1]], dtype=float)
        fwd2 /= max(float(np.linalg.norm(fwd2)), 1e-6)
        right2 = np.array([right3[0], right3[1]], dtype=float)
        if np.linalg.norm(right2) < 0.15:
            right2 = np.array([fwd2[1], -fwd2[0]], dtype=float)
        right2 /= max(float(np.linalg.norm(right2)), 1e-6)
        return fwd2, right2

    def _apply_worker_pose(self):
        if not self.worker_prim.IsValid():
            return
        xf = UsdGeom.Xformable(self.worker_prim)
        q = Rotation.from_euler("z", self.worker_yaw_deg, degrees=True).as_quat()
        qf = Gf.Quatf(float(q[3]), Gf.Vec3f(float(q[0]), float(q[1]), float(q[2])))
        for op in xf.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                op.Set(Gf.Vec3d(float(self.worker_xy[0]), float(self.worker_xy[1]), 0.0))
            elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                op.Set(qf)

    def set_worker_reaching(self, reaching: bool):
        """Toggle worker right arm between relaxed carry and forward twist-and-fix reach."""
        self.worker_reaching = bool(reaching)
        x_off = -0.04
        if reaching:
            arm_poses = {
                "RightUpperArm": ((x_off + 0.08, -0.255, 1.32), (0.0, -52.0, 0.0)),
                "RightForearm": ((x_off + 0.28, -0.255, 1.24), (0.0, -86.0, 0.0)),
                "RightHand": ((x_off + 0.44, -0.255, 1.24), (0.0, 0.0, 0.0)),
                "FixingTool": ((x_off + 0.49, -0.255, 1.27), (0.0, 0.0, 0.0)),
            }
        else:
            arm_poses = {
                "RightUpperArm": ((x_off + 0.02, -0.255, 1.31), (0.0, -15.0, 0.0)),
                "RightForearm": ((x_off + 0.16, -0.255, 1.12), (0.0, -72.0, 0.0)),
                "RightHand": ((x_off + 0.31, -0.255, 1.15), (0.0, 0.0, 0.0)),
                "FixingTool": ((x_off + 0.36, -0.255, 1.18), (0.0, 0.0, 0.0)),
            }
        for seg_name, (pos, rpy) in arm_poses.items():
            prim = self.stage.GetPrimAtPath(f"/World/Worker/{seg_name}")
            if not prim.IsValid():
                continue
            xf = UsdGeom.Xformable(prim)
            q = Rotation.from_euler("xyz", rpy, degrees=True).as_quat()
            qf = Gf.Quatf(float(q[3]), Gf.Vec3f(float(q[0]), float(q[1]), float(q[2])))
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    op.Set(Gf.Vec3d(*pos))
                elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                    op.Set(qf)
        print(f"[Worker] Posture -> {'REACH (twist-and-fix)' if reaching else 'STANDBY (walk/wait)'}", flush=True)

    def reset_worker_pose(self):
        self.worker_xy = self.worker_init_xy.copy()
        self.worker_yaw_deg = self.worker_init_yaw_deg
        self._apply_worker_pose()
        self.set_worker_reaching(False)
        print(f"[Worker] Reset to initial waiting zone: xy={self.worker_xy.round(2)} yaw={self.worker_yaw_deg:.1f} deg", flush=True)

    def cycle_camera(self, step_dir: int):
        if self.viewport is None:
            return
        self._camera_idx = (self._camera_idx + step_dir) % len(self._camera_names)
        name = self._camera_names[self._camera_idx]
        self.viewport.camera_path = CAMERA_MAP[name]
        print(f"[Camera] Main viewport -> {name} ({CAMERA_MAP[name]})", flush=True)

    def cycle_pip_camera(self, step_dir: int = +1):
        if self.pip_viewport is None:
            return
        self._pip_camera_idx = (self._pip_camera_idx + step_dir) % len(self._camera_names)
        name = self._camera_names[self._pip_camera_idx]
        self.pip_viewport.camera_path = CAMERA_MAP[name]
        print(f"[Camera] Secondary camera window -> {name} ({CAMERA_MAP[name]})", flush=True)

    def apply_cartesian_twist(self, v_world: np.ndarray, w_world: np.ndarray, sim_dt: float) -> bool:
        """Real-time Damped Least-Squares Cartesian velocity IK for Xbox Right Stick + RT/RB."""
        twist = np.concatenate([v_world, w_world]).astype(float)
        if float(np.linalg.norm(twist)) < 1e-6:
            return False
        tip, _, J = fk_jacobian_tip(self.commanded_deg)
        # Prevent pushing gripper below safe floor height (0.10 m)
        if tip[2] <= 0.10 and v_world[2] < 0.0:
            twist[2] = 0.0
        lam = 0.06
        dq_rad_s = J.T @ np.linalg.solve(J @ J.T + (lam * lam) * np.eye(6), twist)
        dq_deg_s = np.rad2deg(dq_rad_s)
        max_rate = 45.0
        peak = float(np.max(np.abs(dq_deg_s)))
        if peak > max_rate:
            dq_deg_s *= (max_rate / peak)
        next_q = self.commanded_deg + dq_deg_s * sim_dt
        for i in range(6):
            lo, hi = JOINT_LIMITS_DEG[i]
            next_q[i] = float(np.clip(next_q[i], lo, hi))
        next_tip, _ = fk_tip_pose(next_q)
        if next_tip[2] < 0.10 and next_tip[2] < tip[2]:
            return False
        self.commanded_deg = next_q
        self._write_commanded()
        return True

    def apply_xbox_state(self, st: xb.XboxState, sim_dt: float) -> bool:
        """Process one Xbox controller poll: Left side -> Worker & Camera; Right side -> TM20S Robot."""
        if not st.connected:
            return False

        # Start button toggles Play/Pause even when paused
        if st.just_pressed(xb.BTN_START):
            if self.timeline.is_playing():
                self.timeline.pause()
                print("[Xbox] Timeline PAUSED.", flush=True)
            else:
                self.timeline.play()
                print("[Xbox] Timeline PLAYING.", flush=True)

        # D-Pad Left / Right cycles cameras anytime
        if st.just_pressed(xb.BTN_DPAD_RIGHT):
            self.cycle_camera(+1)
        elif st.just_pressed(xb.BTN_DPAD_LEFT):
            self.cycle_camera(-1)

        # D-Pad Up / Down toggles worker reach posture
        if st.just_pressed(xb.BTN_DPAD_UP):
            self.set_worker_reaching(False)
        elif st.just_pressed(xb.BTN_DPAD_DOWN):
            self.set_worker_reaching(True)

        # L3 resets worker to waiting zone
        if st.just_pressed(xb.BTN_LEFT_THUMB):
            self.reset_worker_pose()

        # R3 toggles Right Stick between Cartesian XY translation and Pitch/Yaw orientation
        if st.just_pressed(xb.BTN_RIGHT_THUMB):
            self.right_stick_rotate_mode = not self.right_stick_rotate_mode
            mode_str = "ROTATE (Pitch/Yaw)" if self.right_stick_rotate_mode else "TRANSLATE (X/Y)"
            print(f"[Xbox] Right Stick mode -> {mode_str}", flush=True)

        # Right-side action buttons: A (Vacuum), Back+A (Fault S5), Y (Restraint), X (Next Step), B (Stop / Home)
        if st.just_pressed(xb.BTN_A):
            if st.is_down(xb.BTN_BACK):
                self.inject_vacuum_loss_fault("xbox_Back_A")
            elif self.vacuum_attached:
                self.release_vacuum()
            else:
                self.attach_vacuum()
        if st.just_pressed(xb.BTN_Y):
            self.set_restraint_latches(not self.latches_commanded_closed)
        if st.just_pressed(xb.BTN_X):
            seq_name = self._cycle_order[self._cycle_step_idx]
            self._cycle_step_idx = (self._cycle_step_idx + 1) % len(self._cycle_order)
            self.queue_stages(STAGE_SEQUENCES[seq_name], label=f"Xbox X -> {seq_name}")
        if st.just_pressed(xb.BTN_B):
            if self.active_goal_deg is not None or self.stage_queue:
                self.emergency_freeze("xbox_B")
            else:
                if abs(float(self.measured_deg[0] - STAGES_DEG["I3_Seat"][0])) < 60.0:
                    self.queue_stages(STAGE_SEQUENCES["I7 Retract Home"], label="Xbox B -> I7 Retract Home")
                else:
                    self.queue_stages(["Home"], label="Xbox B -> Home")
                self._cycle_step_idx = 0

        if sim_dt <= 0.0:
            return False

        fwd2, right2 = self._get_camera_floor_axes()
        fine_scale = 1.0 - 0.68 * st.lt  # LT scales smoothly from 1.0x down to 0.32x fine speed

        # --- LEFT STICK: Worker walking / turn-in-place ---
        if abs(st.lx) > 1e-4 or abs(st.ly) > 1e-4:
            self._ensure_playing()
            if st.is_down(xb.BTN_LB):
                # Turn in place (LB + Left Stick X)
                self.worker_yaw_deg = (self.worker_yaw_deg - st.lx * 110.0 * fine_scale * sim_dt + 180.0) % 360.0 - 180.0
            else:
                move2 = (fwd2 * st.ly + right2 * st.lx) * (1.10 * fine_scale * sim_dt)
                self.worker_xy[0] = float(np.clip(self.worker_xy[0] + move2[0], -2.40, 2.40))
                self.worker_xy[1] = float(np.clip(self.worker_xy[1] + move2[1], 0.22, 3.05))
                if float(np.linalg.norm(move2)) > 1e-4:
                    desired_yaw = float(np.rad2deg(np.arctan2(move2[1], move2[0])))
                    err_yaw = (desired_yaw - self.worker_yaw_deg + 180.0) % 360.0 - 180.0
                    max_turn = 240.0 * sim_dt
                    self.worker_yaw_deg += float(np.clip(err_yaw, -max_turn, max_turn))
            self._apply_worker_pose()

        # --- RIGHT STICK + RT / RB: Robot TM20S Cartesian IK ---
        vz_cmd = (0.28 * st.rt - (0.24 if st.is_down(xb.BTN_RB) else 0.0)) * fine_scale
        has_right_input = (abs(st.rx) > 1e-4) or (abs(st.ry) > 1e-4) or (abs(vz_cmd) > 1e-4)
        if has_right_input:
            self._ensure_playing()
            self.stage_queue.clear()
            self.active_stage = None
            self.active_goal_deg = None
            self.last_move_status = "XBOX_MANUAL"

            v_world = np.array([0.0, 0.0, vz_cmd], dtype=float)
            w_world = np.zeros(3, dtype=float)
            if self.right_stick_rotate_mode:
                # Pitch around camera-right axis + Yaw around world +Z
                pitch_rate = np.deg2rad(50.0 * st.ry * fine_scale)
                yaw_rate = np.deg2rad(-60.0 * st.rx * fine_scale)
                w_world = np.array([right2[0] * pitch_rate, right2[1] * pitch_rate, yaw_rate], dtype=float)
            else:
                v_xy = (fwd2 * st.ry + right2 * st.rx) * (0.32 * fine_scale)
                v_world[0] = float(v_xy[0])
                v_world[1] = float(v_xy[1])
            self.apply_cartesian_twist(v_world, w_world, sim_dt)
            return True
        return False

    def print_status(self, label: str):
        cmd_s = ", ".join(f"{v:+.1f}" for v in self.commanded_deg)
        meas_s = ", ".join(f"{v:+.1f}" for v in self.measured_deg)
        max_e = float(np.max(np.abs(self.measured_deg - self.commanded_deg)))
        print(
            f"[TM20S Layout {LAYOUT} | {label}] sim_t={self.get_sim_time():.2f}s "
            f"Vac={'ON' if self.vacuum_attached else 'OFF'} Sup={self.load_supported} Rest={self.restraint_engaged} "
            f"max_err={max_e:.2f}deg | cmd=[{cmd_s}] meas=[{meas_s}]",
            flush=True,
        )

    def _on_key_event(self, event, *args, **kwargs):
        etype = event.type
        key = event.input
        if etype == carb.input.KeyboardEventType.KEY_PRESS:
            self.pressed.add(key)
            if key in SELECT_JOINT_KEYS:
                self.selected_joint = SELECT_JOINT_KEYS[key]
                self.print_status(f"Selected J{self.selected_joint + 1}")
            elif key in SEQUENCE_KEYS:
                seq_name = SEQUENCE_KEYS[key]
                self.queue_stages(STAGE_SEQUENCES[seq_name], label=seq_name)
            elif key in (KI.KEY_0, KI.BACKSPACE):
                # Safe retract if currently near the fixing bay; direct Home if near pickup side
                if abs(float(self.measured_deg[0] - STAGES_DEG["I3_Seat"][0])) < 60.0:
                    self.queue_stages(STAGE_SEQUENCES["I7 Retract Home"], label="I7 Retract Home")
                else:
                    self.queue_stages(["Home"], label="Home (Above Pickup)")
            elif key == KI.G:
                if self.vacuum_attached:
                    self.release_vacuum()
                else:
                    self.attach_vacuum()
            elif key == KI.T:
                self.set_restraint_latches(not self.latches_commanded_closed)
            elif key == KI.V:
                self.inject_vacuum_loss_fault("manual_key_V")
            elif key == KI.C:
                self.cycle_pip_camera(+1)
            elif key == KI.H:
                print(HELP_TEXT, flush=True)
                self.print_status("Current")
        elif etype == carb.input.KeyboardEventType.KEY_RELEASE:
            self.pressed.discard(key)
        return True

    def step(self):
        """Advance controller by physics simulation delta time (never wall-clock)."""
        sim_t = self.get_sim_time()
        if self._prev_sim_t is None or sim_t < self._prev_sim_t:
            self._prev_sim_t = sim_t
            sim_dt = 0.0
        else:
            sim_dt = min(sim_t - self._prev_sim_t, 0.05)
            self._prev_sim_t = sim_t

        self.read_measured_state(sim_dt)

        # 0. Xbox controller polling (Left = Worker & Camera, Right = TM20S Robot)
        xbox_drove_robot = False
        if self.xbox is not None:
            xb_state = self.xbox.poll()
            xbox_drove_robot = self.apply_xbox_state(xb_state, sim_dt)

        if not self.timeline.is_playing() or sim_dt <= 0.0 or xbox_drove_robot:
            return

        # 1. Manual keyboard jogging (cancels queued stages immediately)
        if self.pressed:
            fine = (KI.LEFT_SHIFT in self.pressed) or (KI.RIGHT_SHIFT in self.pressed)
            jog_rate = JOG_FINE_RATE_DEG_S if fine else JOG_RATE_DEG_S
            delta = np.zeros(6, dtype=float)
            for key, (j_idx, direction) in DIRECT_JOG_KEYS.items():
                if key in self.pressed:
                    delta[j_idx] += direction * jog_rate * sim_dt
            if (KI.RIGHT in self.pressed) or (KI.EQUAL in self.pressed):
                delta[self.selected_joint] += jog_rate * sim_dt
            if (KI.LEFT in self.pressed) or (KI.MINUS in self.pressed):
                delta[self.selected_joint] -= jog_rate * sim_dt
            if np.any(delta != 0.0):
                self._ensure_playing()
                self.stage_queue.clear()
                self.active_stage = None
                self.active_goal_deg = None
                self.last_move_status = "MANUAL"
                self.commanded_deg += delta
                self._write_commanded()
                return

        # 2. Active staged trajectory driven strictly by sim_dt and verified by measured state
        if self.active_goal_deg is not None:
            diff_cmd = self.active_goal_deg - self.commanded_deg
            max_cmd_diff = float(np.max(np.abs(diff_cmd)))
            max_step = RAMP_RATE_DEG_S * sim_dt
            if max_cmd_diff > 1e-4:
                if max_cmd_diff <= max_step:
                    self.commanded_deg = self.active_goal_deg.copy()
                else:
                    self.commanded_deg += diff_cmd * (max_step / max_cmd_diff)
                self._write_commanded()
                ramp_done = max_cmd_diff <= max_step
            else:
                ramp_done = True

            joint_pos_err = float(np.max(np.abs(self.measured_deg - self.active_goal_deg)))
            joint_vel_max = float(np.max(np.abs(self.measured_vel_deg_s)))
            grip_pos_err = float(np.linalg.norm(self.measured_gripper_pos - self.active_goal_tip_pos))
            grip_rot_err = rot_error_deg(self.measured_gripper_rot, self.active_goal_tip_rot)

            in_tol = (
                ramp_done
                and joint_pos_err <= SETTLE_JOINT_POS_TOL_DEG
                and joint_vel_max <= SETTLE_JOINT_VEL_TOL_DEG_S
                and grip_pos_err <= SETTLE_GRIPPER_POS_TOL_M
                and grip_rot_err <= SETTLE_GRIPPER_ROT_TOL_DEG
            )

            if in_tol:
                if self.settle_start_sim_t is None:
                    self.settle_start_sim_t = sim_t
                elif (sim_t - self.settle_start_sim_t) >= SETTLE_WINDOW_S:
                    stage_name = self.active_stage
                    self.last_move_diagnostics[stage_name] = {
                        "status": "SETTLED",
                        "elapsed_sim_s": round(sim_t - self.stage_start_sim_t, 3),
                        "max_joint_err_deg": round(joint_pos_err, 4),
                        "max_joint_vel_deg_s": round(joint_vel_max, 4),
                        "gripper_pos_err_mm": round(grip_pos_err * 1000.0, 2),
                        "gripper_rot_err_deg": round(grip_rot_err, 3),
                    }
                    print(
                        f"  [SETTLED {stage_name}] t={sim_t:.2f}s "
                        f"j_err={joint_pos_err:.3f}deg j_vel={joint_vel_max:.3f}deg/s "
                        f"tip_err={grip_pos_err*1000:.2f}mm/{grip_rot_err:.2f}deg",
                        flush=True,
                    )
                    self._start_next_stage()
            else:
                self.settle_start_sim_t = None
                if (sim_t - self.stage_start_sim_t) >= STAGE_TIMEOUT_S:
                    stage_name = self.active_stage
                    diag = {
                        "status": "FAILED_TIMEOUT",
                        "sim_t": round(sim_t, 3),
                        "elapsed_sim_s": round(sim_t - self.stage_start_sim_t, 3),
                        "commanded_deg": np.round(self.commanded_deg, 3).tolist(),
                        "measured_deg": np.round(self.measured_deg, 3).tolist(),
                        "max_joint_err_deg": round(joint_pos_err, 4),
                        "max_joint_vel_deg_s": round(joint_vel_max, 4),
                        "gripper_pos_err_mm": round(grip_pos_err * 1000.0, 2),
                        "gripper_rot_err_deg": round(grip_rot_err, 3),
                        "recent_contacts": self.recent_contacts(1.0),
                    }
                    self.last_move_diagnostics[stage_name] = diag
                    print(f"  [TIMEOUT FAIL {stage_name}] Freezing target at measured pose! {diag}", flush=True)
                    # Fail safely: freeze commanded target at current measured joints
                    self.commanded_deg = self.measured_deg.copy()
                    self._write_commanded()
                    self.stage_queue.clear()
                    self.active_stage = None
                    self.active_goal_deg = None
                    self.last_move_status = "FAILED_TIMEOUT"


# ---------------------------------------------------------------------------
# Stage Validation & Modes
# ---------------------------------------------------------------------------
stage = omni.usd.get_context().get_stage()
for required in [
    ARM + "/link_6/flange",
    GRIPPER_ANCHOR,
    ARM + "/link_3/ArmLiDAR/SensorFrame",
    ARM + "/link_6/WristDepthCamera/Camera",
    PANEL_PRIM,
    "/World/Site/RebarCage",
    FIXTURE_PRIM,
    "/World/Worker/FootMidpoint",
]:
    assert stage.GetPrimAtPath(required).IsValid(), f"Missing required prim: {required}"

viewport = get_active_viewport()
viewport.camera_path = CAMERA_PATH
pip_window = None
pip_viewport = None
if ENABLE_PIP:
    pip_window = create_viewport_window(
        name=f"Robot Camera ({PIP_CAMERA_NAME})",
        width=480,
        height=300,
        position_x=24,
        position_y=64,
        camera_path=Sdf.Path(PIP_CAMERA_PATH),
    )
    if pip_window is not None:
        pip_viewport = pip_window.viewport_api
        pip_viewport.set_texture_resolution((640, 360))
        print(f"[Camera] Opened live secondary camera window -> {PIP_CAMERA_NAME} ({PIP_CAMERA_PATH})", flush=True)
timeline = omni.timeline.get_timeline_interface()


class CycleCameraRecorder:
    """Renders camera frames directly from the active Isaac Sim viewport render product
    into an MP4 replay video + milestone keyframe PNGs during --regression.
    """
    def __init__(self, vp, camera_name: str, camera_path: str, fps: float = 15.0, resolution=(1280, 720)):
        import cv2
        import omni.replicator.core as rep

        self._cv2 = cv2
        self._rep = rep
        self.fps = float(fps)
        self.interval_s = 1.0 / self.fps
        self.camera_name = camera_name
        self.resolution = resolution
        self.last_capture_t = -1e9
        self.frame_count = 0
        self.keyframes_saved: list[str] = []

        REPLAY_DIR.mkdir(parents=True, exist_ok=True)
        self.video_path = REPLAY_DIR / f"Layout{LAYOUT}_{camera_name}.mp4"
        self.keyframes_dir = REPLAY_DIR / f"Layout{LAYOUT}_{camera_name}_keyframes"
        self.keyframes_dir.mkdir(parents=True, exist_ok=True)

        vp.camera_path = camera_path
        vp.set_texture_resolution(resolution)
        self._rp_path = vp.get_render_product_path()
        self._annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self._annot.attach([self._rp_path])
        self._writer = None
        print(f"[Render] Attached RGB annotator to {camera_path} ({resolution[0]}x{resolution[1]} @ {fps:.0f} FPS)", flush=True)

    def _grab_bgr(self, ctrl: FormworkController, label: str = ""):
        data = self._annot.get_data()
        if data is None or getattr(data, "size", 0) == 0:
            return None
        rgba = np.asarray(data, dtype=np.uint8)
        if rgba.ndim != 3 or rgba.shape[2] < 3:
            return None
        bgr = self._cv2.cvtColor(rgba[:, :, :3], self._cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]

        # Clean translucent top status HUD bar
        overlay = bgr.copy()
        self._cv2.rectangle(overlay, (0, 0), (w, 42), (18, 22, 28), -1)
        bgr = self._cv2.addWeighted(overlay, 0.72, bgr, 0.28, 0.0)
        stage_lbl = label or ctrl.active_stage or ctrl.last_move_status
        max_err = float(np.max(np.abs(ctrl.measured_deg - ctrl.commanded_deg)))
        hud = (
            f"Layout {LAYOUT} | Cam: {self.camera_name} | t={ctrl.get_sim_time():5.2f}s | "
            f"Stage: {stage_lbl} | Vac:{'ON' if ctrl.vacuum_attached else 'OFF'} "
            f"Sup:{int(ctrl.load_supported)} Rest:{int(ctrl.restraint_engaged)} | j_err={max_err:.2f} deg"
        )
        self._cv2.putText(bgr, hud, (14, 27), self._cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 242, 248), 1, self._cv2.LINE_AA)
        return bgr

    def maybe_capture(self, ctrl: FormworkController, keyframe_name: str | None = None):
        sim_t = ctrl.get_sim_time()
        if keyframe_name is None and (sim_t - self.last_capture_t) < self.interval_s:
            return
        bgr = self._grab_bgr(ctrl, label=keyframe_name or "")
        if bgr is None:
            return
        h, w = bgr.shape[:2]
        if self._writer is None:
            fourcc = self._cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = self._cv2.VideoWriter(str(self.video_path), fourcc, self.fps, (w, h))
        self._writer.write(bgr)
        self.frame_count += 1
        self.last_capture_t = sim_t
        if keyframe_name is not None:
            kf_path = self.keyframes_dir / f"{keyframe_name}.png"
            self._cv2.imwrite(str(kf_path), bgr)
            self.keyframes_saved.append(str(kf_path.relative_to(ROOT).as_posix()))

    def close(self) -> dict:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._annot is not None:
            self._annot.detach([self._rp_path])
            self._annot = None
        print(f"[Render] Saved {self.frame_count} frames -> {self.video_path} (+ {len(self.keyframes_saved)} keyframes)", flush=True)
        return {
            "camera": self.camera_name,
            "cameraPath": CAMERA_PATH,
            "videoPath": str(self.video_path.relative_to(ROOT).as_posix()),
            "frameCount": self.frame_count,
            "fps": self.fps,
            "keyframes": self.keyframes_saved,
        }


def run_smoke_test():
    """Quick smoke test ONLY: checks loading, 6 DOFs, 3 s Home hold, stationary panel drift, and renders.
    Does NOT validate the pick-rotate-place cycle; use --regression for full-cycle validation.
    """
    from importlib.metadata import version

    sim_version = version("isaacsim")
    print(f"[SMOKE TEST] Isaac Sim: {sim_version} | Layout: {LAYOUT} | Scene: {SCENE.name}", flush=True)

    viewport.set_texture_resolution((1280, 720))
    for _ in range(30):
        app.update()

    SimulationManager.setup_simulation(dt=1 / 60, device="cpu")
    timeline.set_end_time(60.0)
    timeline.play()
    for _ in range(120):
        app.update()
        if timeline.is_playing() and SimulationManager.get_physics_simulation_view() is not None:
            break

    sim = SimulationManager.get_physics_simulation_view()
    arm = sim.create_articulation_view(ARM + "/link_0")
    print("[SMOKE TEST] Articulations, DOFs:", arm.count, arm.max_dofs, flush=True)
    assert arm.count == 1 and arm.max_dofs == 6

    target = np.array([
        stage.GetAttributeAtPath(f"{ARM}/Joints/joint_{i}.drive:angular:physics:targetPosition").Get()
        for i in range(1, 7)
    ])
    xform_cache = UsdGeom.XformCache()
    panel_prim = stage.GetPrimAtPath(PANEL_PRIM)
    panel_start = np.array(xform_cache.GetLocalToWorldTransform(panel_prim).ExtractTranslation())

    for _ in range(300):
        app.update()
        if SimulationManager.get_simulation_time() >= 3.0:
            break

    positions = arm.get_dof_positions()
    if hasattr(positions, "numpy"):
        positions = positions.numpy()
    actual = np.rad2deg(positions[0])
    elapsed = SimulationManager.get_simulation_time()
    max_error = float(np.max(np.abs(actual - target)))

    xform_cache.Clear()
    panel_end = np.array(xform_cache.GetLocalToWorldTransform(panel_prim).ExtractTranslation())
    panel_drift = float(np.linalg.norm(panel_end - panel_start))
    print(f"[SMOKE TEST] elapsed={elapsed:.2f}s max_joint_err={max_error:.4f}deg panel_drift={panel_drift:.5f}m", flush=True)

    captures = [
        ("/World/Cameras/Overview", ROOT / f"scenes/{IMG_PREFIX}-Overview.png"),
        ("/World/Cameras/TopDown", ROOT / f"scenes/{IMG_PREFIX}-TopDown.png"),
        ("/World/Cameras/FixingZoneCloseUp", ROOT / f"scenes/{IMG_PREFIX}-CloseUp.png"),
    ]
    for cam_path, image in captures:
        viewport.camera_path = cam_path
        for _ in range(15):
            app.update()
        previous = image.stat().st_mtime_ns if image.exists() else None
        capture_viewport_to_file(viewport, file_path=str(image))
        for _ in range(20):
            app.update()
        assert image.is_file() and image.stat().st_mtime_ns != previous, f"Capture failed: {image}"
        print("[SMOKE TEST] Captured:", image, flush=True)

    assert elapsed >= 3.0
    assert max_error < 0.5, f"Robot joint error too high: {max_error} deg"
    assert panel_drift < 0.02, f"Panel unstable on pickup table: drift={panel_drift} m"

    timeline.stop()
    app.update()
    print(f"PASS SMOKE TEST (Layout {LAYOUT})", flush=True)


def run_full_cycle_regression():
    """Repeatable headless full-cycle regression test (Layout A or B).
    Checks:
      1. Static geometry fixes (Worker FootMidpoint < 1 mm, zero OpenSidePostBase overlap)
      2. Refused vacuum attach at Home (no contact)
      3. Physics-time settled Pickup + contact-verified vacuum attach
      4. Refused early normal release while airborne
      5. Staged transfer (LiftClear -> ClearOut -> Spin -> HalfRotate -> Rotate -> Transport1 -> Transport2
         -> PrePlaceApproach -> PrePlaceAligned -> Seat) with zero unintended contacts and zero timeouts
      6. Refused normal release at Seat before independent TipCatch latches engage
      7. Support & restraint verification -> normal release -> safe Retract to Home
      8. 2.0 s post-retraction soak: stable final pose/orientation, zero ground/rebar contact, restraint held
    """
    from importlib.metadata import version

    print(f"\n================ FULL-CYCLE REGRESSION (Layout {LAYOUT}) ================", flush=True)
    sim_version = version("isaacsim")

    # 1. Static geometry audit
    xc = UsdGeom.XformCache()
    lf = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Worker/LeftFoot")).ExtractTranslation())
    rf = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Worker/RightFoot")).ExtractTranslation())
    fm = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Worker/FootMidpoint")).ExtractTranslation())
    geom_mid = 0.5 * (lf + rf)
    geom_mid[2] = 0.0
    foot_mid_err_mm = float(np.linalg.norm(fm - geom_mid) * 1000.0)
    print(f"[Audit] Worker FootMidpoint error = {foot_mid_err_mm:.3f} mm", flush=True)
    assert foot_mid_err_mm < 1.0, f"Worker FootMidpoint error too high: {foot_mid_err_mm:.3f} mm"

    bbox_cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide, UsdGeom.Tokens.render])
    guide_r = bbox_cache.ComputeWorldBound(stage.GetPrimAtPath("/World/Workpiece/FinalPoseGuide")).ComputeAlignedRange()
    base_r = bbox_cache.ComputeWorldBound(stage.GetPrimAtPath(FIXTURE_PRIM + "/OpenSidePostBase")).ComputeAlignedRange()
    g_min, g_max = np.array(guide_r.GetMin()), np.array(guide_r.GetMax())
    b_min, b_max = np.array(base_r.GetMin()), np.array(base_r.GetMax())
    overlap_axes = np.minimum(g_max, b_max) - np.maximum(g_min, b_min)
    has_base_overlap = bool(np.all(overlap_axes > 1e-5))
    print(f"[Audit] OpenSidePostBase vs FinalPoseGuide overlap={has_base_overlap} axes={overlap_axes.round(4)}", flush=True)
    assert not has_base_overlap, f"OpenSidePostBase overlaps FinalPoseGuide: {overlap_axes}"

    # Start physics simulation
    recorder = CycleCameraRecorder(viewport, CAMERA_NAME, CAMERA_PATH) if RECORD_REPLAY else None
    for _ in range(25):
        app.update()
    SimulationManager.setup_simulation(dt=1 / 60, device="cpu")
    timeline.set_end_time(300.0)
    timeline.play()
    for _ in range(120):
        app.update()
        if timeline.is_playing() and SimulationManager.get_physics_simulation_view() is not None:
            break

    ctrl = FormworkController(stage, timeline, viewport=viewport, enable_keyboard=False, enable_xbox=False)
    for _ in range(15):
        app.update()
        ctrl.step()
    if recorder is not None:
        recorder.maybe_capture(ctrl, keyframe_name="00_home_start")

    def run_until_done(stage_list: list[str], label: str, forbidden_check_mode: str,
                       keyframe_stages: dict[str, str] | None = None) -> list[tuple[str, str]]:
        start_idx = len(ctrl.contact_history)
        ctrl.queue_stages(stage_list, label=label)
        prev_stage = ctrl.active_stage
        while ctrl.last_move_status == "RUNNING":
            app.update()
            ctrl.step()
            if recorder is not None:
                # Capture keyframe right when a watched sub-stage finishes
                if keyframe_stages and prev_stage in keyframe_stages and ctrl.active_stage != prev_stage:
                    recorder.maybe_capture(ctrl, keyframe_name=keyframe_stages[prev_stage])
                else:
                    recorder.maybe_capture(ctrl)
            prev_stage = ctrl.active_stage
        assert ctrl.last_move_status == "COMPLETED", f"Stage sequence '{label}' failed: {ctrl.last_move_status}"

        # Audit contacts recorded during this sequence
        seq_contacts = sorted({
            (a, b) for _, a, b, imp in ctrl.contact_history[start_idx:] if imp > 1e-4
        })
        unintended = []
        for a, b in seq_contacts:
            pair_str = f"{a} <-> {b}"
            # Universally forbidden pairs
            if ("FormworkPanel" in pair_str and any(x in pair_str for x in [
                "Ground", "RebarCage", "ExistingFormwork", "RobotPedestal", "Worker", "TM20S/link_"
            ])):
                unintended.append((a, b))
            elif ("TM20S" in a and "TM20S" in b and "vacuum_gripper" not in pair_str):
                unintended.append((a, b))
            elif ("TM20S" in pair_str and any(x in pair_str for x in [
                "Worker", "PickupTable", "RebarCage", "RestraintFixture", "ExistingFormwork", "RobotPedestal"
            ])):
                unintended.append((a, b))
            elif forbidden_check_mode == "transfer" and "FormworkPanel" in pair_str and (
                "PickupTable" in pair_str or "RestraintFixture" in pair_str
            ):
                unintended.append((a, b))
            elif forbidden_check_mode == "preplace" and "FormworkPanel" in pair_str and (
                "OpenSideGuidePost" in pair_str or "AdjacentGuideBracket" in pair_str
                or "FrontKickLip" in pair_str or "TipCatch" in pair_str
            ):
                unintended.append((a, b))
        print(f"[Contacts | {label}] all={seq_contacts} | unintended={unintended}", flush=True)
        return unintended

    # 2. Vacuum attach MUST be refused at Home
    attached_home, attach_home_diag = ctrl.attach_vacuum()
    assert not attached_home, f"Vacuum attach should be refused at Home! {attach_home_diag}"

    # 3. I1 Pickup -> attach vacuum with contact & alignment verification
    unintended_pick = run_until_done(["I1_Pickup"], "I1_Pickup", "pickup", {"I1_Pickup": "01_i1_pickup"})
    assert not unintended_pick, f"Unintended contacts during I1_Pickup: {unintended_pick}"
    attached_ok, attach_diag = ctrl.attach_vacuum()
    assert attached_ok, f"Vacuum attach failed at I1_Pickup: {attach_diag}"

    # 4. I2_LiftClear -> early release MUST be refused while airborne
    unintended_lift = run_until_done(["I2_LiftClear"], "I2_LiftClear", "pickup", {"I2_LiftClear": "02_i2_lift_clear"})
    assert not unintended_lift, f"Unintended contacts during I2_LiftClear: {unintended_lift}"
    early_rel_ok, early_rel_diag = ctrl.release_vacuum()
    assert not early_rel_ok and ctrl.vacuum_attached, f"Early airborne release was NOT refused! {early_rel_diag}"

    # 5. Staged transfer (ClearOut -> Spin -> HalfRotate -> Rotate -> Transport1 -> Transport2 -> PrePlaceApproach)
    transfer_stages = [
        "I2_ClearOut", "I2_SpinHoriz", "I2_HalfRotate", "I2_Rotate",
        "I2_Transport1", "I2_Transport2", "I3_PrePlaceApproach",
    ]
    unintended_transfer = run_until_done(
        transfer_stages,
        "I2_Transfer_to_PrePlace",
        "transfer",
        {"I2_Rotate": "03_i2_rotate", "I2_Transport1": "04_i2_transport", "I3_PrePlaceApproach": "05_i3_preplace"},
    )
    assert not unintended_transfer, f"Unintended contacts during transfer: {unintended_transfer}"

    # 6. PrePlaceAligned -> Seat
    unintended_align = run_until_done(["I3_PrePlaceAligned"], "I3_PrePlaceAligned", "preplace")
    assert not unintended_align, f"Unintended contacts during I3_PrePlaceAligned: {unintended_align}"
    unintended_seat = run_until_done(["I3_Seat"], "I3_Seat", "seat", {"I3_Seat": "06_i3_seat"})
    assert not unintended_seat, f"Unintended contacts during I3_Seat: {unintended_seat}"

    # 7. Before latching TipCatch: release MUST still be refused (restraintEngaged == False)
    unlatched_rel_ok, unlatched_diag = ctrl.release_vacuum()
    assert ctrl.load_supported, f"Panel not loadSupported at I3_Seat: {unlatched_diag}"
    assert not ctrl.restraint_engaged, f"restraintEngaged should be False before latching! {unlatched_diag}"
    assert not unlatched_rel_ok and ctrl.vacuum_attached, f"Unlatched release was NOT refused! {unlatched_diag}"

    # 8. Engage independent restraint latches -> verify both loadSupported & restraintEngaged -> normal release
    ctrl.set_restraint_latches(True)
    for _ in range(15):
        app.update()
        ctrl.step()
        if recorder is not None:
            recorder.maybe_capture(ctrl)
    if recorder is not None:
        recorder.maybe_capture(ctrl, keyframe_name="07_restraint_latched")
    assert ctrl.load_supported and ctrl.restraint_engaged, f"Restraint/support not verified after latching: {ctrl.support_evidence}"
    rel_ok, rel_diag = ctrl.release_vacuum()
    assert rel_ok and not ctrl.vacuum_attached, f"Normal release failed after restraint engaged: {rel_diag}"

    # 9. Retract to Home without unintended contacts
    unintended_retract = run_until_done(["I7_BackOff", "I2_Transport1", "Home"], "I7_Retract_Home", "retract", {"I7_BackOff": "08_i7_backoff"})
    assert not unintended_retract, f"Unintended contacts during retract: {unintended_retract}"

    # 10. Post-release stability soak (2.0 s physics time)
    soak_start_idx = len(ctrl.contact_history)
    soak_end_t = ctrl.get_sim_time() + 2.0
    prev_p = None
    prev_t = ctrl.get_sim_time()
    panel_speed = 0.0
    while ctrl.get_sim_time() < soak_end_t:
        app.update()
        ctrl.step()
        if recorder is not None:
            recorder.maybe_capture(ctrl)
        cur_t = ctrl.get_sim_time()
        xc.Clear()
        p_now = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(PANEL_PRIM)).ExtractTranslation())
        if prev_p is not None and (cur_t - prev_t) > 1e-4:
            panel_speed = float(np.linalg.norm(p_now - prev_p) / (cur_t - prev_t))
        prev_p, prev_t = p_now, cur_t
    render_info = None
    if recorder is not None:
        recorder.maybe_capture(ctrl, keyframe_name="09_final_settled")
        render_info = recorder.close()

    xc.Clear()
    final_tf = xc.GetLocalToWorldTransform(stage.GetPrimAtPath(PANEL_PRIM))
    final_pos, final_rot = gf_tf_to_pos_rot(final_tf)
    final_pos_err_m = float(np.linalg.norm(final_pos - PANEL_FINAL_POS))
    final_rot_err_deg = rot_error_deg(final_rot, Rotation.identity())

    ground_contacts = [
        (t, a, b) for t, a, b, imp in ctrl.contact_history
        if imp > 1e-4 and "FormworkPanel" in (a + b) and "Ground" in (a + b)
    ]
    rebar_contacts = [
        (t, a, b) for t, a, b, imp in ctrl.contact_history
        if imp > 1e-4 and "FormworkPanel" in (a + b) and "RebarCage" in (a + b)
    ]
    max_stage_joint_err = max(d["max_joint_err_deg"] for d in ctrl.last_move_diagnostics.values())
    max_stage_tip_err_mm = max(d["gripper_pos_err_mm"] for d in ctrl.last_move_diagnostics.values())

    report = {
        "layout": LAYOUT,
        "isaacSimVersion": sim_version,
        "proxyDisclaimer": "Simulation-only proxy results; do not validate real hardware or worker safety.",
        "geometryAudit": {
            "workerFootMidpointErrMm": round(foot_mid_err_mm, 4),
            "openSidePostBaseOverlap": has_base_overlap,
        },
        "interlocks": {
            "attachAtHomeRefused": not attached_home,
            "attachAtPickupDiag": attach_diag,
            "earlyAirborneReleaseRefused": not early_rel_ok,
            "unlatchedSeatReleaseRefused": not unlatched_rel_ok,
            "latchedReleaseSucceeded": rel_ok,
        },
        "stages": ctrl.last_move_diagnostics,
        "renderOutputs": render_info,
        "summary": {
            "maxMeasuredJointErrDeg": round(max_stage_joint_err, 4),
            "maxMeasuredGripperPosErrMm": round(max_stage_tip_err_mm, 2),
            "finalPanelPosM": [round(float(x), 4) for x in final_pos],
            "targetPanelPosM": [round(float(x), 4) for x in PANEL_FINAL_POS],
            "finalPanelPosErrMm": round(final_pos_err_m * 1000.0, 2),
            "finalPanelRotErrDeg": round(final_rot_err_deg, 3),
            "postSoakPanelSpeedMS": round(panel_speed, 5),
            "groundContactCount": len(ground_contacts),
            "rebarContactCount": len(rebar_contacts),
            "loadSupportedAfterRetract": ctrl.load_supported,
            "restraintEngagedAfterRetract": ctrl.restraint_engaged,
            "peakProxyVacuumDemand": {k: round(v, 3) for k, v in ctrl.peak_vacuum_demand.items()},
        },
    }
    REGRESSION_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Regression Summary]", json.dumps(report["summary"], indent=2), flush=True)
    print("Saved regression report:", REGRESSION_REPORT, flush=True)

    assert len(ground_contacts) == 0, f"Panel contacted ground! {ground_contacts[:5]}"
    assert len(rebar_contacts) == 0, f"Panel contacted rebar cage! {rebar_contacts[:5]}"
    assert final_pos_err_m <= FINAL_PANEL_POS_TOL_M, f"Final panel pos err {final_pos_err_m*1000:.2f} mm > {FINAL_PANEL_POS_TOL_M*1000} mm"
    assert final_rot_err_deg <= FINAL_PANEL_ROT_TOL_DEG, f"Final panel rot err {final_rot_err_deg:.3f} deg > {FINAL_PANEL_ROT_TOL_DEG} deg"
    assert panel_speed <= FINAL_PANEL_VEL_TOL_M_S, f"Panel not settled after soak: {panel_speed:.4f} m/s"
    assert ctrl.load_supported and ctrl.restraint_engaged, f"Support/restraint lost after retraction: {ctrl.support_evidence}"

    ctrl.shutdown()
    timeline.stop()
    app.update()
    print(f"PASS FULL-CYCLE REGRESSION (Layout {LAYOUT})", flush=True)


if SMOKE:
    run_smoke_test()
elif REGRESSION:
    run_full_cycle_regression()
else:
    controller = FormworkController(
        stage, timeline, viewport=viewport, pip_viewport=pip_viewport, enable_keyboard=True, enable_xbox=True
    )
    try:
        while app.is_running():
            controller.step()
            app.update()
    finally:
        controller.shutdown()

app.close()
