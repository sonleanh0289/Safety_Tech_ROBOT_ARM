"""Launch TM20S in Isaac Sim, or run the headless playback and render check."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "scenes/TM20S.usd"
CHECK = "--check" in sys.argv
if CHECK:
    sys.argv.remove("--check")
if not SCENE.is_file():
    raise FileNotFoundError(SCENE)

from isaacsim import SimulationApp

app = SimulationApp({"headless": CHECK, "open_usd": SCENE.as_posix(),
                     "width": 1280, "height": 720, "multi_gpu": False,
                     "renderer": "RaytracedLighting", "hide_ui": CHECK})
import omni.usd
import omni.timeline
from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file

stage = omni.usd.get_context().get_stage()
assert stage.GetPrimAtPath("/World/TM20S/link_6/flange").IsValid()
viewport = get_active_viewport()
viewport.camera_path = "/World/Overview"
if CHECK:
    from importlib.metadata import version
    import numpy as np
    from isaacsim.core.simulation_manager import SimulationManager

    sim_version = version("isaacsim")
    print("Isaac Sim:", sim_version, "Python:", sys.executable, flush=True)

    viewport.set_texture_resolution((1280, 720))
    timeline = omni.timeline.get_timeline_interface()
    for _ in range(30):
        app.update()
    SimulationManager.setup_simulation(dt=1/60, device="cpu")
    timeline.set_end_time(60.0)
    timeline.play()
    for _ in range(120):
        app.update()
        if timeline.is_playing() and SimulationManager.get_physics_simulation_view() is not None:
            break
    print("Playing:", timeline.is_playing(), timeline.get_current_time(), flush=True)
    sim = SimulationManager.get_physics_simulation_view()
    arm = sim.create_articulation_view("/World/TM20S/link_0")
    print("Articulations, DOFs:", arm.count, arm.max_dofs, flush=True)
    assert arm.count == 1 and arm.max_dofs == 6
    target = np.array([stage.GetAttributeAtPath(
        f"/World/TM20S/Joints/joint_{i}.drive:angular:physics:targetPosition").Get()
        for i in range(1, 7)])
    for _ in range(300):
        app.update()
        if SimulationManager.get_simulation_time() >= 3.0:
            break
    positions = arm.get_dof_positions()
    if hasattr(positions, "numpy"):
        positions = positions.numpy()
    actual = np.rad2deg(positions[0])
    elapsed = SimulationManager.get_simulation_time()
    print("PhysX time, positions (deg):", elapsed, actual, flush=True)
    filename = "TM20S-6.2.0.png" if sim_version == "6.2.0.0" else "TM20S.png"
    image = ROOT / "scenes" / filename
    previous = image.stat().st_mtime_ns if image.exists() else None
    capture = capture_viewport_to_file(viewport, file_path=str(image))
    for _ in range(20):
        app.update()
    assert image.is_file() and image.stat().st_mtime_ns != previous
    assert elapsed >= 3.0
    max_error = np.max(np.abs(actual - target))
    print("Max joint error at sample (deg):", max_error, flush=True)
    assert max_error < 0.5
    timeline.stop()
    app.update()
    print("PASS", image, flush=True)
else:
    while app.is_running():
        app.update()
app.close()
