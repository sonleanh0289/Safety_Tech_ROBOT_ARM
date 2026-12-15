r"""Native Windows gamepad reader supporting BOTH XInput (Xbox 360/One/Series)
and WinMM DirectInput/HID fallback (e.g. ShanWan VID_2563/PID_0575 in D-Input mode).

Zero third-party dependencies: uses ctypes with xinput1_4.dll and winmm.dll, supports
hot-plugging across slots, applies smooth radial deadzones, and exposes unified XboxState.

Diagnostic CLI (Windows CMD):
  D:\IssacSim\Lab300\.venv\Scripts\python.exe scripts\xbox_input.py
  D:\IssacSim\Lab300\.venv\Scripts\python.exe scripts\xbox_input.py --monitor
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
import time


class _XInputGamepad(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.c_ushort),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    ]


class _XInputState(ctypes.Structure):
    _fields_ = [
        ("dwPacketNumber", ctypes.c_uint),
        ("Gamepad", _XInputGamepad),
    ]


class _JoyInfoEx(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_uint),
        ("dwFlags", ctypes.c_uint),
        ("dwXpos", ctypes.c_uint),
        ("dwYpos", ctypes.c_uint),
        ("dwZpos", ctypes.c_uint),
        ("dwRpos", ctypes.c_uint),
        ("dwUpos", ctypes.c_uint),
        ("dwVpos", ctypes.c_uint),
        ("dwButtons", ctypes.c_uint),
        ("dwButtonNumber", ctypes.c_uint),
        ("dwPOV", ctypes.c_uint),
        ("dwReserved1", ctypes.c_uint),
        ("dwReserved2", ctypes.c_uint),
    ]


JOY_RETURNALL = 0x000000FF

# Unified Xbox button bitmasks
BTN_DPAD_UP = 0x0001
BTN_DPAD_DOWN = 0x0002
BTN_DPAD_LEFT = 0x0004
BTN_DPAD_RIGHT = 0x0008
BTN_START = 0x0010
BTN_BACK = 0x0020
BTN_LEFT_THUMB = 0x0040   # L3
BTN_RIGHT_THUMB = 0x0080  # R3
BTN_LB = 0x0100
BTN_RB = 0x0200
BTN_A = 0x1000
BTN_B = 0x2000
BTN_X = 0x4000
BTN_Y = 0x8000


def _shape_stick(fx: float, fy: float, deadzone: float = 0.16) -> tuple[float, float]:
    fx = max(-1.0, min(1.0, fx))
    fy = max(-1.0, min(1.0, fy))
    mag = (fx * fx + fy * fy) ** 0.5
    if mag < deadzone:
        return 0.0, 0.0
    scaled = min(1.0, (mag - deadzone) / (1.0 - deadzone))
    gain = scaled * (0.45 + 0.55 * scaled)
    return fx / mag * gain, fy / mag * gain


def _norm_stick(raw_x: int, raw_y: int, deadzone: float = 0.16) -> tuple[float, float]:
    return _shape_stick(raw_x / 32767.0, raw_y / 32767.0, deadzone)


def _norm_trigger(raw: int, deadzone: float = 0.08) -> float:
    val = raw / 255.0
    if val < deadzone:
        return 0.0
    return min(1.0, (val - deadzone) / (1.0 - deadzone))


def _u16_to_axis(v: int) -> float:
    return (float(v) - 32767.5) / 32767.5


@dataclass
class XboxState:
    connected: bool = False
    backend: str = "none"
    slot: int = -1
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    buttons: int = 0
    pressed: int = 0   # rising-edge bitmask
    released: int = 0  # falling-edge bitmask

    def is_down(self, mask: int) -> bool:
        return bool(self.buttons & mask)

    def just_pressed(self, mask: int) -> bool:
        return bool(self.pressed & mask)


class XboxController:
    """Polls XInput first; automatically falls back to Windows WinMM (DirectInput/HID)."""

    def __init__(self, deadzone: float = 0.16):
        self.deadzone = float(deadzone)
        self._xinput = self._load_xinput()
        self._winmm = self._load_winmm()
        self._prev_buttons = 0
        self._active_slot = -1
        self._active_backend = "none"
        self._was_connected = False

    @staticmethod
    def _load_xinput():
        for name in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
            try:
                dll = ctypes.windll.LoadLibrary(name)
                dll.XInputGetState.argtypes = [ctypes.c_uint, ctypes.POINTER(_XInputState)]
                dll.XInputGetState.restype = ctypes.c_uint
                return dll
            except OSError:
                continue
        return None

    @staticmethod
    def _load_winmm():
        try:
            dll = ctypes.windll.winmm
            dll.joyGetPosEx.argtypes = [ctypes.c_uint, ctypes.POINTER(_JoyInfoEx)]
            dll.joyGetPosEx.restype = ctypes.c_uint
            return dll
        except OSError:
            return None

    @property
    def available(self) -> bool:
        return (self._xinput is not None) or (self._winmm is not None)

    def _poll_xinput(self) -> tuple[int, _XInputState | None]:
        if self._xinput is None:
            return -1, None
        raw = _XInputState()
        slots = ([self._active_slot] if self._active_backend == "xinput" and 0 <= self._active_slot <= 3 else []) + [
            s for s in range(4) if not (self._active_backend == "xinput" and s == self._active_slot)
        ]
        for slot in slots:
            if self._xinput.XInputGetState(slot, ctypes.byref(raw)) == 0:
                return slot, raw
        return -1, None

    def _poll_winmm(self) -> tuple[int, _JoyInfoEx | None]:
        if self._winmm is None:
            return -1, None
        info = _JoyInfoEx()
        info.dwSize = ctypes.sizeof(_JoyInfoEx)
        info.dwFlags = JOY_RETURNALL
        for slot in range(4):
            if self._winmm.joyGetPosEx(slot, ctypes.byref(info)) == 0:
                return slot, info
        return -1, None

    def _decode_winmm(self, info: _JoyInfoEx) -> tuple[float, float, float, float, float, float, int]:
        """Map standard HID/DirectInput gamepad (e.g. ShanWan / generic dual-stick) to XboxState."""
        # Left stick: X / Y (invert Y so up = +1)
        lx, ly = _shape_stick(_u16_to_axis(info.dwXpos), -_u16_to_axis(info.dwYpos), self.deadzone)
        # Right stick: typically Z / R on ShanWan/HID pads
        rx, ry = _shape_stick(_u16_to_axis(info.dwZpos), -_u16_to_axis(info.dwRpos), self.deadzone)

        raw_b = int(info.dwButtons)
        # Standard HID button bit mapping (ShanWan / PS-layout / generic USB pad):
        # bit0=Y/Triangle, bit1=B/Circle, bit2=A/Cross, bit3=X/Square,
        # bit4=LB, bit5=RB, bit6=LT(digital), bit7=RT(digital),
        # bit8=Back, bit9=Start, bit10=L3, bit11=R3
        buttons = 0
        if raw_b & (1 << 2):
            buttons |= BTN_A
        if raw_b & (1 << 1):
            buttons |= BTN_B
        if raw_b & (1 << 3):
            buttons |= BTN_X
        if raw_b & (1 << 0):
            buttons |= BTN_Y
        if raw_b & (1 << 4):
            buttons |= BTN_LB
        if raw_b & (1 << 5):
            buttons |= BTN_RB
        if raw_b & (1 << 8):
            buttons |= BTN_BACK
        if raw_b & (1 << 9):
            buttons |= BTN_START
        if raw_b & (1 << 10):
            buttons |= BTN_LEFT_THUMB
        if raw_b & (1 << 11):
            buttons |= BTN_RIGHT_THUMB

        lt = 1.0 if (raw_b & (1 << 6)) else 0.0
        rt = 1.0 if (raw_b & (1 << 7)) else 0.0

        # POV hat (hundredths of a degree; 65535 = centered)
        pov = int(info.dwPOV)
        if pov < 36000:
            deg = pov / 100.0
            if deg <= 45.0 or deg >= 315.0:
                buttons |= BTN_DPAD_UP
            if 45.0 <= deg <= 135.0:
                buttons |= BTN_DPAD_RIGHT
            if 135.0 <= deg <= 225.0:
                buttons |= BTN_DPAD_DOWN
            if 225.0 <= deg <= 315.0:
                buttons |= BTN_DPAD_LEFT

        return lx, ly, rx, ry, lt, rt, buttons

    def poll(self) -> XboxState:
        slot, xstate = self._poll_xinput()
        backend = "xinput" if xstate is not None else "none"
        jinfo = None
        if xstate is None:
            slot, jinfo = self._poll_winmm()
            if jinfo is not None:
                backend = "winmm"

        if backend == "none":
            if self._was_connected:
                print("[Gamepad] Controller disconnected.", flush=True)
                self._was_connected = False
            self._active_slot = -1
            self._active_backend = "none"
            self._prev_buttons = 0
            return XboxState(connected=False)

        if (not self._was_connected) or (slot != self._active_slot) or (backend != self._active_backend):
            print(f"[Gamepad] Controller CONNECTED via {backend.upper()} on slot {slot}.", flush=True)
            self._was_connected = True
            self._active_slot = slot
            self._active_backend = backend

        if backend == "xinput":
            gp = xstate.Gamepad
            lx, ly = _norm_stick(gp.sThumbLX, gp.sThumbLY, self.deadzone)
            rx, ry = _norm_stick(gp.sThumbRX, gp.sThumbRY, self.deadzone)
            lt = _norm_trigger(gp.bLeftTrigger)
            rt = _norm_trigger(gp.bRightTrigger)
            buttons = int(gp.wButtons)
        else:
            lx, ly, rx, ry, lt, rt, buttons = self._decode_winmm(jinfo)

        pressed = buttons & (~self._prev_buttons)
        released = (~buttons) & self._prev_buttons
        self._prev_buttons = buttons

        return XboxState(
            connected=True,
            backend=backend,
            slot=slot,
            lx=lx,
            ly=ly,
            rx=rx,
            ry=ry,
            lt=lt,
            rt=rt,
            buttons=buttons,
            pressed=pressed,
            released=released,
        )


def _format_buttons(mask: int) -> str:
    names = [
        (BTN_A, "A"), (BTN_B, "B"), (BTN_X, "X"), (BTN_Y, "Y"),
        (BTN_LB, "LB"), (BTN_RB, "RB"), (BTN_BACK, "Back"), (BTN_START, "Start"),
        (BTN_LEFT_THUMB, "L3"), (BTN_RIGHT_THUMB, "R3"),
        (BTN_DPAD_UP, "Up"), (BTN_DPAD_DOWN, "Down"),
        (BTN_DPAD_LEFT, "Left"), (BTN_DPAD_RIGHT, "Right"),
    ]
    return ",".join(n for m, n in names if mask & m) or "-"


if __name__ == "__main__":
    ctl = XboxController()
    if "--monitor" in sys.argv:
        print("Monitoring gamepad (Ctrl+C to exit)...", flush=True)
        try:
            while True:
                st = ctl.poll()
                if st.connected:
                    print(
                        f"\r[{st.backend.upper()} #{st.slot}] "
                        f"L=({st.lx:+.2f},{st.ly:+.2f}) R=({st.rx:+.2f},{st.ry:+.2f}) "
                        f"LT={st.lt:.2f} RT={st.rt:.2f} BTN={_format_buttons(st.buttons):20s}",
                        end="",
                        flush=True,
                    )
                else:
                    print("\rWaiting for gamepad connection (XInput / WinMM)...", end="", flush=True)
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\nStopped.")
    else:
        st = ctl.poll()
        print(f"available={ctl.available} connected={st.connected} backend={st.backend} slot={st.slot}")
