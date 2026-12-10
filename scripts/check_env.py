#!/usr/bin/env python3
"""Diagnose the HandExit environment and print a pass/fail table.

Checks: Python version, macOS/architecture, dependencies, config files, gesture model,
camera, OBS virtual camera, Accessibility permission (for keystrokes), system tools
and the emoji font. Never sends keystrokes.

Usage: python scripts/check_env.py [--camera N] [--skip-camera] [--skip-vcam] [--verbose]
Exit code: 0 if nothing FAILed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import importlib
import importlib.metadata
import logging
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from typing import Iterator
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
EMOJI_FONT = Path("/System/Library/Fonts/Apple Color Emoji.ttc")
OBS_APP = Path("/Applications/OBS.app")

# import name → distribution name
DEPENDENCIES = {
    "cv2": "opencv-python",
    "mediapipe": "mediapipe",
    "numpy": "numpy",
    "PIL": "Pillow",
    "pyvirtualcam": "pyvirtualcam",
    "pynput": "pynput",
    "yaml": "PyYAML",
}


@contextlib.contextmanager
def quiet_native_stderr(enabled: bool) -> Iterator[None]:
    """Silence C++ log spam (MediaPipe/OpenCV write straight to fd 2) during a check."""
    if not enabled:
        yield
        return
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


@dataclass
class Result:
    name: str
    status: str
    detail: str


# --------------------------------------------------------------------------- checks


def check_python() -> Result:
    v = sys.version_info
    ver = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) in {(3, 11), (3, 12)}:
        return Result("Python version", PASS, ver)
    return Result("Python version", FAIL, f"{ver} — use Python 3.11 or 3.12")


def check_platform() -> Result:
    if sys.platform != "darwin":
        return Result("macOS", FAIL, f"running on {sys.platform}; HandExit needs macOS 14+")
    mac = platform.mac_ver()[0] or "?"
    try:
        major = int(mac.split(".")[0])
    except ValueError:
        major = 0
    arch = platform.machine()
    detail = f"macOS {mac}, {arch}"
    if major and major < 14:
        return Result("macOS", FAIL, f"{detail} — needs macOS 14 (Sonoma) or later")
    if arch != "arm64":
        translated = _sysctl_int("sysctl.proc_translated") == 1
        hint = "Python is running under Rosetta; use an arm64 Python" if translated else "Intel Mac (not a priority target)"
        return Result("macOS", WARN, f"{detail} — {hint}")
    return Result("macOS", PASS, detail)


def _sysctl_int(name: str) -> int | None:
    try:
        libc = ctypes.CDLL("/usr/lib/libc.dylib")
        val = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(val))
        if libc.sysctlbyname(name.encode(), ctypes.byref(val), ctypes.byref(size), None, 0) == 0:
            return val.value
    except OSError:
        pass
    return None


def check_dependencies() -> list[Result]:
    results = []
    for mod, dist in DEPENDENCIES.items():
        try:
            importlib.import_module(mod)
            ver = importlib.metadata.version(dist)
            results.append(Result(f"import {mod}", PASS, f"{dist} {ver}"))
        except Exception as exc:  # noqa: BLE001
            results.append(Result(f"import {mod}", FAIL, f"{type(exc).__name__}: {exc} — run `pip install -e \".[dev]\"`"))
    return results


def check_config() -> Result:
    try:
        from handexit.config import load_config

        cfg = load_config()
    except Exception as exc:  # noqa: BLE001
        return Result("Config files", FAIL, str(exc))
    mode = "dry-run" if cfg.settings.dry_run else "LIVE"
    return Result("Config files", PASS, f"{len(cfg.bindings)} bindings, app={cfg.settings.target_app}, {mode}")


def check_model() -> Result:
    try:
        from handexit.config import load_config

        path = load_config().settings.recognition.resolved_model_path()
    except Exception:  # noqa: BLE001
        path = ROOT / "models" / "gesture_recognizer.task"
    if not path.is_file():
        return Result("Gesture model", FAIL, f"missing {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} — run `python scripts/download_model.py`")
    try:
        import mediapipe as mp
        import numpy as np
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
        )
        with vision.GestureRecognizer.create_from_options(opts) as rec:
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((360, 640, 3), np.uint8))
            rec.recognize_for_video(img, 0)
    except Exception as exc:  # noqa: BLE001
        return Result("Gesture model", FAIL, f"{path.name} won't load: {exc}")
    return Result("Gesture model", PASS, f"{path.name} ({path.stat().st_size / 1e6:.1f} MB) loads in MediaPipe")


def check_camera(index: int) -> Result:
    try:
        import cv2
    except ImportError:
        return Result("Camera", SKIP, "opencv not installed")
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    try:
        if not cap.isOpened():
            return Result("Camera", FAIL, f"can't open camera {index} — grant Camera access to your terminal/IDE "
                          "(System Settings → Privacy & Security → Camera) or try --camera 1")
        frame = None
        for _ in range(10):  # first frames can be empty while the camera warms up
            ok, frame = cap.read()
            if ok and frame is not None:
                break
        if frame is None:
            return Result("Camera", FAIL, f"camera {index} opened but returned no frames")
        h, w = frame.shape[:2]
        return Result("Camera", PASS, f"camera {index}: {w}x{h} frames")
    finally:
        cap.release()


def check_obs_installed() -> Result:
    if OBS_APP.exists():
        return Result("OBS Studio", PASS, str(OBS_APP))
    return Result("OBS Studio", WARN, "not found — `brew install --cask obs` (needed for the virtual camera)")


def check_vcam(width: int, height: int, fps: int) -> Result:
    try:
        import numpy as np
        import pyvirtualcam
    except ImportError:
        return Result("OBS virtual camera", SKIP, "pyvirtualcam not installed")
    try:
        with pyvirtualcam.Camera(width=width, height=height, fps=fps, backend="obs") as cam:
            cam.send(np.zeros((height, width, 3), np.uint8))
            return Result("OBS virtual camera", PASS, f"{cam.device} @ {width}x{height}/{fps}fps")
    except Exception as exc:  # noqa: BLE001
        return Result("OBS virtual camera", WARN,
                      f"{exc} — open OBS once and click 'Start Virtual Camera' to install the extension "
                      "(HandExit still runs with preview only)")


def check_accessibility() -> Result:
    """Keystrokes need Accessibility; check AXIsProcessTrusted() without sending any events."""
    try:
        from pynput.keyboard import Controller

        Controller()
    except Exception as exc:  # noqa: BLE001
        return Result("Accessibility (keys)", FAIL, f"pynput unavailable: {exc}")
    try:
        ax = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        ax.AXIsProcessTrusted.restype = ctypes.c_bool
        trusted = bool(ax.AXIsProcessTrusted())
    except OSError as exc:
        return Result("Accessibility (keys)", WARN, f"couldn't query permission: {exc}")
    if trusted:
        return Result("Accessibility (keys)", PASS, "pynput can post keyboard events")
    return Result("Accessibility (keys)", WARN,
                  "not granted — System Settings → Privacy & Security → Accessibility → enable your "
                  "terminal/IDE (only needed for --live; video effects work without it)")


def check_tool(name: str, purpose: str) -> Result:
    path = shutil.which(name)
    if path:
        return Result(name, PASS, f"{path} ({purpose})")
    return Result(name, FAIL, f"not found on PATH ({purpose})")


def check_emoji_font() -> Result:
    if not EMOJI_FONT.exists():
        return Result("Emoji font", WARN, f"{EMOJI_FONT} missing — emoji fall back to colored circles")
    try:
        from PIL import ImageFont

        ImageFont.truetype(str(EMOJI_FONT), 160)
    except Exception as exc:  # noqa: BLE001
        return Result("Emoji font", WARN, f"can't load at size 160: {exc} — emoji fall back to circles")
    return Result("Emoji font", PASS, "Apple Color Emoji loads at size 160")


# --------------------------------------------------------------------------- output


_COLORS = {PASS: "\033[32m", WARN: "\033[33m", FAIL: "\033[31m", SKIP: "\033[90m"}


def print_table(results: list[Result], color: bool) -> None:
    name_w = max(len(r.name) for r in results)
    line = "─" * (name_w + 2) + "┼" + "─" * 8 + "┼" + "─" * 60
    print(f" {'Check'.ljust(name_w)} │ Status │ Details")
    print(line)
    for r in results:
        status = r.status.ljust(6)
        if color:
            status = f"{_COLORS[r.status]}{status}\033[0m"
        print(f" {r.name.ljust(name_w)} │ {status} │ {r.detail}")
    print(line)
    counts = {s: sum(r.status == s for r in results) for s in (PASS, WARN, FAIL, SKIP)}
    print(" " + "  ".join(f"{k}: {v}" for k, v in counts.items()))


def run_checks(args: argparse.Namespace) -> list[Result]:
    steps: list[Callable[[], Result | list[Result]]] = [
        check_python,
        check_platform,
        check_dependencies,
        check_config,
        check_model,
        (lambda: Result("Camera", SKIP, "--skip-camera")) if args.skip_camera else (lambda: check_camera(args.camera)),
        check_obs_installed,
        (lambda: Result("OBS virtual camera", SKIP, "--skip-vcam")) if args.skip_vcam
        else (lambda: check_vcam(args.width, args.height, args.fps)),
        check_accessibility,
        lambda: check_tool("osascript", "AppleScript app control"),
        lambda: check_tool("afplay", "sound playback"),
        check_emoji_font,
    ]
    results: list[Result] = []
    for step in steps:
        try:
            with quiet_native_stderr(not args.verbose):
                out = step()
        except Exception as exc:  # noqa: BLE001 - one broken check must not hide the others
            out = Result(getattr(step, "__name__", "check"), FAIL, f"crashed: {exc}")
        results.extend(out if isinstance(out, list) else [out])
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Diagnose the HandExit environment.")
    ap.add_argument("--camera", type=int, default=0, help="camera index to test (default 0)")
    ap.add_argument("--skip-camera", action="store_true", help="don't open the camera")
    ap.add_argument("--skip-vcam", action="store_true", help="don't open the OBS virtual camera")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="show native MediaPipe/OpenCV logs")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.ERROR)  # keep library chatter out of the table
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    print("HandExit environment check\n")
    results = run_checks(args)
    print_table(results, color=sys.stdout.isatty() and not args.no_color)
    failed = any(r.status == FAIL for r in results)
    print("\nResult:", "FAIL — fix the items above." if failed else "OK — ready for the next step.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
