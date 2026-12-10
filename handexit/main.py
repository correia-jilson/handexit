"""HandExit command-line entry point.

Phase 1: parses the CLI, loads and validates the config, and applies CLI overrides.
The frame loop (camera → recognizer → engine → effects → output) is added in Phase 2+.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from handexit import __version__
from handexit.config import Config, ConfigError, load_config

log = logging.getLogger("handexit")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="handexit",
        description="Hand-gesture meeting exits and fun effects for Zoom, Meet and Teams.",
    )
    p.add_argument("--app", choices=["zoom", "meet", "teams"], help="target meeting app")
    p.add_argument("--camera", type=int, metavar="N", help="camera index (default from settings)")
    p.add_argument("--video", type=Path, metavar="PATH", help="play a video file (looped) instead of the webcam")
    p.add_argument("--no-vcam", action="store_true", help="don't send output to the OBS virtual camera")
    p.add_argument("--no-preview", action="store_true", help="don't open the local preview window")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="dry_run", action="store_true", default=None,
                      help="log actions instead of sending keystrokes")
    mode.add_argument("--live", dest="dry_run", action="store_false",
                      help="really send keystrokes to the meeting app")
    p.add_argument("--width", type=int, help="output width")
    p.add_argument("--height", type=int, help="output height")
    p.add_argument("--fps", type=int, help="output frame rate")
    p.add_argument("--config-dir", type=Path, help="directory containing settings.yaml and gestures.yaml")
    p.add_argument("--debug", action="store_true", help="verbose logging + per-stage timing")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    """Apply CLI flags on top of the loaded settings (mutates and returns ``cfg``)."""
    s = cfg.settings
    if args.app is not None:
        s.target_app = args.app
    if args.camera is not None:
        if args.camera < 0:
            raise ConfigError("--camera: must be ≥ 0")
        s.camera.index = args.camera
    for name in ("width", "height", "fps"):
        value = getattr(args, name)
        if value is not None:
            if value <= 0:
                raise ConfigError(f"--{name}: must be a positive integer")
            setattr(s.camera, name, value)
    if args.dry_run is not None:
        s.dry_run = args.dry_run
    if args.no_vcam:
        s.output.vcam = False
    if args.no_preview:
        s.output.preview = False
    return cfg


def setup_logging(debug: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.debug)
    try:
        cfg = apply_overrides(load_config(args.config_dir), args)
    except ConfigError as exc:
        log.error("Config error: %s", exc)
        return 2

    if args.video is not None and not args.video.is_file():
        log.error("--video: file not found: %s", args.video)
        return 2

    s = cfg.settings
    log.info(
        "HandExit %s | app=%s | %s | %dx%d@%dfps | vcam=%s preview=%s | %d bindings",
        __version__, s.target_app, "DRY RUN" if s.dry_run else "LIVE",
        s.camera.width, s.camera.height, s.camera.fps,
        s.output.vcam, s.output.preview, len(cfg.bindings),
    )
    log.warning("The frame loop isn't built yet (Phase 2). Run `python scripts/check_env.py` "
                "to verify your setup.")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
