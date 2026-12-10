# HandExit 🖐️🚪

Control your meetings with hand gestures. HandExit watches your Mac's camera and responds
to gestures with **meeting exit actions** (fake bad connection, emergency leave, excuse
sounds) and **fun effects** (emoji bursts, confetti, hearts). It sends the processed video
out through the OBS virtual camera, so people on Zoom, Google Meet or Microsoft Teams see
the effects too.

> **Status:** Phase 1 of 6 (scaffold, config and environment check). The live video
> pipeline arrives in Phase 2.

## Requirements

- macOS 14 (Sonoma) or later. Built for Apple Silicon first.
- Python **3.11 or 3.12**, the native arm64 build. (MediaPipe doesn't support 3.13 on macOS yet.)
- [OBS Studio](https://obsproject.com) 30+ for the virtual camera:
  `brew install --cask obs`. Open OBS once and click **Start Virtual Camera** so macOS
  installs the camera extension. After that you can close OBS.

## Setup

```bash
cd handexit
python3.12 -m venv .venv        # or python3.11
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_model.py   # fetches models/gesture_recognizer.task (~8 MB)
python scripts/check_env.py        # prints a pass/fail table
```

> Check that the Python you use is arm64: `python -c "import platform; print(platform.machine())"`
> should print `arm64`. An x86_64 Python (for example, some Anaconda installs) runs under
> Rosetta and is much slower.

### `check_env.py`

The script checks the Python version, macOS version and architecture, installed
dependencies, config files, the gesture model (it loads it in MediaPipe), the camera,
the OBS virtual camera, the Accessibility permission, `osascript`/`afplay`, and the emoji
font. It never sends keystrokes.

| Status | Meaning |
|---|---|
| PASS | Ready |
| WARN | Optional or degraded. HandExit still runs (for example, no OBS means preview only, and no Accessibility means video effects only) |
| FAIL | Fix this first |

Options: `--camera N`, `--skip-camera`, `--skip-vcam`, `--no-color`, `--verbose` (shows native MediaPipe and OpenCV logs).

## Usage

```
handexit [--app zoom|meet|teams] [--camera 0] [--video path.mp4]
         [--no-vcam] [--no-preview] [--dry-run | --live]
         [--width 1280 --height 720 --fps 30] [--config-dir DIR] [--debug]
```

```bash
handexit --no-vcam --dry-run --debug     # first run: preview only
handexit --app zoom --dry-run            # with virtual camera
```

In your meeting app, choose **"OBS Virtual Camera"** as the camera.

## Default gestures

| Gesture | Hold | Does |
|---|---|---|
| ✌️ victory | 1.5 s | Fake bad connection: glitchy frozen video plus a mic mute |
| 🖐 open palm | 2 s, then a 3-2-1 countdown | Emergency exit: posts a chat message, then leaves the meeting |
| ☝️ point up | 1 s | Plays a doorbell sound |
| 👍 thumb up | 0.4 s | Thumbs-up emoji burst |
| ❤️ heart hands (two hands) | 0.5 s | Floating hearts |
| ✊ fist | 0.8 s | Confetti. During a countdown it **cancels** instead |
| 🤟 love you | 0.6 s | Fireworks |
| 🤙 call me | 1 s | Pause or resume all gestures |

You can edit all of these in `config/gestures.yaml`.

## Configuration

- `config/settings.yaml`: camera, resolution, fps, target app, thresholds, output and
  meeting shortcuts.
- `config/gestures.yaml`: gesture-to-effect and gesture-to-action bindings.

HandExit checks both files at startup. If a value is wrong, it stops with a message that
names the bad key, for example
`settings.yaml: camera.fps: expected an integer, got 'fast'`. Unknown keys are rejected
too, so typos don't get silently ignored.

### Dry-run mode (on by default)

HandExit ships with `dry_run: true`. In dry-run mode, actions only **log** what they would
do and never send keystrokes. Once you've tried it in a throwaway meeting, you can turn it
off in one of two ways:

- Run with `--live` for a single session, or
- Set `dry_run: false` in `config/settings.yaml`.

### Meeting shortcuts: check them

Shortcuts differ by app version and region. Check the `app_profiles` section in
`config/settings.yaml` against your app before you use `--live`.

## Permissions

| Permission | Why | Where |
|---|---|---|
| **Camera** | Read your webcam | System Settings → Privacy & Security → Camera → your terminal or IDE |
| **Accessibility** | Send meeting shortcuts (only needed for `--live`) | System Settings → Privacy & Security → Accessibility → your terminal or IDE |
| **Input Monitoring** | Global pause hotkey ⌃⌥P (optional) | System Settings → Privacy & Security → Input Monitoring |

## Warnings

- **Turn off macOS gesture Reactions** during calls (Control Center → Video Effects →
  Reactions). Otherwise macOS fires its own effects alongside HandExit's.
- Destructive actions (leaving, sending messages) always need a hold **plus** a
  countdown. A ✊ fist or taking your hands out of frame cancels them.

## Development

```bash
pytest -q
```

Build progress (see `CLAUDE.md`):

- [x] Phase 1: scaffold, config and environment check
- [ ] Phase 2: tracking (camera, MediaPipe, custom gestures, preview)
- [ ] Phase 3: gesture engine and HUD
- [ ] Phase 4: effects and virtual camera
- [ ] Phase 5: actions
- [ ] Phase 6: polish (menu bar, hotkey)
