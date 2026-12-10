# HandExit 🖐️🚪

Control your meetings with hand gestures. HandExit watches your Mac's camera and responds
to gestures with **meeting exit actions** (fake bad connection, emergency leave, excuse
sounds) and **fun effects** (emoji bursts, confetti, hearts). It sends the processed video
out through the OBS virtual camera, so people on Zoom, Google Meet or Microsoft Teams see
the effects too.

> **Status:** Phase 4 of 6. Gestures trigger video effects, which go out through the
> OBS virtual camera. Meeting actions (mute, chat message, leave, sounds) arrive in
> Phase 5. Until then, an action trigger only shows a toast in the preview.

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

In your meeting app, choose **"OBS Virtual Camera"** as the camera. You don't need to
keep OBS open: HandExit feeds the virtual camera directly. If the virtual camera isn't
available, HandExit prints one message explaining how to fix it and carries on with the
preview only.

**Check that the virtual camera works:** run `handexit --app zoom --dry-run`, open
**Photo Booth** or **FaceTime**, and pick **OBS Virtual Camera** from the Camera menu
(Photo Booth) or the Video menu (FaceTime). Then hold 👍. The burst should show up
there too.

**Mirroring:** the preview window is mirrored like a selfie view. The virtual camera
sends the true image, like a real webcam. Meeting apps (FaceTime, Zoom, Meet, Teams)
mirror your self-view on your screen only, while everyone else sees you the right way
round, with readable text and the glitch banner in the top-left corner. If your app
shows you flipped, set `output.vcam_mirror: true`.

The virtual camera shows your video plus the effects, and **never the HUD** (skeleton,
rings, countdown, status, toasts). The HUD appears only in the preview window. To send
the HUD too, for example for a demo, set `output.hud_in_vcam: true`.

### What you'll see

`handexit --no-vcam` opens a preview window with:

- a skeleton over each detected hand (orange for your right hand, blue for your left),
- a label by the wrist, for example `R: victory 0.93`. Green means a built-in gesture,
  pink means a custom one (`call_me` 🤙, `heart_hands` ❤️) and white means `none`,
- a status pill in the top-right corner (`* LIVE` or `|| PAUSED`, `DRY RUN` and the fps),
- a **progress ring** at your wrist while you hold a bound gesture. When it fills, the
  binding triggers and a toast at the bottom says what would happen,
- a big **3-2-1 countdown** before destructive actions (🖐 emergency exit). The countdown
  always shows, even when the rest of the HUD is hidden.

With `--debug`, the terminal logs every gesture change, plus the fps and per-stage timing
every 5 seconds.

| Key (in the preview window) | Does |
|---|---|
| `q` or `Esc` | Quit (closing the window works too) |
| `p` | Pause or resume gestures |
| `d` | Turn dry-run on or off |
| `h` | Show or hide the HUD (skeleton, labels, status) |

`--video clip.mp4` plays a file instead of the webcam. It loops, and it's mirrored just
like the camera, so you can test without a webcam.

The view is mirrored like a selfie camera (`camera.mirror: true`), so "Right" always means
*your* right hand. Custom gestures are rules on the hand landmarks, so they work at any
distance and tilt. If `heart_hands` is hard to trigger, raise
`engine.heart_hands_threshold` in `settings.yaml` (it's the fingertip gap allowed, as a
fraction of hand size).

### Effects

| Effect | Looks like |
|---|---|
| `emoji_burst` | 8–15 emoji fly up from your hand, spin, shrink and fade out (~1.5 s). Set the emoji and count with `params: { emoji: "👍", count: 12 }` |
| `particles` / `confetti` | Coloured paper bursts up from your hand, tumbles and falls |
| `particles` / `hearts` | ❤️ sprites float up from your hands, swaying |
| `particles` / `fireworks` | 2–3 glowing bursts with trails across the top of the frame |
| `glitch` | Your video freezes, then pixelates, tears, splits colours and drops to black now and then, under a "⚠️ Your internet connection is unstable" banner. Lasts `duration_ms` (default 8 s), then fades back to live |

HandExit draws emoji with Apple's emoji font and caches them in `assets/emoji_cache/`.
If the font is missing, it uses plain coloured circles instead. At most
`output.max_particles` (default 400) particles are on screen at once; the oldest go first.

### How triggering works

- **Smoothing:** a gesture counts only if it shows up in at least 70% of the last 8
  frames (`engine.smoothing_window` / `engine.smoothing_ratio`). Brief misdetections are
  ignored.
- **Hold:** keep the gesture up for its `hold_ms` (the ring fills). Letting go early
  cancels.
- **Once per hold:** a binding fires once, then waits until you lower the gesture. Holding
  👍 doesn't spam bursts.
- **Cooldown:** after firing, a binding can't fire again for `cooldown_ms`.
- **Countdown:** bindings with `confirm_ms` (🖐 emergency exit) show a 3-2-1 countdown
  after the hold. You can relax your hand during it. **To cancel, make a ✊ fist or take
  your hands out of frame.** That fist doesn't also fire confetti. While a countdown
  runs, every other gesture is ignored.
- **Pause:** 🤙 (hold 1 s) or `p` in the preview pauses all gestures except 🤙 itself.
  Pausing during a countdown cancels it. The global ⌃⌥P hotkey comes with the
  menu-bar app in Phase 6.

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
- [x] Phase 2: tracking (camera, MediaPipe, custom gestures, preview)
- [x] Phase 3: gesture engine and HUD
- [x] Phase 4: effects and virtual camera
- [ ] Phase 5: actions
- [ ] Phase 6: polish (menu bar, hotkey)
