# CLAUDE.md — HandExit 🖐️🚪

A macOS app that watches hand gestures through the built-in camera and responds with
**meeting exit actions** (fake bad connection, emergency leave, excuse sounds) and
**fun effects** (emoji bursts, confetti, hearts). The processed video goes out through a
virtual camera, so other people on Zoom, Google Meet or Microsoft Teams see the effects.

You (Claude Code) are building the whole project. Work **phase by phase** (see "Build Plan").
Finish each phase's acceptance criteria and tests before you start the next one.

---

## Target environment

- macOS 14+ (Sonoma or later), Apple Silicon first. Intel Macs should work but aren't a priority.
- Python **3.11 or 3.12**. Don't use 3.13 until MediaPipe has arm64 macOS wheels for it.
- OBS Studio 30+ installed (`brew install --cask obs`). It supplies the macOS virtual camera
  that `pyvirtualcam` writes to. The user has to open OBS once and click
  "Start Virtual Camera" one time so the system extension gets installed.

## Tech stack

| Concern | Library | Notes |
|---|---|---|
| Camera | `opencv-python` | `cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)` |
| Hand tracking | `mediapipe` (Tasks API, `GestureRecognizer`) | Use **VIDEO** running mode with `recognize_for_video(image, timestamp_ms)` so the loop stays synchronous and simple |
| Custom gestures | Rules on MediaPipe's 21 hand landmarks | For gestures the built-in model doesn't know (🤙, heart hands) |
| Rendering | `numpy`, OpenCV, `Pillow` | Draw effects on BGR frames with numpy alpha blending |
| Emoji art | Pillow + Apple Color Emoji font | See "Emoji rendering" |
| Virtual camera | `pyvirtualcam` (backend `obs`) | Expects **RGB** frames at a fixed size and fps |
| Keystrokes | `pynput` | Needs the Accessibility permission |
| App control | AppleScript via `subprocess.run(["osascript", "-e", ...])` | Brings the meeting app to the front, finds the Meet tab in Chrome |
| Sounds | `afplay` via non-blocking `subprocess.Popen` | Built into macOS |
| Config | `PyYAML` + `dataclasses` | No heavy frameworks |
| Menu bar (optional, Phase 6) | `rumps` | |
| Tests | `pytest` | |

Keep dependencies to this list. Ask before adding anything else.

---

## Repository layout

```
handexit/
├── CLAUDE.md
├── README.md                  # user-facing setup + usage + permissions guide
├── pyproject.toml             # deps, entry point `handexit = handexit.main:cli`
├── config/
│   ├── gestures.yaml          # gesture → action/effect bindings
│   └── settings.yaml          # camera, resolution, fps, target app, thresholds
├── models/
│   └── .gitkeep               # gesture_recognizer.task downloaded here by script
├── assets/
│   ├── sounds/                # doorbell.mp3, phone_ring.mp3, etc. (generate or royalty-free)
│   └── emoji_cache/           # rendered emoji PNGs (gitignored)
├── scripts/
│   ├── download_model.py      # fetch gesture_recognizer.task
│   ├── check_env.py           # diagnose camera, OBS vcam, Accessibility, Python version
│   └── make_sounds.py         # synthesize placeholder sounds with numpy → .wav
├── handexit/
│   ├── __init__.py
│   ├── main.py                # CLI + main loop
│   ├── config.py              # load/validate YAML into dataclasses
│   ├── camera.py              # Camera source (webcam or video file)
│   ├── tracking/
│   │   ├── recognizer.py      # MediaPipe wrapper → HandFrame objects
│   │   ├── custom_gestures.py # landmark-rule gestures
│   │   └── engine.py          # smoothing, hold timers, cooldowns, state machine
│   ├── effects/
│   │   ├── base.py            # Effect protocol: update(dt) / draw(frame) / done
│   │   ├── emoji_burst.py
│   │   ├── particles.py       # confetti, hearts, fireworks
│   │   ├── glitch.py          # freeze + pixelate + jitter + "unstable" banner
│   │   ├── hud.py             # hold-progress ring, status pill, countdowns
│   │   └── manager.py         # active-effect list, z-order, lifetime
│   ├── actions/
│   │   ├── base.py            # Action protocol + DRY_RUN support
│   │   ├── apps.py            # per-app shortcut profiles (zoom, meet, teams)
│   │   ├── keyboard.py        # pynput wrapper
│   │   ├── applescript.py     # activate app, focus Meet tab, etc.
│   │   ├── sounds.py
│   │   └── sequences.py       # composite actions (chat msg → wait → leave)
│   ├── output/
│   │   ├── vcam.py            # pyvirtualcam wrapper (graceful if OBS missing)
│   │   └── preview.py         # cv2.imshow local preview window
│   └── emoji.py               # render + cache emoji PNGs
└── tests/
    ├── fixtures/              # synthetic landmark sequences (JSON)
    ├── test_engine.py
    ├── test_custom_gestures.py
    ├── test_effects.py
    ├── test_actions.py
    └── test_config.py
```

---

## Architecture

The per-frame pipeline, in a single loop on the **main thread**:

```
Camera.read()  →  mirror (flip horizontally)
  → downscale copy to ~640px wide → Recognizer.process(frame, ts_ms) → [HandFrame]
  → CustomGestures.classify(HandFrame) (adds custom labels)
  → GestureEngine.update(hand_frames, now) → [Event]   (GestureStarted / HoldProgress / Triggered / Cancelled)
  → dispatch Events → EffectManager.spawn(...) / ActionRunner.run(...)
  → EffectManager.update(dt); EffectManager.draw(full_res_frame)
  → HUD.draw(full_res_frame, engine_state)
  → VirtualCam.send(frame) and/or Preview.show(frame)
```

Rules:
- **macOS GUI calls (`cv2.imshow`, `rumps`) have to run on the main thread.** Long actions
  (sequences with waits, AppleScript calls) run on a small `ThreadPoolExecutor` so they never
  block the frame loop.
- Run recognition on the **downscaled** frame and draw on the **full-resolution** frame.
  Landmarks are normalized (0–1), so they map back to the full frame directly.
- Target **30 fps at 1280×720** on Apple Silicon. Log the average fps and per-stage timing
  every 5 seconds when `--debug` is on.
- Every module works headless. `--no-preview` and `--no-vcam` must both work.

### Data types (put in `tracking/recognizer.py` or a `types.py`)

```python
@dataclass
class HandFrame:
    handedness: Literal["Left", "Right"]
    landmarks: np.ndarray        # (21, 3) normalized x, y, z
    gesture: str                 # canonical name, e.g. "victory"
    score: float
```

### Gesture names

Map MediaPipe's built-in labels to snake_case names:
`Closed_Fist→fist`, `Open_Palm→open_palm`, `Pointing_Up→point_up`, `Thumb_Down→thumb_down`,
`Thumb_Up→thumb_up`, `Victory→victory`, `ILoveYou→love_you`, `None→none`.

Custom gestures built from landmark rules:
- `call_me` 🤙: thumb and pinky extended, the other three fingers curled.
- `heart_hands` ❤️: **two hands**, index fingertips touching and thumb tips touching, both
  under a distance threshold relative to hand size.
- Compare distances to hand size (wrist → middle-finger MCP distance) so the rules work at
  any distance from the camera.

### Gesture engine (most important for safety and feel)

Each binding in `gestures.yaml` has `hold_ms`, `cooldown_ms`, and optionally `confirm_ms`.
- **Smoothing:** a gesture counts as "present" only if it shows up in ≥ 70% of the last N
  frames (N ≈ 8). This stops flicker.
- **Hold:** the gesture has to stay present continuously for `hold_ms` before it triggers.
  Send `HoldProgress(0..1)` events so the HUD can draw a progress ring by the hand.
- **Cooldown:** a binding can't trigger again until `cooldown_ms` has passed.
- **Confirm countdown (destructive actions only):** after the hold, show a 3-2-1 countdown
  on the preview. Making a `fist` or taking all hands out of frame during the countdown
  **cancels** it.
- **Global pause:** the `call_me` gesture (and a hotkey, default ⌃⌥P) turns all bindings
  on and off. Show the paused state in the HUD.
- The engine is **pure logic** (`update(hands, now_ms) -> list[Event]`) with no I/O, so it
  can be fully unit-tested with synthetic sequences.

---

## Default bindings (`config/gestures.yaml`)

```yaml
bindings:
  - gesture: victory          # ✌️
    hold_ms: 1500
    cooldown_ms: 10000
    effect: glitch            # freeze + pixelate + jitter + "Your connection is unstable" banner
    action: fake_bad_connection   # also mutes mic in the target app
    duration_ms: 8000

  - gesture: open_palm        # 🖐
    hold_ms: 2000
    confirm_ms: 3000
    cooldown_ms: 30000
    action: emergency_exit    # send chat message → wait 3s → leave meeting
    params:
      message: "So sorry — something urgent came up, I have to jump! 🙏"

  - gesture: point_up         # ☝️
    hold_ms: 1000
    cooldown_ms: 8000
    action: play_sound
    params: { sound: doorbell }

  - gesture: thumb_up         # 👍
    hold_ms: 400
    cooldown_ms: 2000
    effect: emoji_burst
    params: { emoji: "👍", count: 12 }

  - gesture: heart_hands      # ❤️ (two hands)
    hold_ms: 500
    cooldown_ms: 3000
    effect: particles
    params: { kind: hearts }

  - gesture: fist             # ✊ (when not cancelling a countdown)
    hold_ms: 800
    cooldown_ms: 4000
    effect: particles
    params: { kind: confetti }

  - gesture: love_you         # 🤟
    hold_ms: 600
    cooldown_ms: 4000
    effect: particles
    params: { kind: fireworks }

  - gesture: call_me          # 🤙
    hold_ms: 1000
    cooldown_ms: 1500
    action: toggle_pause
```

---

## Effects spec

All effects follow `Effect` in `effects/base.py`: `update(dt: float)`, `draw(frame: np.ndarray)`,
and `done: bool`. Effects spawn at the **hand's position** when that makes sense (emoji
burst, hearts) and full-screen otherwise (glitch, fireworks).

- **emoji_burst:** 8–15 emoji sprites with random upward velocity, gravity, rotation,
  shrink and fade-out over about 1.5s. Use numpy alpha blending, and clip at frame edges.
- **particles:** `confetti` (colored rectangles, tumbling, gravity), `hearts` (❤️ sprites
  floating up with a sine-wave sway), `fireworks` (2–3 radial bursts with trails).
- **glitch (fake bad connection):** freeze the last good frame, then cycle through
  pixelation (downscale to 1/16 and upscale with nearest-neighbor), horizontal slice jitter,
  RGB channel offset, and the occasional full black frame. Overlay a Zoom-style banner,
  "⚠️ Your internet connection is unstable", in the top-left corner. Run for `duration_ms`,
  then fade back to live video.
- **hud:** a hold-progress ring around the hand's wrist, the countdown digits, and a small
  status pill (`● LIVE`, `⏸ PAUSED`, `DRY RUN`). **The HUD only appears in the local
  preview by default** (`settings.hud_in_vcam: false`), so other people never see it.

Cap active particles at about 400 total. Drop the oldest ones first.

### Emoji rendering

Render emoji at runtime with Pillow, using
`/System/Library/Fonts/Apple Color Emoji.ttc` at **size 160** (that bitmap font only
supports certain sizes) with `embedded_color=True`. Trim the transparent edges, save to
`assets/emoji_cache/<codepoints>.png`, and resize when needed. If the font can't be loaded,
fall back to a colored circle with the text drawn on it, and log a warning. Don't commit
any third-party emoji image files.

---

## Actions spec

Every action supports **dry-run mode** (`--dry-run` or `settings.dry_run: true`). In
dry-run mode it logs what it *would* do and never sends keystrokes. **Dry-run is the
default the first time the app starts** (the `settings.yaml` that ships has
`dry_run: true`), and the README explains how to turn it off.

### App profiles (`actions/apps.py`), all overridable in `settings.yaml`

Shortcuts change between app versions. Keep them in config, and note in the README that
users should check them.

| Action | Zoom (`zoom.us`) | Google Meet (Chrome tab) | Teams (`Microsoft Teams`) |
|---|---|---|---|
| Toggle mic | ⌘⇧A | ⌘D | ⌘⇧M |
| Toggle camera | ⌘⇧V | ⌘E | ⌘⇧O |
| Open chat | ⌘⇧H | ⌘⌃C | (open via UI; best effort) |
| Leave | ⌘W, then Return to confirm | close the Meet tab (⌘W) | ⌘⇧H |

- Before sending keys, **bring the target app to the front** with AppleScript. For Meet,
  use AppleScript to find the Chrome window or tab whose URL contains `meet.google.com`
  and focus it. If it can't be found, log the problem, show a HUD toast, and stop. Never
  send keys to the wrong app.
- `emergency_exit` sequence: activate app → open chat → type the message (with `pynput`
  `type()`) → Return → wait 3s → leave. Every step checks for cancellation and is logged.
- `fake_bad_connection`: mute the mic (if `settings.mute_on_glitch`) plus the glitch
  effect. When the effect ends, **don't** unmute automatically; show a HUD reminder instead.
- `play_sound`: `afplay` on the speakers so the mic picks the sound up naturally. Include
  `scripts/make_sounds.py`, which synthesizes placeholder `doorbell.wav` (two-tone chime)
  and `phone_ring.wav` with numpy, so nothing has to be downloaded.
- If the Accessibility permission is missing, catch the failure, log clear instructions
  (System Settings → Privacy & Security → Accessibility → enable your terminal or IDE),
  and keep the video effects running.

---

## CLI (`handexit/main.py`)

```
handexit [--app zoom|meet|teams] [--camera 0] [--video path.mp4]
         [--no-vcam] [--no-preview] [--dry-run | --live]
         [--width 1280 --height 720 --fps 30] [--debug]
```

- `--video` plays a file instead of the webcam (looped), so things can be tested without a
  camera.
- In the preview window: `q` quits, `p` pauses, `d` turns dry-run on or off, `h` shows or
  hides the HUD.
- On exit, release the camera, close the virtual camera, and shut down the executor.

If OBS's virtual camera isn't available, keep running with only the local preview and
print a single clear message about how to fix it (install OBS, start the virtual camera
once).

---

## Build plan

Complete each phase in order. After each phase, run `pytest`, update the README, and
summarize what works and what the user needs to test by hand (camera behavior can't be
tested in CI).

1. **Scaffold & env:** `pyproject.toml`, layout, `config.py`, `scripts/download_model.py`
   (downloads `gesture_recognizer.task` from Google's MediaPipe model storage into
   `models/`), and `scripts/check_env.py` (checks the Python version, camera opens, model
   is present, `pyvirtualcam` can open the OBS camera, `pynput` can post events).
   *Done when:* `python scripts/check_env.py` prints a clear pass/fail table.
2. **Tracking:** camera + recognizer + custom gestures + preview showing landmarks and the
   current gesture label with its confidence.
   *Done when:* `handexit --no-vcam` shows a live skeleton and labels, and custom-gesture
   tests pass.
3. **Gesture engine + HUD:** smoothing, hold, cooldown, confirm or cancel, pause, progress
   ring.
   *Done when:* the engine has ≥ 90% test coverage with synthetic sequences, covering
   flicker rejection, hold completion, cooldown blocking, countdown cancelled by fist and
   by the hand leaving, and the pause toggle.
4. **Effects + virtual camera:** emoji burst, particles, glitch, effect manager, and
   `pyvirtualcam` output.
   *Done when:* effects render on test frames without errors (shape and dtype checks, no
   out-of-bounds writes at the frame edges), and "OBS Virtual Camera" shows the effects in
   the macOS Photo Booth or FaceTime camera picker.
5. **Actions:** app profiles, AppleScript activation, keyboard, sounds, sequences,
   dry-run.
   *Done when:* tests run every action in dry-run and check the logged steps, and running
   `--live` with `--app zoom` in a test meeting mutes the mic, posts to chat and leaves.
6. **Polish (optional):** a `rumps` menu-bar app (pause, choose app, dry-run toggle,
   quit), a global hotkey, a `launchd` or "open at login" note in the README, and fps
   tuning.

---

## Coding conventions

- Type hints everywhere, small modules, and no global state beyond the config object.
- Use `logging` (not `print`) with a name per module. `--debug` sets the level to DEBUG.
- Frames stay **BGR uint8** inside the pipeline and are converted to RGB only in
  `output/vcam.py` and before MediaPipe.
- Mirror the frame **before** recognition so on-screen left and right match what the user
  sees. Account for MediaPipe's handedness label being from the camera's point of view.
- Config errors should fail fast with a readable message that names the bad YAML key.
- Never call `time.sleep` in the frame loop.

## Safety rules (don't skip)

- Destructive actions (`emergency_exit`, anything that leaves a meeting or sends a message)
  **must** have a hold, a confirm countdown and a cancel path.
- Ship with dry-run on.
- Never send keystrokes unless the target app was confirmed to be in front.
- Tests must never send real keystrokes or run real AppleScript. Mock `keyboard.py` and
  `applescript.py`.

## Things to warn the user about in the README

- Turn off macOS's built-in gesture **Reactions** (Control Center → Video Effects →
  Reactions) during calls, or they'll fire alongside HandExit.
- Permissions needed: **Camera** (Terminal or IDE), **Accessibility** (to send keystrokes),
  and **Input Monitoring** (only for the global hotkey).
- In the meeting app, choose **"OBS Virtual Camera"** as the camera.
- Meeting shortcuts differ by version and region, so check them in `settings.yaml`.

## Commands

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_model.py
python scripts/make_sounds.py
python scripts/check_env.py
handexit --no-vcam --dry-run --debug     # first run: preview only
handexit --app zoom --dry-run            # with virtual camera
pytest -q
```
