# HandExit 🖐️🚪

Control your meetings with hand gestures. HandExit watches your Mac's camera and responds
to gestures with **meeting exit actions** (fake bad connection, emergency leave, excuse
sounds) and **fun effects** (emoji bursts, confetti, hearts). It sends the processed video
out through the OBS virtual camera, so people on Google Meet, FaceTime, WhatsApp, Zoom
or Microsoft Teams see the effects too.

> **Status:** Phase 5 of 6, plus a one-hand gesture pack (👌 🤘 🫰 👉 🤌 🤞) a two-hand pack (✖️ 👐 T 🙏 🖼) and motion gestures (👋 swipes, fist burst, air circle). Gestures trigger video effects (through the OBS virtual
> camera) and meeting actions (mute, chat message, leave, excuse sounds). Actions run in
> **dry-run** until you turn it off. Phase 6 (optional) adds a menu-bar app.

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
python scripts/make_sounds.py      # makes assets/sounds/doorbell.wav, phone_ring.wav and pew.wav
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
handexit [--app meet|facetime|whatsapp|zoom|teams] [--camera 0] [--video path.mp4]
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
  pink means a custom one (`call_me` 🤙, `ok_sign` 👌, `heart_hands` ❤️, …) and white means `none`,
- a status pill in the top-right corner (`* LIVE` or `|| PAUSED`, `DRY RUN` and the fps),
- a **progress ring** at your wrist while you hold a bound gesture. When it fills, the
  binding triggers and a toast at the bottom says what would happen,
- a big **3-2-1 countdown** before destructive actions (🤙 emergency exit). The countdown
  always shows, even when the rest of the HUD is hidden.

With `--debug`, the terminal logs every gesture change, plus the fps and per-stage timing
every 5 seconds.

| Key (in the preview window) | Does |
|---|---|
| `q` or `Esc` | Quit (closing the window works too) |
| `p` | Pause or resume gestures |
| `d` | Turn dry-run on or off |
| `h` | Show or hide the HUD (skeleton, labels, status) |
| `s` | In 3 s, save the hands in view (3 frames) to `tests/fixtures/captures/`, for tuning gesture rules. The delay leaves both hands free |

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
| `particles` / `mini_hearts` | A quick flurry of small 💗 from your fingertips |
| `checkmark` | A big glowing ✅ pops in where your hand is, then fades (~1.2 s) |
| `flames` | 🔥 rise along the whole bottom edge for ~2 s |
| `face_zoom` | Smoothly zooms 1.6× (`params.zoom`) on the upper centre of the frame, where your face usually is, for `duration_ms` (default 3 s), then eases back |
| `emoji_burst` + `sparkle: true` | The burst plus twinkling stars |
| `brb_screen` | A blurred, darkened freeze of the moment you turned it on, with "Be right back" on top. Stays until the gesture is repeated, fading in and out. The live video underneath is hidden |
| `thank_you` | "Thank you!" pops in near the top with sparkles (~2 s) |
| `wave_hello` | A waving 👋 at your hand with "Hi!" above it (~1.8 s) |
| `emoji_ring` | `count` emoji (default 10 ⭐) orbit around you, the far side smaller and dimmer (~2 s) |
| `explosion` | A big 💥 pops at your hand with a burst of sparks |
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
- **Still hand:** while holding, keep your hand roughly still. If your wrist moves more
  than 8% of the frame width (`engine.hold_move_limit`), or swings back and forth by
  more than 4%, the hold starts over, so waving never triggers a held gesture.
- **Once per hold:** a binding fires once, then waits until you lower the gesture. Holding
  👍 doesn't spam bursts.
- **Cooldown:** after firing, a binding can't fire again for `cooldown_ms`.
- **Countdown:** bindings with `confirm_ms` (🤙 emergency exit) show a 3-2-1 countdown
  after the hold. You can relax your hand during it. **To cancel, make a ✊ fist or take
  your hands out of frame.** That fist doesn't also fire confetti. While a countdown
  runs, every other gesture is ignored.
- **Pause:** 🖐 (hold 1 s) or `p` in the preview pauses all gestures except 🖐 itself.
  The pause gesture is whichever binding has `action: toggle_pause`.
  Pausing during a countdown cancels it. The global ⌃⌥P hotkey comes with the
  menu-bar app in Phase 6.

## Default gestures

| Gesture | Hold | Cooldown | Does |
|---|---|---|---|
| ✌️ victory | 1.5 s | 10 s | Fake bad connection: glitchy frozen video plus a mic mute |
| 🤙 call me (thumb + pinky) | 2 s, then a 3-2-1 countdown | 30 s | Emergency exit: posts a chat message, then leaves the meeting |
| 🖐 open palm | 1 s | 1.5 s | Pause or resume all gestures |
| ☝️ point up | 1 s | 8 s | Plays a doorbell sound |
| 👍 thumb up | 0.4 s | 2 s | Thumbs-up emoji burst |
| 👎 thumb down | 0.5 s | 2 s | Thumbs-down emoji burst |
| ✊ fist | 0.8 s | 4 s | Confetti. During a countdown it **cancels** instead |
| 🤟 love you (thumb + index + pinky) | 0.6 s | 4 s | Fireworks |
| ❤️ heart hands (two hands) | 0.5 s | 3 s | Floating hearts |
| 👌 OK sign (thumb + index tips touching, other three up) | 0.5 s | 2 s | Big glowing ✅ |
| 🤘 rock on (index + pinky up, thumb tucked) | 0.6 s | 3 s | 🔥 flames along the bottom |
| 🫰 finger heart (thumb crossed over the index tip, others curled) | 0.5 s | 2 s | Small hearts from your fingertips |
| 👉 finger gun (index pointing sideways, thumb up) | 0.4 s | 1.5 s | "Pew" sound + 💥 burst at your fingertip |
| 🤌 pinch (all five fingertips together) | 0.7 s | 5 s | 1.6× zoom on your face for 3 s |
| 🤞 fingers crossed (index over middle) | 0.6 s | 3 s | 🍀 burst with sparkles |
| ✖️ X (two pointing index fingers crossed mid-finger) | 0.8 s | 3 s | Toggles your mic in the meeting (Meet ⌘D) |
| 👐 both palms (two open palms side by side, not touching) | 0.8 s | 5 s | Raises or lowers your hand in the meeting (Meet ⌃⌘H) |
| T time out (one flat hand level on top, the other's fingertips under its middle) | 1 s | 3 s | Turns the "Be right back" screen on; do it again to turn it off |
| 🙏 pray (palms together, fingers up) | 0.6 s | 3 s | "Thank you!" with sparkles |
| 🖼 finger frame (two L-shapes at opposite corners of a rectangle) | 0.8 s | 5 s | Camera flash + saves a PNG of your video to `~/Pictures/HandExit/` |

🤙 ❤️ 👌 🤘 🫰 👉 🤌 🤞 ✖️ 👐 T 🙏 🖼 are recognized by HandExit's own landmark rules
(`handexit/tracking/custom_gestures.py`); the rest come from MediaPipe. A rule always
wins over MediaPipe's label, and two-hand gestures win over the one-hand gestures of the
same hands (each hand of a 🖼 alone looks like a 👉, and each hand of a 👐 like a 🖐).

### Motion gestures (no hold)

These are movements, not poses. They fire as soon as the movement is recognised, then
wait for their cooldown.

| Movement | Cooldown | Does |
|---|---|---|
| 👋 wave: open hand, 3+ changes of direction within 1.5 s (small swings, not big sweeps) | 3 s | "Hi!" and a waving 👋 at your hand |
| ⬅️ ➡️ swipe: open hand moves more than 30% of the frame width within 0.4 s | 1 s | Previous / next **effect theme** (default → party → spooky → winter). The theme name shows briefly in the preview. Bringing your hand back after a swipe doesn't count as a swipe the other way |
| 💥 fist burst: a ✊ that opens into 🖐 within 0.6 s | 3 s | An explosion at your hand. It doesn't also pause or throw confetti (unless you held the fist for its full 0.8 s first) |
| ⭕ air circle: point ☝️ (up or sideways) and draw one circle in the air within 2 s | 3 s | A ring of ⭐ spinning around you |

The open palm you wave with, the fist of a fist burst and the finger you draw a circle
with are ignored as held gestures until you lower them, and a hold restarts whenever
your fingertip swings back and forth, so a wave never also pauses
HandExit and a circle never rings the doorbell.

Motion gestures read the hand's shape from its landmarks when MediaPipe's label drops
out (a moving hand is often blurred), and a wave is measured at the fingertips, so a
wave that pivots at the wrist counts.

**Themes** restyle decoration only: confetti, fireworks and sparkle colours, and the
hearts, mini hearts, flames and ring emoji (party 🎈🎉🥳, spooky 🎃👻🦇, winter ❄️⛄).
The emoji you chose for a burst (👍, 💥, 🍀, …) keep their meaning and don't change.

**Raise both hands together** for two-hand gestures. If one hand is up on its own for
long enough, its one-hand gesture can fire first: for example a single 🖐 held for 1 s
pauses HandExit before the second palm arrives.

You can edit all of these in `config/gestures.yaml`. After changing sounds, run
`python scripts/make_sounds.py` again to create any missing `.wav` files.

## Meeting actions

| Action | Gesture | What it does in the meeting app |
|---|---|---|
| `fake_bad_connection` | ✌️ | Mutes your mic (if `mute_on_glitch: true`) while the glitch plays. It **never unmutes you automatically**: when the glitch ends, the preview reminds you that you're still muted |
| `emergency_exit` | 🤙 + countdown | Brings the app to the front → opens the chat → types the message → Return → waits 3 s → leaves |
| `toggle_mic` | ✖️ | Brings the app to the front and presses its `toggle_mic` shortcut (mute ↔ unmute) |
| `raise_hand` | 👐 | Brings the app to the front and presses its `raise_hand` shortcut (Meet ⌃⌘H, Zoom ⌥Y, Teams ⌘⇧K; none in FaceTime or WhatsApp) |
| `snapshot` | 🖼 | Saves what the virtual camera sends (effects included, HUD excluded, the right way round) as a PNG in `snapshot_dir` (default `~/Pictures/HandExit/`). It never touches the meeting app, so it also saves in dry-run |
| `cycle_theme` | ⬅️ ➡️ swipes | Switches the effect theme (`params.step`: 1 next, −1 previous). Nothing is sent to the meeting app |
| `play_sound` | ☝️ (doorbell), 👉 (pew) | Plays `assets/sounds/<sound>` through your speakers, so your mic picks it up like a real doorbell. Add your own `.wav`, `.mp3` or `.aiff` files there |

Actions run in the background, so the video never stalls. **To stop an action that's
already running**, hold ✊ or 🖐 (pause), or press `p`. For example, a ✊ during the 3-second wait
stops `emergency_exit` before it leaves.

### Supported apps

Pick one with `target_app` in `settings.yaml` (default **`meet`**) or `--app`.

| App | `--app` | Mute | Chat message | Leave | Notes |
|---|---|---|---|---|---|
| **Google Meet** (Chrome) | `meet` | ⌘D | ⌃⌘C, then type | ⌘W (closes the Meet tab) | HandExit finds the tab whose URL is a call (`meet.google.com/abc-defg-hij`) and brings it to the front. Also works with Brave or Edge: change `process_name` |
| **FaceTime** | `facetime` | *set it up* | none (FaceTime has no chat) | *set it up* | Apple doesn't document shortcuts for these. See below |
| **WhatsApp** | `whatsapp` | ⇧⌘M | skipped on purpose | Esc | Shortcuts come from third-party guides, so check them. The chat message is off because the chat that's open might not be the person you're calling |
| Zoom | `zoom` | ⇧⌘A | ⇧⌘H, then type | ⌘W, then Return | |
| Teams | `teams` | ⇧⌘M | none | ⇧⌘H | |

> **Shortcuts toggle.** If you're already muted, ✌️ *unmutes* you. Start unmuted.

### Setting up and checking the shortcuts (do this once per app)

Each entry in `app_profiles` is either a key shortcut or a **menu item** to click:

```yaml
facetime:
  process_name: "FaceTime"
  toggle_mic: "menu:Video > Mute"        # click this menu item
  leave: "cmd+w"                         # or press this shortcut
```

Menu items are more reliable than shortcuts because they don't depend on the key
combination. To see the real menus and shortcuts for **your** app version and language,
start a test call and run:

```bash
python scripts/probe_app.py "FaceTime"
python scripts/probe_app.py "WhatsApp" --grep mute end call
```

The script only *reads* the menus and prints values you can paste into `settings.yaml`.
For Google Meet, press **Shift + ?** during a call to see its shortcut list. Some guides
give ⌥⌘C instead of ⌃⌘C for the chat.

### Testing actions safely

1. **Dry-run (the default):** `handexit --app meet`. Join a Meet call, then try ✌️, 🤙 and ☝️.
   The terminal lists every step it *would* do, for example
   `[emergency_exit] DRY RUN: would open the chat: ⌃⌘C`. It also checks that Chrome is
   running and that it can find the Meet tab, and warns `live mode would stop here` if
   not. No keys are sent and no sounds play.
2. **Live, in a throwaway call:** start a Meet call with only yourself and run
   `handexit --app meet --live`. The first time, macOS asks whether your terminal may
   control *Google Chrome* and *System Events*. Allow both.
3. Then try the same in FaceTime and WhatsApp test calls, after filling in their profiles.

**Built-in safety:**
- Before **every** keystroke, HandExit checks that the target app is the front app, and
  for Meet that the active tab is the call. If you switch to another app mid-sequence,
  it stops instead of typing into the wrong window.
- Apps that aren't running are never launched.
- Without the Accessibility permission, actions stop before touching anything, and the
  terminal explains how to grant it. Effects keep working.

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
`config/settings.yaml` against your app before you use `--live`. See
[Setting up and checking the shortcuts](#setting-up-and-checking-the-shortcuts-do-this-once-per-app).

## Permissions

| Permission | Why | Where |
|---|---|---|
| **Camera** | Read your webcam | System Settings → Privacy & Security → Camera → your terminal or IDE |
| **Accessibility** | Send meeting shortcuts and click menus (only needed for `--live`, and for `probe_app.py`) | System Settings → Privacy & Security → Accessibility → your terminal or IDE |
| **Automation** | Find the Meet tab, bring apps to the front, check which app is in front | macOS asks the first time ("… wants to control Google Chrome / System Events"). Click Allow. Change it later in System Settings → Privacy & Security → Automation |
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
- [x] Phase 5: actions
- [ ] Phase 6: polish (menu bar, hotkey)
