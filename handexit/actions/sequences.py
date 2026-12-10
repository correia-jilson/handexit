"""Composite actions and the runner that executes them off the frame loop.

- ``fake_bad_connection``: mute the mic (if ``mute_on_glitch``); the glitch effect is
  spawned separately. Never unmutes automatically: the HUD shows a reminder instead.
- ``emergency_exit``: activate app → open chat → type message → Return → wait → leave.
- ``play_sound``: ``afplay`` a sound from ``assets/sounds``.

Actions run on a small thread pool; keyboard/menu actions are serialized with a lock so
two sequences never interleave keystrokes.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

from handexit.actions.applescript import AppleScript
from handexit.actions.apps import resolve_profile
from handexit.actions.base import (
    ActionCancelled,
    ActionContext,
    ActionError,
    MeetingTarget,
    Notice,
)
from handexit.actions.keyboard import AccessibilityError, Keyboard
from handexit.actions.sounds import SoundError, SoundPlayer
from handexit.config import Binding, Settings

log = logging.getLogger(__name__)

DEFAULT_EXIT_MESSAGE = "So sorry — something urgent came up, I have to jump! 🙏"
CHAT_OPEN_SETTLE_MS = 800
LEAVE_CONFIRM_SETTLE_MS = 500


@dataclass
class ActionResult:
    name: str
    ok: bool
    steps: list[str]
    error: str = ""
    cancelled: bool = False


class ActionRunner:
    def __init__(
        self,
        settings: Settings,
        notify: Callable[[Notice], None],
        *,
        script: AppleScript | None = None,
        keyboard: Keyboard | None = None,
        sounds: SoundPlayer | None = None,
        executor: ThreadPoolExecutor | None = None,
        sleep: Callable[[float], None] | None = None,
        waiter: Callable[[threading.Event, float], bool] | None = None,
    ) -> None:
        self.settings = settings  # read live: 'd' toggles dry_run at runtime
        self.notify = notify
        self.script = script or AppleScript()
        self.keyboard = keyboard or Keyboard()
        self.sounds = sounds or SoundPlayer()
        self.executor = executor or ThreadPoolExecutor(max_workers=2, thread_name_prefix="action")
        self._sleep = sleep
        self._waiter = waiter
        self._ui_lock = threading.Lock()
        self._active: set[ActionContext] = set()
        self._active_lock = threading.Lock()

    # ------------------------------------------------------------------ public

    def run(self, binding: Binding) -> Future[ActionResult] | None:
        """Start ``binding.action`` in the background; returns its Future (None if no-op)."""
        name = binding.action
        if name is None or name == "toggle_pause":
            return None
        handler = self._handlers().get(name)
        if handler is None:
            log.error("Unknown action %r", name)
            return None
        ctx = ActionContext(name=name, dry_run=self.settings.dry_run, notify=self.notify)
        if self._sleep is not None:
            ctx.sleep = self._sleep
        if self._waiter is not None:
            ctx.waiter = self._waiter
        with self._active_lock:
            self._active.add(ctx)
        return self.executor.submit(self._execute, handler, binding, ctx)

    def run_sync(self, binding: Binding) -> ActionResult | None:
        fut = self.run(binding)
        return None if fut is None else fut.result()

    def cancel_all(self, reason: str = "") -> int:
        """Cancel every running action; returns how many were running."""
        with self._active_lock:
            active = list(self._active)
        for ctx in active:
            ctx.cancel.set()
        if active:
            log.info("Cancelling %d running action(s)%s", len(active), f" ({reason})" if reason else "")
        return len(active)

    @property
    def busy(self) -> bool:
        with self._active_lock:
            return bool(self._active)

    def shutdown(self) -> None:
        self.cancel_all("shutting down")
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.sounds.stop_all()

    # ------------------------------------------------------------------ execution

    def _handlers(self) -> dict[str, Callable[[Binding, ActionContext], None]]:
        return {
            "fake_bad_connection": self._fake_bad_connection,
            "emergency_exit": self._emergency_exit,
            "play_sound": self._play_sound,
        }

    def _execute(self, handler: Callable[[Binding, ActionContext], None], binding: Binding,
                 ctx: ActionContext) -> ActionResult:
        try:
            handler(binding, ctx)
            if ctx.problems:
                self.notify(Notice(f"DRY RUN: live would fail: {ctx.problems[0]}"[:90], "warn"))
            return ActionResult(ctx.name, not ctx.problems, ctx.steps, "; ".join(ctx.problems))
        except ActionCancelled:
            log.info("[%s] cancelled", ctx.name)
            self.notify(Notice(f"{ctx.name.replace('_', ' ')} cancelled", "warn"))
            return ActionResult(ctx.name, False, ctx.steps, "cancelled", cancelled=True)
        except AccessibilityError as exc:
            log.error("[%s] %s", ctx.name, exc)
            self.notify(Notice("No Accessibility permission: see the terminal", "error"))
            return ActionResult(ctx.name, False, ctx.steps, str(exc))
        except (ActionError, SoundError) as exc:
            log.error("[%s] %s", ctx.name, exc)
            self.notify(Notice(f"{ctx.name.replace('_', ' ')}: {exc}"[:90], "error"))
            return ActionResult(ctx.name, False, ctx.steps, str(exc))
        except Exception as exc:  # noqa: BLE001 - never kill the worker silently
            log.exception("[%s] unexpected error", ctx.name)
            self.notify(Notice(f"{ctx.name} failed: {exc}"[:90], "error"))
            return ActionResult(ctx.name, False, ctx.steps, str(exc))
        finally:
            with self._active_lock:
                self._active.discard(ctx)

    def _target(self, ctx: ActionContext) -> MeetingTarget:
        s = self.settings
        return MeetingTarget(s.target_app, resolve_profile(s), ctx, self.script, self.keyboard)

    def _preflight(self, ctx: ActionContext) -> None:
        """Fail fast (before touching any app) if keystrokes can't work."""
        if not ctx.dry_run:
            self.keyboard.check()

    # ------------------------------------------------------------------ actions

    def _fake_bad_connection(self, binding: Binding, ctx: ActionContext) -> None:
        if not self.settings.mute_on_glitch:
            ctx.step("leave the mic alone (mute_on_glitch is off)")
            return
        target = self._target(ctx)
        if target.step_for("toggle_mic") is None:
            target.send("toggle_mic", "mute the mic")  # logs the skip
            self.notify(Notice(f"Can't mute in {target.label}: set app_profiles.{target.app}.toggle_mic",
                               "warn"))
            return
        with self._ui_lock:
            self._preflight(ctx)
            target.activate()
            target.send("toggle_mic", "mute the mic")
        self.notify(Notice(f"{'DRY RUN: would mute' if ctx.dry_run else 'Muted'} in {target.label}",
                           "ok", kind="" if ctx.dry_run else "muted"))

    def _emergency_exit(self, binding: Binding, ctx: ActionContext) -> None:
        target = self._target(ctx)
        message = str(binding.params.get("message", DEFAULT_EXIT_MESSAGE))
        wait_ms = int(binding.params.get("wait_ms", 3000))
        with self._ui_lock:
            self._preflight(ctx)
            target.activate()
            if message and target.step_for("open_chat") is not None:
                target.send("open_chat", "open the chat")
                ctx.wait(CHAT_OPEN_SETTLE_MS)
                target.type_text(message)
                target.press_return()
                self.notify(Notice("DRY RUN: would post the message" if ctx.dry_run
                                   else "Message posted", "ok"))
            elif message:
                ctx.step(f"skip the chat message: {target.label} has no open_chat step")
            ctx.step(f"wait {wait_ms / 1000:g}s")
            ctx.wait(wait_ms)
            target.activate()  # the user may have clicked elsewhere meanwhile
            if not target.send("leave", "leave the meeting"):
                raise ActionError(f"can't leave: set app_profiles.{target.app}.leave")
            if target.step_for("leave_confirm") is not None:
                ctx.wait(LEAVE_CONFIRM_SETTLE_MS)
                target.send("leave_confirm", "confirm leaving")
        self.notify(Notice(f"DRY RUN: would leave {target.label}" if ctx.dry_run
                           else f"Left {target.label}", "ok"))

    def _play_sound(self, binding: Binding, ctx: ActionContext) -> None:
        name = str(binding.params.get("sound", ""))
        path = self.sounds.resolve(name)  # fail in dry-run too if the file is missing
        ctx.step(f"play {path.name} through the speakers")
        if ctx.dry_run:
            self.notify(Notice(f"DRY RUN: would play {name}", "info"))
            return
        self.sounds.play(name)
        self.notify(Notice(f"Playing {name}", "ok"))

