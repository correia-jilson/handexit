"""Action plumbing: dry-run, cancellation, step logging, and the meeting-app target.

Safety rules enforced here:
- **Dry-run** logs every step as "would …" and never activates apps, clicks menus, sends
  keystrokes or plays sounds. It still runs read-only checks (is the app running, is
  there a Meet tab) so problems show up before going live.
- **Keys only go to a confirmed target:** :meth:`MeetingTarget.send` re-checks that the
  target app (and, for Meet, a Meet call tab) is frontmost before every keystroke.
- **Cancellation** is checked before every step.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Literal

from handexit.actions.applescript import AUTOMATION_HINT, AppleScript, AppleScriptError
from handexit.actions.apps import MenuPath, Shortcut, Step, app_label, parse_step, url_matches
from handexit.actions.keyboard import Keyboard
from handexit.config import AppProfile

log = logging.getLogger(__name__)

Level = Literal["info", "ok", "warn", "error"]


@dataclass(frozen=True)
class Notice:
    """A message from an action (worker thread) for the HUD (main thread)."""

    text: str
    level: Level = "info"
    kind: str = ""  # e.g. "muted": lets the main loop react


class ActionCancelled(Exception):
    pass


class ActionError(RuntimeError):
    """A step can't be done safely (app missing, wrong app in front, …)."""


@dataclass(eq=False)  # identity hash: contexts live in the runner's active set
class ActionContext:
    name: str
    dry_run: bool
    notify: Callable[[Notice], None]
    cancel: threading.Event = field(default_factory=threading.Event)
    steps: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # dry-run: what would fail live
    sleep: Callable[[float], None] = time.sleep  # short polling delays (worker thread)
    # Cancellable wait: returns True if cancelled. Injectable so tests don't really wait.
    waiter: Callable[[threading.Event, float], bool] = lambda ev, s: ev.wait(s)

    def step(self, text: str) -> None:
        """Log (and record) a step, after checking for cancellation."""
        self.check_cancel()
        line = f"would {text}" if self.dry_run else text
        self.steps.append(line)
        log.info("[%s]%s %s", self.name, " DRY RUN:" if self.dry_run else "", line)

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise ActionCancelled(self.name)

    def wait(self, ms: int) -> None:
        """Cancellable wait (worker thread only)."""
        if self.dry_run:
            return
        if self.waiter(self.cancel, ms / 1000):
            raise ActionCancelled(self.name)


class MeetingTarget:
    """The meeting app from the active profile: activate it, verify it, send it steps."""

    ACTIVATE_TIMEOUT_S = 2.0

    def __init__(self, app: str, profile: AppProfile, ctx: ActionContext,
                 script: AppleScript, keyboard: Keyboard) -> None:
        self.app = app
        self.label = app_label(app)
        self.profile = profile
        self.ctx = ctx
        self.script = script
        self.keyboard = keyboard

    @property
    def process(self) -> str:
        return self.profile.process_name

    @property
    def is_browser(self) -> bool:
        return bool(self.profile.url_match)

    def step_for(self, name: str) -> Step | None:
        return parse_step(getattr(self.profile, name))

    # ------------------------------------------------------------------ activation

    def activate(self) -> None:
        """Bring the target (and, for Meet, the call tab) to the front and verify it.

        In dry-run only read-only checks run; a problem is logged as "live mode would
        stop here" and the plan continues, so the whole sequence is visible.
        """
        what = f"{self.process} ({self.label} tab)" if self.is_browser else self.process
        self.ctx.step(f"bring {what} to the front")
        try:
            if not self.script.is_running(self.process):
                raise ActionError(f"{self.process} isn't running")
            tab = self._find_tab() if self.is_browser else None
            if self.ctx.dry_run:
                if tab is not None:
                    log.info("[%s] DRY RUN: found %s tab %s", self.ctx.name, self.label, tab[2])
                return
            if tab is not None:
                self.script.focus_tab(self.process, tab[0], tab[1])
            else:
                self.script.activate(self.process)
            self._wait_front()
            return
        except AppleScriptError as exc:
            err = ActionError(f"couldn't reach {self.process}: {exc}. {AUTOMATION_HINT}")
        except ActionError as exc:
            err = exc
        if self.ctx.dry_run:
            self.ctx.problems.append(str(err))
            log.warning("[%s] DRY RUN: live mode would stop here: %s", self.ctx.name, err)
            return
        raise err

    def _find_tab(self) -> tuple[int, int, str]:
        for tab in self.script.browser_tabs(self.process):
            if url_matches(tab[2], self.profile.url_match):
                return tab
        raise ActionError(f"no {self.label} call tab found in {self.process}")

    POLL_S = 0.1

    def _wait_front(self) -> None:
        attempts = max(1, round(self.ACTIVATE_TIMEOUT_S / self.POLL_S))
        for i in range(attempts + 1):
            problem = self._front_problem()
            if problem is None:
                return
            if i == attempts:
                raise ActionError(problem)
            self.ctx.check_cancel()
            self.ctx.sleep(self.POLL_S)

    def _front_problem(self) -> str | None:
        """None if the target is frontmost (and on the Meet tab), else what's wrong."""
        try:
            front = self.script.frontmost_process()
            if front != self.process:
                return f"{front or 'another app'} is in front, not {self.process}"
            if self.is_browser:
                url = self.script.active_tab_url(self.process)
                if not url_matches(url, self.profile.url_match):
                    return f"the active {self.process} tab isn't a {self.label} call"
        except AppleScriptError as exc:
            return f"couldn't check the front app: {exc}. {AUTOMATION_HINT}"
        return None

    def ensure_front(self) -> None:
        """Never send keys to the wrong app: verify right before each keystroke."""
        if self.ctx.dry_run:
            return
        problem = self._front_problem()
        if problem is not None:
            raise ActionError(f"stopped before sending keys: {problem}")

    # ------------------------------------------------------------------ steps

    def send(self, name: str, purpose: str) -> bool:
        """Do profile step ``name`` (e.g. "toggle_mic"). Returns False if not configured."""
        step = self.step_for(name)
        if step is None:
            self.ctx.step(f"skip '{purpose}': app_profiles.{self.app}.{name} isn't set")
            return False
        self.ctx.step(f"{purpose}: {step}")
        if self.ctx.dry_run:
            return True
        if isinstance(step, Shortcut):
            self.keyboard.check()
            self.ensure_front()
            self.keyboard.press(step)
        elif isinstance(step, MenuPath):
            self.ensure_front()
            try:
                self.script.click_menu(self.process, step.items)
            except AppleScriptError as exc:
                raise ActionError(f"menu click '{step}' failed: {exc}. {AUTOMATION_HINT}") from exc
        return True

    def type_text(self, text: str) -> None:
        self.ctx.step(f"type {text!r}")
        if self.ctx.dry_run:
            return
        self.keyboard.check()
        self.ensure_front()
        self.keyboard.type_text(text)

    def press_return(self) -> None:
        self.ctx.step("press Return")
        if self.ctx.dry_run:
            return
        self.keyboard.check()
        self.ensure_front()
        self.keyboard.press(Shortcut((), "return"))
