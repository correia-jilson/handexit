from __future__ import annotations

import numpy as np
import pytest

from handexit.tracking.custom_gestures import (
    CustomGestures,
    RuleThresholds,
    is_call_me,
    is_heart_hands,
)
from handgen import ALL_FINGERS, load_fixture, make_hand, make_heart

CALL_ME = ("thumb", "pinky")


# ------------------------------------------------------------------- call_me 🤙


@pytest.mark.parametrize("angle", [-45, -20, 0, 20, 45])
@pytest.mark.parametrize("size", [0.07, 0.18, 0.4])
def test_call_me_rotation_and_scale_invariant(angle: float, size: float) -> None:
    assert is_call_me(make_hand(CALL_ME, angle_deg=angle, size=size))


@pytest.mark.parametrize("handedness", ["Left", "Right"])
@pytest.mark.parametrize("center", [(0.2, 0.8), (0.5, 0.5), (0.85, 0.9)])
def test_call_me_either_hand_anywhere(handedness: str, center: tuple[float, float]) -> None:
    assert is_call_me(make_hand(CALL_ME, handedness=handedness, center=center))


def test_call_me_other_aspect_ratio() -> None:
    hand = make_hand(CALL_ME, aspect=4 / 3, angle_deg=30)
    assert is_call_me(hand, aspect=4 / 3)


@pytest.mark.parametrize(
    "fingers",
    [
        ALL_FINGERS,                       # open palm
        (),                                # fist
        ("thumb",),                        # thumb up
        ("pinky",),                        # pinky only, thumb tucked
        ("thumb", "index", "pinky"),       # love you 🤟
        ("index", "middle"),               # victory
        ("index",),                        # point up
        ("thumb", "index"),                # L / gun
        ("thumb", "ring", "pinky"),
    ],
)
def test_call_me_rejects_other_poses(fingers: tuple[str, ...]) -> None:
    assert not is_call_me(make_hand(fingers))


def test_call_me_ignores_tiny_hands() -> None:
    assert not is_call_me(make_hand(CALL_ME, size=0.01))


def test_call_me_rejects_degenerate_landmarks() -> None:
    hand = make_hand(CALL_ME)
    hand.landmarks[:] = 0.5  # every point collapsed onto one spot
    assert not is_call_me(hand)


# --------------------------------------------------------------- heart_hands ❤️


@pytest.mark.parametrize("size", [0.08, 0.16, 0.3])
@pytest.mark.parametrize("center", [(0.3, 0.4), (0.5, 0.5), (0.7, 0.6)])
def test_heart_hands_detected(size: float, center: tuple[float, float]) -> None:
    a, b = make_heart(size=size, center=center)
    assert is_heart_hands(a, b)
    assert is_heart_hands(b, a)


def test_heart_hands_small_gap_still_counts() -> None:
    a, b = make_heart(touch_gap=0.2)
    assert is_heart_hands(a, b)


def test_heart_hands_rejects_apart_tips() -> None:
    a, b = make_heart(touch_gap=0.6)
    assert not is_heart_hands(a, b)


def test_heart_hands_threshold_is_configurable() -> None:
    a, b = make_heart(touch_gap=0.6)
    assert is_heart_hands(a, b, t=RuleThresholds(heart_touch=0.8))


def test_heart_hands_rejects_fist_bump() -> None:
    # Index tips and thumb tips all meet at one point: no heart shape.
    a, b = make_heart()
    for h in (a, b):
        h.landmarks[4, :2] = h.landmarks[8, :2] = (0.5, 0.5)
    assert not is_heart_hands(a, b)


def test_heart_hands_rejects_only_index_touching() -> None:
    a, b = make_heart()
    b.landmarks[4, 0] += 0.2  # move one thumb tip far away
    assert not is_heart_hands(a, b)


def test_heart_hands_ignores_tiny_hands() -> None:
    a, b = make_heart(size=0.01)
    assert not is_heart_hands(a, b)


# ---------------------------------------------------------------- classifier


def test_classify_labels_call_me_and_keeps_others() -> None:
    clf = CustomGestures()
    call = make_hand(CALL_ME, gesture="none", score=0.3)
    thumb = make_hand(("thumb",), handedness="Left", gesture="thumb_up", score=0.9, center=(0.8, 0.6))
    out = clf.classify([call, thumb])
    assert [h.gesture for h in out] == ["call_me", "thumb_up"]
    assert out[0].score == 1.0 and out[1].score == 0.9


def test_classify_does_not_mutate_input() -> None:
    hands = [make_hand(CALL_ME, gesture="none")]
    CustomGestures().classify(hands)
    assert hands[0].gesture == "none"


def test_classify_overrides_builtin_label() -> None:
    # MediaPipe sometimes reports 🤙 as something else; the rule wins.
    out = CustomGestures().classify([make_hand(CALL_ME, gesture="thumb_up", score=0.7)])
    assert out[0].gesture == "call_me"


def test_classify_heart_labels_both_hands() -> None:
    a, b = make_heart()
    out = CustomGestures().classify([a, b])
    assert [h.gesture for h in out] == ["heart_hands", "heart_hands"]


def test_classify_heart_threshold_from_config() -> None:
    a, b = make_heart(touch_gap=0.6)
    assert CustomGestures(0.35).classify([a, b])[0].gesture == "none"
    assert CustomGestures(0.8).classify([a, b])[0].gesture == "heart_hands"


def test_classify_heart_plus_third_hand() -> None:
    a, b = make_heart()
    c = make_hand(CALL_ME, center=(0.9, 0.9), size=0.1)
    out = CustomGestures().classify([c, a, b])
    assert [h.gesture for h in out] == ["call_me", "heart_hands", "heart_hands"]


def test_classify_empty() -> None:
    assert CustomGestures().classify([]) == []


# ------------------------------------------------------------------ fixtures


def test_fixture_call_me_noisy() -> None:
    hands = load_fixture("call_me_noisy")
    assert CustomGestures().classify(hands)[0].gesture == "call_me"


def test_fixture_love_you_not_call_me() -> None:
    hands = load_fixture("love_you_noisy")
    out = CustomGestures().classify(hands)
    assert out[0].gesture == "love_you"


def test_fixture_heart_hands_noisy() -> None:
    hands = load_fixture("heart_hands_noisy")
    assert len(hands) == 2
    assert all(isinstance(h.landmarks, np.ndarray) and h.landmarks.shape == (21, 3) for h in hands)
    assert {h.gesture for h in CustomGestures().classify(hands)} == {"heart_hands"}
