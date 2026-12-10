from __future__ import annotations

import numpy as np
import pytest

from handexit.config import CUSTOM_GESTURES, KNOWN_GESTURES
from handexit.tracking.custom_gestures import (
    ONE_HAND_GESTURES,
    CustomGestures,
    RuleThresholds,
    is_call_me,
    is_crossed_fingers,
    is_finger_gun,
    is_finger_heart,
    is_heart_hands,
    is_ok_sign,
    is_pinch,
    is_rock_on,
    one_hand_gesture,
)
from handgen import ALL_FINGERS, ONE_HAND_POSES, POSES, load_fixture, make_hand, make_heart, make_pose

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


# ================================================================ one-hand gesture pack

RULES = {
    "ok_sign": is_ok_sign, "rock_on": is_rock_on, "finger_heart": is_finger_heart,
    "finger_gun": is_finger_gun, "pinch": is_pinch, "crossed_fingers": is_crossed_fingers,
    "call_me": is_call_me,
}


def pose(name: str, *, tilt: float = 0.0, **kw: object):  # noqa: ANN201
    """``name``'s pose, rolled ``tilt`` degrees on top of its own orientation."""
    base = float(POSES[name][2].get("angle_deg", 0.0))  # type: ignore[arg-type]
    return make_pose(name, angle_deg=base + tilt, **kw)


def test_every_custom_gesture_has_a_rule_and_pose() -> None:
    assert ONE_HAND_GESTURES == set(RULES)
    assert ONE_HAND_GESTURES <= CUSTOM_GESTURES
    assert set(ONE_HAND_POSES) <= KNOWN_GESTURES


@pytest.mark.parametrize("name", sorted(RULES))
@pytest.mark.parametrize("tilt", [-20, 0, 20])
@pytest.mark.parametrize("size", [0.07, 0.18, 0.4])
@pytest.mark.parametrize("handedness", ["Left", "Right"])
def test_rule_detects_its_pose(name: str, tilt: float, size: float, handedness: str) -> None:
    hand = pose(name, tilt=tilt, size=size, handedness=handedness, center=(0.5, 0.6))
    assert RULES[name](hand), f"{name} not detected (tilt={tilt}, size={size}, {handedness})"


@pytest.mark.parametrize("name", sorted(RULES))
def test_rule_other_aspect_ratio(name: str) -> None:
    hand = pose(name, tilt=10, aspect=4 / 3)
    assert RULES[name](hand, aspect=4 / 3)


@pytest.mark.parametrize("name", sorted(RULES))
def test_rule_ignores_tiny_hands(name: str) -> None:
    assert not RULES[name](pose(name, size=0.01))


@pytest.mark.parametrize("name", sorted(RULES))
def test_rule_rejects_degenerate_landmarks(name: str) -> None:
    hand = pose(name)
    hand.landmarks[:] = 0.5
    assert not RULES[name](hand)


# ------------------------------------------------------------------ confusion matrix


@pytest.mark.parametrize("expected", ONE_HAND_POSES)
@pytest.mark.parametrize("tilt", [-15, 0, 15])
@pytest.mark.parametrize("handedness", ["Left", "Right"])
def test_confusion_each_pose_gets_only_its_label(expected: str, tilt: float, handedness: str) -> None:
    """Every synthetic pose is classified as itself and as nothing else.

    Built-in poses carry MediaPipe's label and must come through untouched; custom poses
    carry a plausible wrong MediaPipe label that their rule must override.
    """
    hand = pose(expected, tilt=tilt, handedness=handedness)
    out = CustomGestures().classify([hand])
    assert out[0].gesture == expected
    matches = [n for n, rule in RULES.items() if rule(hand)]
    assert matches == ([expected] if expected in RULES else [])


@pytest.mark.parametrize("a,b", [
    ("ok_sign", "finger_heart"),
    ("point_up", "finger_gun"),
    ("victory", "crossed_fingers"),
    ("love_you", "rock_on"),
    ("pinch", "finger_heart"),
    ("fist", "finger_heart"),
    ("fist", "pinch"),
    ("call_me", "rock_on"),
])
def test_confusion_close_pairs(a: str, b: str) -> None:
    for name, other in ((a, b), (b, a)):
        if other in RULES:
            assert not RULES[other](pose(name)), f"{name} pose misread as {other}"


def test_one_hand_gesture_none_for_plain_poses() -> None:
    for name in ("open_palm", "fist", "point_up", "victory", "love_you", "thumb_up"):
        assert one_hand_gesture(pose(name)) is None, name


def test_finger_gun_needs_horizontal_index() -> None:
    assert is_finger_gun(pose("finger_gun"))
    assert not is_finger_gun(pose("finger_gun", tilt=60))  # pointing up-ish: not a gun
    # Same fingers upright (an "L"): the index is vertical.
    assert not is_finger_gun(make_hand(("thumb", "index")))


def test_finger_gun_needs_thumb_up() -> None:
    gun = pose("finger_gun")
    flipped = make_pose("finger_gun", angle_deg=90)  # index sideways, thumb pointing down
    assert is_finger_gun(gun) and not is_finger_gun(flipped)


def test_ok_sign_needs_tips_touching() -> None:
    hand = pose("ok_sign")
    assert is_ok_sign(hand)
    hand.landmarks[4, 0] -= 0.08  # pull the thumb tip away
    assert not is_ok_sign(hand)


def test_finger_heart_rejects_thumb_on_curled_index() -> None:
    # A fist has the thumb near the index too, but tucked in at the palm.
    assert not is_finger_heart(pose("fist"))


def test_crossed_fingers_by_touching_tips() -> None:
    hand = make_hand(("index", "middle"))  # V: tips apart
    assert not is_crossed_fingers(hand)
    hand.landmarks[8, :2] = hand.landmarks[12, :2] + 0.005  # tips together, not swapped
    assert is_crossed_fingers(hand)


def test_rock_on_rejects_thumb_out() -> None:
    assert not is_rock_on(pose("love_you"))


def test_classify_one_hand_overrides_builtin() -> None:
    out = CustomGestures().classify([pose("crossed_fingers", gesture="victory"),
                                     pose("finger_gun", gesture="point_up", center=(0.8, 0.6))])
    assert [h.gesture for h in out] == ["crossed_fingers", "finger_gun"]
    assert all(h.score == 1.0 for h in out)


def test_two_hand_gesture_suppresses_one_hand_labels() -> None:
    # Hands making a heart are never relabelled by one-hand rules (each hand alone
    # shows thumb + index out, which could look like other gestures).
    a, b = make_heart()
    out = CustomGestures().classify([a, b])
    assert {h.gesture for h in out} == {"heart_hands"}


@pytest.mark.parametrize("tilt", [-110, -90, -70, 70, 90, 110])
@pytest.mark.parametrize("handedness", ["Left", "Right"])
def test_sideways_finger_heart_is_never_a_finger_gun(tilt: float, handedness: str) -> None:
    # 🫰 is often held sideways (index across, thumb on top), which looks a lot like 👉.
    hand = make_pose("finger_heart", angle_deg=tilt, mirror_x=True, handedness=handedness)
    assert not is_finger_gun(hand)
    # Even if the thumb slides off the fingertip far enough to fail the 🫰 rule.
    hand.landmarks[4, :2] = (hand.landmarks[4, :2] + hand.landmarks[6, :2]) / 2
    assert not is_finger_gun(hand)
