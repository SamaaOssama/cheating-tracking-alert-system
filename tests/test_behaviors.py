"""Unit tests for the cheating rules (run: python -m pytest tests -q)."""
import numpy as np

from core.behaviors import (BehaviorMonitor, DetectedObject, Evidence, Student,
                            assign_objects_to_students, detect_head_behaviors,
                            head_yaw_ratio)

RULES = {"Phone detected": {"window_s": 0.2, "ratio": 0.5},
         "Looking around": {"window_s": 0.4, "ratio": 0.75}}
DEFAULT = {"window_s": 0.2, "ratio": 0.5}


def make_student(tid=1, nose_x=100.0, face=0.9, shoulders=0.9, box=(50, 50, 150, 250)):
    kp = np.zeros((17, 2))
    kc = np.zeros(17)
    kp[0] = (nose_x, 80); kc[0] = face          # nose
    kp[1] = (nose_x - 8, 75); kc[1] = face      # left eye
    kp[2] = (nose_x + 8, 75); kc[2] = face      # right eye
    kp[5] = (140, 120); kc[5] = shoulders       # left shoulder (image right)
    kp[6] = (60, 120); kc[6] = shoulders        # right shoulder
    return Student(tid, box, 0.9, kp, kc)


def test_yaw_facing_camera_is_near_zero():
    assert abs(head_yaw_ratio(make_student(nose_x=100))) < 0.05


def test_head_turn_detected_both_sides():
    for nose_x in (140, 60):                     # 0.5 shoulder-widths off-center
        ev = detect_head_behaviors([make_student(nose_x=nose_x)], 0.38)
        assert [e.behavior for e in ev] == ["Looking around"]


def test_facing_forward_no_evidence():
    assert detect_head_behaviors([make_student(nose_x=105)], 0.38) == []


def test_turned_around_when_face_hidden():
    ev = detect_head_behaviors([make_student(face=0.05, shoulders=0.95)], 0.38)
    assert [e.behavior for e in ev] == ["Turned around"]


def test_no_keypoints_no_crash():
    assert detect_head_behaviors([Student(1, (0, 0, 10, 10), 0.9)]) == []


def test_phone_assigned_to_correct_student():
    a = Student(1, (0, 0, 100, 200), 0.9)
    b = Student(2, (120, 0, 220, 200), 0.9)
    phone = DetectedObject("cell phone", "Phone detected", (150, 120, 170, 150), 0.8)
    ev = assign_objects_to_students([a, b], [phone])
    assert [(e.track_id, e.behavior) for e in ev] == [(2, "Phone detected")]


def test_phone_far_from_everyone_is_ignored():
    a = Student(1, (0, 0, 100, 200), 0.9)
    phone = DetectedObject("cell phone", "Phone detected", (500, 500, 520, 530), 0.8)
    assert assign_objects_to_students([a], [phone]) == []


def test_monitor_needs_sustained_evidence_and_respects_cooldown():
    fps = 10   # Phone window = 2 frames, need 1 ; Looking window = 4 frames, need 3
    m = BehaviorMonitor(fps, RULES, DEFAULT, cooldown_s=1.0, red_hold_s=0.5)
    look = [Evidence(1, "Looking around", 0.8)]

    fired = []
    for f in range(4):
        alerts, red = m.update(f, [1], look)
        fired += alerts
    assert len(fired) == 1 and fired[0].frame_index == 2     # 3rd hit fires
    assert 1 in red                                          # box is red

    for f in range(4, 12):            # still looking: cooldown 10 frames
        alerts, _ = m.update(f, [1], look)
        fired += alerts
    assert len(fired) == 1
    alerts, _ = m.update(12, [1], look)
    assert len(alerts) == 1          # cooldown over -> alerts again


def test_single_flicker_does_not_alert_and_red_expires():
    m = BehaviorMonitor(10, RULES, DEFAULT, cooldown_s=1.0, red_hold_s=0.5)
    alerts, _ = m.update(0, [1], [Evidence(1, "Looking around", 0.9)])
    assert alerts == []
    for f in range(1, 5):
        alerts, red = m.update(f, [1], [])
        assert alerts == [] and red == {}


def test_red_hold_then_back_to_green():
    m = BehaviorMonitor(10, RULES, DEFAULT, cooldown_s=5, red_hold_s=0.5)
    alerts, red = m.update(0, [7], [Evidence(7, "Phone detected", 0.7)])
    assert len(alerts) == 1 and red == {7: "Phone detected"}
    _, red = m.update(4, [7], [])
    assert 7 in red                       # within 5-frame hold
    _, red = m.update(9, [7], [])
    assert red == {}                      # back to green
