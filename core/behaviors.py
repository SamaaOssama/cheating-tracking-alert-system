"""
Pure cheating-rule logic (no YOLO / OpenCV imports, so it is easy to unit test).

Pipeline per frame:
    students + objects  --(rules)-->  Evidence list  --(BehaviorMonitor)-->  alerts
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Sequence

# COCO-17 keypoint indices used by YOLO pose models
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER = 0, 1, 2, 3, 4, 5, 6

Box = tuple[float, float, float, float]   # x1, y1, x2, y2


@dataclass
class Student:
    track_id: int
    box: Box
    conf: float
    keypoints: Optional[Sequence[Sequence[float]]] = None   # 17 x (x, y)
    kpt_conf: Optional[Sequence[float]] = None              # 17 confidences


@dataclass
class DetectedObject:
    label: str        # class name from the model, e.g. "cell phone"
    behavior: str     # behavior label, e.g. "Phone detected"
    box: Box
    conf: float


@dataclass
class Evidence:
    track_id: int
    behavior: str
    confidence: float


@dataclass
class Alert:
    track_id: int
    behavior: str
    confidence: float
    frame_index: int


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def box_area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: Box, b: Box) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def expand_box(b: Box, ratio: float) -> Box:
    w, h = b[2] - b[0], b[3] - b[1]
    return (b[0] - w * ratio, b[1] - h * ratio, b[2] + w * ratio, b[3] + h * ratio)


def center(b: Box) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


# ---------------------------------------------------------------------------
# Rule 1: objects (phones) held by / next to a student
# ---------------------------------------------------------------------------
def assign_objects_to_students(students: Sequence[Student],
                               objects: Sequence[DetectedObject],
                               expand: float = 0.15) -> list[Evidence]:
    """Attach each object to the student whose (slightly enlarged) box covers it
    best. Ties are broken by distance between centers."""
    evidence: list[Evidence] = []
    for obj in objects:
        obj_area = box_area(obj.box) or 1.0
        best, best_key = None, None
        for s in students:
            cover = intersection(expand_box(s.box, expand), obj.box) / obj_area
            if cover < 0.5:
                continue
            ox, oy = center(obj.box)
            sx, sy = center(s.box)
            key = (round(cover, 2), -math.hypot(ox - sx, oy - sy))
            if best_key is None or key > best_key:
                best, best_key = s, key
        if best is not None:
            evidence.append(Evidence(best.track_id, obj.behavior, float(obj.conf)))
    return evidence


# ---------------------------------------------------------------------------
# Rule 2 & 3: head direction from pose keypoints
# ---------------------------------------------------------------------------
def _kp(student: Student, idx: int, min_conf: float):
    if student.keypoints is None or student.kpt_conf is None:
        return None
    if student.kpt_conf[idx] < min_conf:
        return None
    x, y = student.keypoints[idx][0], student.keypoints[idx][1]
    if x <= 0 and y <= 0:          # YOLO returns (0, 0) for missing points
        return None
    return float(x), float(y)

def head_yaw_ratio(student: Student, min_conf: float = 0.5,
                   head_down_ratio: float = 0.0) -> Optional[float]:
    """Horizontal offset of the nose from the shoulder center, normalised by
    shoulder width. ~0 = facing camera, |value| large = head turned sideways.
    Returns None if the needed keypoints are not visible."""
    nose = _kp(student, NOSE, min_conf)
    ls = _kp(student, L_SHOULDER, min_conf)
    rs = _kp(student, R_SHOULDER, min_conf)
    if nose is None or ls is None or rs is None:
        return None
    width = abs(ls[0] - rs[0])
    box_w = student.box[2] - student.box[0]
    if width < 0.15 * box_w:       # shoulders collapsed: body side-on, unreliable
        return None
    head_height = ((ls[1] + rs[1]) / 2 - nose[1]) / width
    if head_height < head_down_ratio:
        return None                # looking down at the exam paper
    return (nose[0] - (ls[0] + rs[0]) / 2) / width

def detect_head_behaviors(students: Sequence[Student],
                          turn_threshold: float = 0.38,
                          min_conf: float = 0.5,
                          head_down_ratio: float = 0.0,
                          frame_height: Optional[float] = None,
                          min_height_ratio: float = 0.0) -> list[Evidence]:
    """'Looking around': head turned sideways.
    'Turned around' : shoulders clearly visible but no face at all
                      (student facing away from a front camera)."""
    evidence: list[Evidence] = []
    for s in students:
        if frame_height and (s.box[3] - s.box[1]) < min_height_ratio * frame_height:
            continue
        yaw = head_yaw_ratio(s, min_conf, head_down_ratio)
        if yaw is not None:
            if abs(yaw) > turn_threshold:
                strength = min(1.0, abs(yaw) / (2 * turn_threshold))
                evidence.append(Evidence(s.track_id, "Looking around",
                                         round(s.conf * (0.5 + 0.5 * strength), 3)))
            continue
        if s.kpt_conf is None:
            continue
        shoulders_ok = min(s.kpt_conf[L_SHOULDER], s.kpt_conf[R_SHOULDER]) >= 0.7
        face_conf = max(s.kpt_conf[NOSE], s.kpt_conf[L_EYE], s.kpt_conf[R_EYE])
        if shoulders_ok and face_conf < 0.2:
            evidence.append(Evidence(s.track_id, "Turned around",
                                     round(s.conf * (1.0 - face_conf), 3)))
    return evidence


# ---------------------------------------------------------------------------
# Temporal filter: turns noisy per-frame evidence into stable alerts
# ---------------------------------------------------------------------------
@dataclass
class _Track:
    windows: dict = field(default_factory=dict)       # behavior -> deque[float]
    last_alert: dict = field(default_factory=dict)    # behavior -> frame idx
    red_until: int = -1
    red_label: str = ""


class BehaviorMonitor:
    """Sliding-window voting per (student, behavior) + cooldown + red-box hold."""

    def __init__(self, fps: float, rules: dict, default_rule: dict,
                 cooldown_s: float = 10.0, red_hold_s: float = 3.0,
                 keep_flagged_red: bool = False, min_confidence: float = 0.0):
        self.fps = fps if fps and fps > 0 else 25.0
        self.rules = rules
        self.default_rule = default_rule
        self.cooldown = int(cooldown_s * self.fps)
        self.red_hold = int(red_hold_s * self.fps)
        self.keep_flagged_red = keep_flagged_red
        self.min_confidence = min_confidence
        self.tracks: dict[int, _Track] = {}
        self.flagged_ids: set[int] = set()

    def _rule(self, behavior: str) -> tuple[int, int]:
        r = self.rules.get(behavior, self.default_rule)
        window = max(1, int(round(r["window_s"] * self.fps)))
        need = max(1, math.ceil(r["ratio"] * window))
        return window, need

    def update(self, frame_index: int, active_ids: Sequence[int],
               evidence: Sequence[Evidence]) -> tuple[list[Alert], dict[int, str]]:
        """Returns (new alerts this frame, {track_id: label} of students to draw red)."""
        by_key: dict[tuple[int, str], float] = {}
        for e in evidence:
            k = (e.track_id, e.behavior)
            by_key[k] = max(by_key.get(k, 0.0), e.confidence)

        behaviors = set(self.rules) | {b for _, b in by_key}
        alerts: list[Alert] = []
        red: dict[int, str] = {}

        for tid in active_ids:
            tr = self.tracks.setdefault(tid, _Track())
            for beh in behaviors:
                window, need = self._rule(beh)
                dq = tr.windows.get(beh)
                if dq is None or dq.maxlen != window:
                    dq = tr.windows[beh] = deque(dq or (), maxlen=window)
                dq.append(by_key.get((tid, beh), 0.0))
                
                hits = [c for c in dq if c > 0]
                if len(hits) < need:
                    continue
                mean_conf = sum(hits) / len(hits)
                if mean_conf < self.min_confidence:
                    continue
                # behaviour is currently active
                tr.red_until = max(tr.red_until, frame_index + 1)
                tr.red_label = beh
                last = tr.last_alert.get(beh)
                if last is None or frame_index - last >= self.cooldown:
                    tr.last_alert[beh] = frame_index
                    tr.red_until = frame_index + self.red_hold
                    self.flagged_ids.add(tid)
                    alerts.append(Alert(tid, beh, round(mean_conf, 3),
                                        frame_index))

            if frame_index <= tr.red_until or (self.keep_flagged_red
                                                and tid in self.flagged_ids):
                red[tid] = tr.red_label
        return alerts, red
