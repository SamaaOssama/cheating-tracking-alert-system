"""
YOLO wrapper.

Per frame:
  1. OBJECT_MODEL + tracker (ByteTrack / BoT-SORT) -> students with stable IDs,
     and cheating objects (phones) in the same pass.
  2. POSE_MODEL -> body keypoints, matched to the tracked students by IoU
     (used for "Looking around" / "Turned around").
  3. Cheating rules -> per-frame evidence.

If OBJECT_MODEL has no "person" class (e.g. your own custom-trained model),
the pose model is used for tracking students instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

import config
from core.behaviors import (DetectedObject, Evidence, Student,
                            assign_objects_to_students, detect_head_behaviors,
                            intersection, box_area)


@dataclass
class FrameDetections:
    students: list[Student]
    objects: list[DetectedObject]
    evidence: list[Evidence]


def _iou(a, b) -> float:
    inter = intersection(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


class CheatingDetector:
    def __init__(self):
        # Fresh model instances per video = fresh tracker state (IDs start at 1).
        self.pose_model = YOLO(config.POSE_MODEL)
        self.object_model = YOLO(config.OBJECT_MODEL)

        names = {i: n.lower() for i, n in self.object_model.names.items()}
        wanted = {n.lower(): b for n, b in config.OBJECT_BEHAVIORS.items()}
        self.object_classes = {i: wanted[n] for i, n in names.items() if n in wanted}
        if config.OBJECT_BEHAVIORS and not self.object_classes:
            raise ValueError(
                f"None of OBJECT_BEHAVIORS {list(config.OBJECT_BEHAVIORS)} exist in "
                f"{config.OBJECT_MODEL}. Available classes: {list(names.values())}")
        person_ids = [i for i, n in names.items() if n == "person"]
        self.person_cls = person_ids[0] if person_ids else None

    # ------------------------------------------------------------------
    def process(self, frame: np.ndarray) -> FrameDetections:
        if self.person_cls is not None:
            students, objects = self._track_with_object_model(frame)
            self._attach_keypoints(frame, students)
        else:
            students = self._track_with_pose_model(frame)
            objects = self._detect_objects(frame)

        evidence = assign_objects_to_students(students, objects)
        evidence += detect_head_behaviors(
            students, config.HEAD_TURN_THRESHOLD, config.KEYPOINT_CONF,
            head_down_ratio=config.HEAD_DOWN_RATIO,
            frame_height=frame.shape[0],
            min_height_ratio=config.MIN_STUDENT_HEIGHT_RATIO)
        return FrameDetections(students, objects, evidence)

    # ------------------------------------------------------------------
    def _track_with_object_model(self, frame):
        classes = [self.person_cls] + list(self.object_classes)
        r = self.object_model.track(
            frame, persist=True, tracker=config.TRACKER, classes=classes,
            conf=min(config.PERSON_CONF, config.OBJECT_CONF),
            imgsz=config.OBJECT_IMGSZ, device=config.DEVICE, verbose=False)[0]

        students, objects = [], []
        if r.boxes is None or len(r.boxes) == 0:
            return students, objects
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.int().cpu().numpy()
        ids = r.boxes.id.int().cpu().numpy() if r.boxes.id is not None else None

        for i in range(len(boxes)):
            box, conf, cls = tuple(map(float, boxes[i])), float(confs[i]), int(clss[i])
            if cls == self.person_cls:
                if ids is not None and conf >= config.PERSON_CONF:
                    students.append(Student(int(ids[i]), box, conf))
            elif cls in self.object_classes and conf >= config.OBJECT_CONF:
                objects.append(DetectedObject(self.object_model.names[cls],
                                              self.object_classes[cls], box, conf))
        return students, objects

    def _attach_keypoints(self, frame, students: list[Student]):
        if not students:
            return
        r = self.pose_model.predict(frame, conf=0.25, imgsz=config.POSE_IMGSZ,
                                    device=config.DEVICE, verbose=False)[0]
        if r.keypoints is None or r.keypoints.conf is None or len(r.boxes) == 0:
            return
        pboxes = r.boxes.xyxy.cpu().numpy()
        kxy = r.keypoints.xy.cpu().numpy()
        kcf = r.keypoints.conf.cpu().numpy()

        # greedy IoU matching, best pairs first
        pairs = sorted(((_iou(s.box, tuple(pb)), si, pi)
                        for si, s in enumerate(students)
                        for pi, pb in enumerate(pboxes)), reverse=True)
        used_s, used_p = set(), set()
        for iou, si, pi in pairs:
            if iou < 0.45:
                break
            if si in used_s or pi in used_p:
                continue
            students[si].keypoints, students[si].kpt_conf = kxy[pi], kcf[pi]
            used_s.add(si); used_p.add(pi)

    # -- fallback path for custom models without a "person" class ----------
    def _track_with_pose_model(self, frame) -> list[Student]:
        r = self.pose_model.track(
            frame, persist=True, tracker=config.TRACKER, classes=[0],
            conf=config.PERSON_CONF, imgsz=config.POSE_IMGSZ,
            device=config.DEVICE, verbose=False)[0]
        if r.boxes is None or r.boxes.id is None:
            return []
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.int().cpu().numpy()
        kxy = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
        kcf = (r.keypoints.conf.cpu().numpy()
               if r.keypoints is not None and r.keypoints.conf is not None else None)
        return [Student(int(ids[i]), tuple(map(float, boxes[i])), float(confs[i]),
                        kxy[i] if kxy is not None else None,
                        kcf[i] if kcf is not None else None)
                for i in range(len(ids))]

    def _detect_objects(self, frame) -> list[DetectedObject]:
        if not self.object_classes:
            return []
        r = self.object_model.predict(
            frame, classes=list(self.object_classes), conf=config.OBJECT_CONF,
            imgsz=config.OBJECT_IMGSZ, device=config.DEVICE, verbose=False)[0]
        return [DetectedObject(self.object_model.names[int(c)],
                               self.object_classes[int(c)],
                               tuple(map(float, b)), float(p))
                for b, p, c in zip(r.boxes.xyxy.cpu().numpy(),
                                   r.boxes.conf.cpu().numpy(),
                                   r.boxes.cls.int().cpu().numpy())]
