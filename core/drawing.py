"""Draws green (normal) / red (suspected) boxes and a small HUD on frames."""
import cv2
import numpy as np

import config
from core.behaviors import DetectedObject, Student


def _label(img, text, x, y, color):
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
    (w, h), base = cv2.getTextSize(text, font, scale, thick)
    y = max(y, h + base + 4)
    cv2.rectangle(img, (x, y - h - base - 4), (x + w + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - base - 2), font, scale, (255, 255, 255),
                thick, cv2.LINE_AA)


def draw_frame(frame: np.ndarray, students: list[Student],
               objects: list[DetectedObject], red: dict[int, str],
               hud: str = "") -> np.ndarray:
    img = frame.copy()
    for obj in objects:
        x1, y1, x2, y2 = map(int, obj.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), config.COLOR_OBJECT, 2)
        _label(img, f"{obj.label} {obj.conf:.2f}", x1, y1, config.COLOR_OBJECT)

    for s in students:
        x1, y1, x2, y2 = map(int, s.box)
        cheating = s.track_id in red
        color = config.COLOR_CHEATING if cheating else config.COLOR_NORMAL
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if cheating else 2)
        text = f"ID {s.track_id}"
        if cheating:
            text += f" | {red[s.track_id]}"
        _label(img, text, x1, y1, color)

    if hud:
        _label(img, hud, 8, 28, (40, 40, 40))
    return img
