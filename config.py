"""
Central configuration for the Cheating Tracking and Alert System.

Every value can be edited here. The most common ones can also be
overridden with environment variables (shown next to each setting).
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# Pose model: detects + tracks students and gives 17 body keypoints
# (nose, eyes, ears, shoulders, ...), used for head-direction rules.
POSE_MODEL = os.getenv("CT_POSE_MODEL", "yolo11n-pose.pt")   # or yolov8n-pose.pt

# Object model: detects cheating objects (phones by default, COCO classes).
# To use your own trained model, point this at your best.pt and edit
# OBJECT_BEHAVIORS so the keys match your model's class names.
OBJECT_MODEL = os.getenv("CT_OBJECT_MODEL", "yolo11n.pt")     # or yolov8n.pt

# Tracker config shipped with Ultralytics: "bytetrack.yaml" or "botsort.yaml"
TRACKER = os.getenv("CT_TRACKER", "bytetrack.yaml")

DEVICE = os.getenv("CT_DEVICE", None)   # None = auto (GPU if available), "cpu", "0"
PERSON_CONF = 0.40                      # min confidence for a student box
OBJECT_CONF = 0.30                      # min confidence for a phone/object box
POSE_IMGSZ = 960                         # lower to 640 for speed on CPU
OBJECT_IMGSZ = 960                      # phones are small -> larger input helps
KEYPOINT_CONF = 0.50                    # min confidence to trust a keypoint

# class name in OBJECT_MODEL  ->  behavior label written to alerts
OBJECT_BEHAVIORS = {
    "cell phone": "Phone detected",
    # "book": "Book / notes detected",       # uncomment if relevant to your exam
}

# ---------------------------------------------------------------------------
# Cheating rules
# ---------------------------------------------------------------------------
# A behavior must be seen in at least `ratio` of the frames inside a sliding
# window of `window_s` seconds before an alert fires (filters flicker).
BEHAVIOR_RULES = {
    "Phone detected":   {"window_s": 0.6, "ratio": 0.5},
    "Looking around":   {"window_s": 2.0, "ratio": 0.8},
    "Turned around":    {"window_s": 1.0, "ratio": 0.7},
}
DEFAULT_RULE = {"window_s": 0.8, "ratio": 0.6}   # for custom OBJECT_BEHAVIORS labels

# Head turned sideways when |nose_x - shoulder_center_x| / shoulder_width > this
HEAD_TURN_THRESHOLD = 0.50

# nose close to shoulder line = looking down at the paper -> not a head turn
HEAD_DOWN_RATIO = 0.25

# skip head rules for students shorter than this fraction of the frame (back rows)
MIN_STUDENT_HEIGHT_RATIO = 0.15

# alerts with average confidence below this are not reported
MIN_ALERT_CONFIDENCE = 0.55
ALERT_COOLDOWN_S = 10.0     # same student + same behavior won't re-alert within this
RED_HOLD_S = 3.0            # keep a student's box red this long after an alert
KEEP_FLAGGED_RED = False    # True = a student stays red for the rest of the video

# ---------------------------------------------------------------------------
# Output / storage
# ---------------------------------------------------------------------------
SCREENSHOT_DIR = BASE_DIR / "alerts" / "screenshots"
OUTPUT_DIR = BASE_DIR / "outputs"
SAVE_ANNOTATED_VIDEO = True
LOCAL_DB_PATH = BASE_DIR / "alerts" / "alerts.db"   # fallback when Firebase is off

# Firebase -----------------------------------------------------------------
FIREBASE_CREDENTIALS = Path(os.getenv(
    "CT_FIREBASE_CREDENTIALS", BASE_DIR / "firebase" / "serviceAccountKey.json"))
# e.g. "my-project.firebasestorage.app" or "my-project.appspot.com".
# Leave empty to skip Firebase Storage (screenshots stay local, path is saved).
FIREBASE_STORAGE_BUCKET = os.getenv("CT_FIREBASE_BUCKET", "")
FIRESTORE_COLLECTION = "cheating_alerts"

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
APP_TITLE = "Cheating Tracking & Alert System"
ICON_PNG = BASE_DIR / "assets" / "icon.png"
ICON_ICO = BASE_DIR / "assets" / "icon.ico"
NOTIFICATION_SECONDS = 6
SYSTEM_NOTIFICATIONS = True     # also show an OS notification (needs `plyer`)

# Colors (BGR for OpenCV)
COLOR_NORMAL = (60, 200, 60)
COLOR_CHEATING = (0, 0, 255)
COLOR_OBJECT = (0, 165, 255)
