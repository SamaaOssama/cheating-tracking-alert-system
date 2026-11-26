# Cheating Tracking & Alert System

A desktop AI system that tracks students in an exam video, detects suspicious behavior, turns the suspect's bounding box **red** (normal students stay **green**), saves a screenshot, stores the incident in **Firebase**, and shows an alert in a **Tkinter** desktop app.

## Features → requirements

| Requirement | Where |
|---|---|
| Track students in exam video | `core/detector.py`: YOLO11 + **ByteTrack** (or BoT-SORT) |
| Detect cheating behavior | `core/behaviors.py`: phone detection, looking around, turned around |
| Red box for cheaters, green for normal | `core/drawing.py` |
| Screenshot on cheating → `alerts/screenshots` | `core/video_processor.py` |
| Save event to database | `storage/database.py`: Firestore (+ Storage), SQLite fallback |
| Tkinter app with **Upload Video** button | `ui/app.py` |
| Alert history (date/time, behavior, confidence, screenshot path / Firebase URL) | `ui/history_window.py` |
| Immediate notification | `ui/notifications.py`: in-app popup + OS notification + beep |
| *Optional* Screenshot viewer | **Open Screenshot** button / double-click any alert |
| *Optional* App icon | `assets/icon.png`, `assets/icon.ico` |

## How it works

```
frame ─► YOLO11 detect + ByteTrack ─► students with stable IDs  + phones
      └► YOLO11 pose ─────────────► keypoints matched to students (IoU)
                         │
                         ▼
          rules (per frame) ─► evidence ─► BehaviorMonitor (sliding window,
                                            cooldown, red-box hold)
                                                 │ alert
            ┌────────────────┬───────────────────┼───────────────────┐
            ▼                ▼                   ▼                   ▼
       red box + HUD   screenshot (.jpg)   popup notification   Firestore record
                                                                + Storage upload
```

**Behaviors detected**

| Behavior | Rule |
|---|---|
| Phone detected | a `cell phone` box overlaps a student's (slightly enlarged) box |
| Looking around | nose offset from shoulder center > 0.38 × shoulder width, sustained ~1.5 s |
| Turned around | shoulders visible but no face for ~1 s (student facing away from the front camera) |

A behavior has to show up in most frames of a short sliding window before it fires, so one-frame flickers don't raise alerts. The same student + behavior won't re-alert for 10 s. All thresholds are in `config.py`.

> The head rules assume the camera is **in front of the students** (the usual exam-hall setup). With a rear camera, disable them by removing those entries from `BEHAVIOR_RULES`, or use a custom model (below).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python main.py
```

YOLO weights (`yolo11n.pt`, `yolo11n-pose.pt`) download automatically on first run. With an NVIDIA GPU, install the CUDA build of PyTorch first for real-time speed. On CPU, lower `POSE_IMGSZ` / `OBJECT_IMGSZ` to 640 if it's too slow.

### Firebase (recommended)

1. Create a project at <https://console.firebase.google.com>.
2. **Build → Firestore Database → Create database**.
3. *(optional)* **Build → Storage → Get started**. Firebase now requires the Blaze (pay-as-you-go) plan for Storage; its free tier is enough for this project.
4. **Project settings → Service accounts → Generate new private key**. Save the file as `firebase/serviceAccountKey.json`.
5. If you enabled Storage, set your bucket name in `config.py`:
   ```python
   FIREBASE_STORAGE_BUCKET = "your-project-id.firebasestorage.app"
   ```
   or set the env var `CT_FIREBASE_BUCKET`.

The header of the app shows which database is active. Without the key file, the app falls back to a local SQLite database (`alerts/alerts.db`), so it runs out of the box. If a Firestore write fails mid-run, that alert is saved to SQLite instead of being lost.

**Firestore document** (`cheating_alerts/{id}`):

```json
{
  "student_id": 3, "behavior": "Phone detected", "confidence": 0.82,
  "detected_at": "2026-11-25T10:35:12", "date": "2026-11-25", "time": "10:35:12 AM",
  "video_name": "exam.mp4", "video_time": "01:24", "frame_index": 2100,
  "screenshot_path": "C:/.../alerts/screenshots/20261125_103512_..._id3_phone_detected.jpg",
  "screenshot_url": "https://firebasestorage.googleapis.com/v0/b/.../o/screenshots%2F...",
  "storage": "Firebase Firestore + Storage", "created_at": <server timestamp>
}
```

## Using the app

1. **Upload Video**: pick an exam video. Processing starts right away with a live preview.
2. Every alert pops up a notification, plays a beep, appears in **Live Alerts**, and saves a screenshot and a database record.
3. **Alert History**: all saved alerts from the database (Firebase or SQLite). Double-click one to open its screenshot. If the file isn't on this PC, the viewer downloads it from the Firebase URL.
4. The annotated video is saved to `outputs/<name>_annotated.mp4`.

Headless run (no GUI): `python run_cli.py exam.mp4 --max-frames 300`

## Using a custom-trained model

To detect extra behaviors (e.g. *passing paper*, *cheat sheet*), train YOLOv8/YOLO11 on a cheating dataset (Roboflow has several), then in `config.py`:

```python
OBJECT_MODEL = "runs/detect/train/weights/best.pt"
OBJECT_BEHAVIORS = {"phone": "Phone detected", "cheat_sheet": "Cheat sheet detected"}
BEHAVIOR_RULES["Cheat sheet detected"] = {"window_s": 0.8, "ratio": 0.6}
```

Keys must match your model's class names. If your model has no `person` class, students are tracked with the pose model automatically.

## Project structure

```
main.py                 # launches the Tkinter app
run_cli.py              # headless runner
config.py               # all settings
core/
  detector.py           # YOLO detection + tracking + pose matching
  behaviors.py          # cheating rules + temporal filter (pure Python, unit-tested)
  drawing.py            # green/red boxes + HUD
  video_processor.py    # background thread: video → alerts → screenshots → DB
storage/database.py     # Firebase Firestore/Storage + SQLite fallback
ui/                     # app window, notifications, history, screenshot viewer, theme
assets/                 # app icon
tests/                  # pytest: rules + storage
```

Run the tests with `python -m pytest tests -q`.
