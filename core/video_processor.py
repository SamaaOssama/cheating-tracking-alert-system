"""
Background worker that runs the whole pipeline on an exam video:

  read frame -> detect/track -> cheating rules -> draw boxes
            -> on alert: screenshot -> event to UI -> save to database (async)

Communicates with the UI only through `events` (a queue.Queue) and
`latest_frame`, so Tkinter is never touched from this thread.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2

import config
from core.behaviors import BehaviorMonitor
from core.detector import CheatingDetector
from core.drawing import draw_frame
from storage.database import AlertRecord

log = logging.getLogger(__name__)


def _fmt_video_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class VideoProcessor(threading.Thread):
    def __init__(self, video_path: str, store, events: "queue.Queue"):
        super().__init__(daemon=True)
        self.video_path = Path(video_path)
        self.store = store
        self.events = events
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest = None          # (annotated BGR frame, progress 0..1, stats)
        self._db_pool = ThreadPoolExecutor(max_workers=1)
        self.alert_count = 0

    # -- called from UI thread ------------------------------------------
    def stop(self):
        self._stop_event.set()

    def pop_latest_frame(self):
        with self._frame_lock:
            item, self._latest = self._latest, None
        return item

    # -- worker ---------------------------------------------------------
    def run(self):
        try:
            self._run()
        except Exception as e:
            log.exception("Processing failed")
            self.events.put(("error", str(e)))
        finally:
            self._db_pool.shutdown(wait=True)

    def _run(self):
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        self.events.put(("status", "Loading models…"))
        detector = CheatingDetector()
        monitor = BehaviorMonitor(fps, config.BEHAVIOR_RULES, config.DEFAULT_RULE,
                                  config.ALERT_COOLDOWN_S, config.RED_HOLD_S,
                                  config.KEEP_FLAGGED_RED,  config.MIN_ALERT_CONFIDENCE)
        config.SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

        writer, out_path = None, None
        frame_idx, t0, seen_ids = 0, time.time(), set()
        self.events.put(("status", f"Processing {self.video_path.name}"))

        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                break

            det = detector.process(frame)
            ids = [s.track_id for s in det.students]
            seen_ids.update(ids)
            alerts, red = monitor.update(frame_idx, ids, det.evidence)

            proc_fps = (frame_idx + 1) / max(1e-6, time.time() - t0)
            hud = (f"Students: {len(ids)}  Suspected: {len(red)}  "
                   f"Alerts: {self.alert_count + len(alerts)}  {proc_fps:.1f} FPS")
            annotated = draw_frame(frame, det.students, det.objects, red, hud)

            for a in alerts:
                self._handle_alert(a, annotated, frame_idx / fps)

            if config.SAVE_ANNOTATED_VIDEO:
                if writer is None:
                    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    out_path = config.OUTPUT_DIR / f"{self.video_path.stem}_annotated.mp4"
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(str(out_path),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(annotated)

            stats = {"students": len(ids), "suspected": len(red),
                     "alerts": self.alert_count, "fps": proc_fps,
                     "frame": frame_idx + 1, "total": total}
            with self._frame_lock:
                self._latest = (annotated, (frame_idx + 1) / total if total else 0.0,
                                stats)
            frame_idx += 1

        cap.release()
        if writer is not None:
            writer.release()
        self.events.put(("finished", {
            "frames": frame_idx, "students": len(seen_ids),
            "alerts": self.alert_count, "stopped": self._stop_event.is_set(),
            "output": str(out_path) if out_path else "",
            "seconds": round(time.time() - t0, 1)}))

    def _handle_alert(self, alert, annotated, video_seconds: float):
        now = datetime.now()
        safe_beh = alert.behavior.lower().replace(" ", "_").replace("/", "-")
        shot = config.SCREENSHOT_DIR / (
            f"{now:%Y%m%d_%H%M%S_%f}_id{alert.track_id}_{safe_beh}.jpg")
        saved = cv2.imwrite(str(shot), annotated)

        rec = AlertRecord(
            student_id=alert.track_id, behavior=alert.behavior,
            confidence=alert.confidence,
            detected_at=now.isoformat(timespec="seconds"),
            date=now.strftime("%Y-%m-%d"), time=now.strftime("%I:%M:%S %p"),
            video_name=self.video_path.name,
            video_time=_fmt_video_time(video_seconds),
            frame_index=alert.frame_index,
            screenshot_path=str(shot) if saved else "")
        self.alert_count += 1
        # notify immediately, then persist without blocking the video loop
        self.events.put(("alert", rec, saved))
        fut = self._db_pool.submit(self.store.save, rec)
        fut.add_done_callback(lambda f: self.events.put(
            ("alert_saved", f.result()) if f.exception() is None
            else ("db_error", str(f.exception()))))
