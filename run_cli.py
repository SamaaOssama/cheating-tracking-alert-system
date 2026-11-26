"""
Headless runner (no GUI) — handy for testing on a server or Colab.

    python run_cli.py path/to/exam.mp4 [--max-frames 300]
"""
import argparse
import logging
import queue
import sys

from core.video_processor import VideoProcessor
from storage.database import create_alert_store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    store, status = create_alert_store()
    print(status)
    events = queue.Queue()
    worker = VideoProcessor(args.video, store, events)
    worker.start()

    frames = 0
    while True:
        try:
            ev = events.get(timeout=0.2)
        except queue.Empty:
            if worker.pop_latest_frame() is not None:
                frames += 1
                if args.max_frames and frames >= args.max_frames:
                    worker.stop()
            if not worker.is_alive() and events.empty():
                break
            continue
        kind = ev[0]
        if kind == "alert":
            r = ev[1]
            print(f"[ALERT] {r.time} | student {r.student_id} | {r.behavior} | "
                  f"conf {r.confidence:.2f} | video {r.video_time} | {r.screenshot_path}")
        elif kind == "alert_saved":
            print(f"   saved -> {ev[1].storage} {ev[1].screenshot_url}")
        elif kind in ("status", "db_error"):
            print(f"[{kind}] {ev[1]}")
        elif kind == "error":
            print(f"[ERROR] {ev[1]}")
            sys.exit(1)
        elif kind == "finished":
            print("[DONE]", ev[1])
    worker.join()


if __name__ == "__main__":
    main()
