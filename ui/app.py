"""Main Tkinter window."""
import logging
import queue
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import config
from core.video_processor import VideoProcessor
from storage.database import create_alert_store
from ui import theme
from ui.history_window import AlertHistoryWindow, ScreenshotViewer, open_path
from ui.notifications import Notifier

log = logging.getLogger(__name__)
VIDEO_TYPES = [("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v"), ("All files", "*.*")]


class CheatingAlertApp(tk.Tk):
    POLL_MS = 30

    def __init__(self):
        super().__init__()
        self.title(config.APP_TITLE)
        self.geometry("1280x780")
        self.minsize(1000, 640)
        theme.apply(self)
        self._set_icon()

        self.store, db_status = create_alert_store()
        self.events: queue.Queue = queue.Queue()
        self.worker: VideoProcessor | None = None
        self.video_path: str | None = None
        self.live_alerts: dict[str, dict] = {}
        self._photo = None
        self.notifier = Notifier(self)

        self._build_header(db_status)
        self._build_toolbar()
        self._build_body()
        self._build_footer()
        self._set_running(False)

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(self.POLL_MS, self._poll)

    # ------------------------------------------------------------------ UI
    def _set_icon(self):
        try:
            if config.ICON_ICO.exists() and self.tk.call("tk", "windowingsystem") == "win32":
                self.iconbitmap(default=str(config.ICON_ICO))
            if config.ICON_PNG.exists():
                self._icon = ImageTk.PhotoImage(Image.open(config.ICON_PNG).resize((64, 64)))
                self.iconphoto(True, self._icon)
        except Exception as e:
            log.debug("Icon not set: %s", e)

    def _build_header(self, db_status):
        h = tk.Frame(self, bg=theme.DARK, height=64)
        h.pack(fill="x")
        if config.ICON_PNG.exists():
            self._hdr_icon = ImageTk.PhotoImage(Image.open(config.ICON_PNG).resize((40, 40)))
            tk.Label(h, image=self._hdr_icon, bg=theme.DARK).pack(side="left", padx=(16, 10),
                                                                 pady=12)
        box = tk.Frame(h, bg=theme.DARK)
        box.pack(side="left", pady=10)
        tk.Label(box, text=config.APP_TITLE, font=theme.FONT_TITLE, fg="white",
                 bg=theme.DARK).pack(anchor="w")
        self.db_lbl = tk.Label(box, text=db_status, font=theme.FONT_SMALL, fg="#94a3b8",
                               bg=theme.DARK)
        self.db_lbl.pack(anchor="w")

    def _build_toolbar(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=16, pady=(12, 8))
        self.btn_upload = ttk.Button(bar, text="Upload Video", style="Accent.TButton",
                                     command=self.upload_video)
        self.btn_upload.pack(side="left")
        self.btn_start = ttk.Button(bar, text="▶  Process Again", command=self.start)
        self.btn_start.pack(side="left", padx=6)
        self.btn_stop = ttk.Button(bar, text="■  Stop", style="Danger.TButton",
                                   command=self.stop)
        self.btn_stop.pack(side="left")

        ttk.Button(bar, text="Screenshots Folder",
                   command=lambda: open_path(config.SCREENSHOT_DIR)).pack(side="right")
        ttk.Button(bar, text="Open Screenshot",
                   command=self.open_selected_screenshot).pack(side="right", padx=6)
        ttk.Button(bar, text="Alert History",
                   command=lambda: AlertHistoryWindow(self, self.store)).pack(side="right")

    def _build_body(self):
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=16)

        # video panel
        vcard = tk.Frame(body, bg="#0b1220", highlightthickness=1,
                         highlightbackground=theme.BORDER)
        vcard.pack(side="left", fill="both", expand=True)
        self.video_lbl = tk.Label(vcard, bg="#0b1220", fg="#94a3b8", font=theme.FONT,
                                  text="Upload an exam video to start monitoring.\n\n"
                                       "Green box = normal student    Red box = suspected cheating")
        self.video_lbl.pack(fill="both", expand=True)

        # sidebar
        side = ttk.Frame(body, style="Card.TFrame", width=340)
        side.pack(side="right", fill="y", padx=(12, 0))
        side.pack_propagate(False)

        stats = ttk.Frame(side, style="Card.TFrame")
        stats.pack(fill="x", padx=14, pady=(14, 8))
        self.stat_vars = {}
        for i, (key, title, color) in enumerate([("students", "Students", theme.GREEN),
                                                 ("suspected", "Suspected", theme.RED),
                                                 ("alerts", "Alerts", theme.ACCENT)]):
            f = ttk.Frame(stats, style="Card.TFrame")
            f.grid(row=0, column=i, sticky="ew", padx=4)
            stats.columnconfigure(i, weight=1)
            var = tk.StringVar(value="0")
            tk.Label(f, textvariable=var, font=theme.FONT_BIG, fg=color,
                     bg=theme.CARD).pack()
            ttk.Label(f, text=title, style="Muted.TLabel").pack()
            self.stat_vars[key] = var

        ttk.Separator(side).pack(fill="x", padx=14, pady=6)
        ttk.Label(side, text="Live Alerts", style="Section.TLabel").pack(anchor="w", padx=14)
        ttk.Label(side, text="Double-click an alert to view its screenshot",
                  style="Muted.TLabel").pack(anchor="w", padx=14, pady=(0, 6))

        tf = ttk.Frame(side, style="Card.TFrame")
        tf.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        cols = [("time", "Time", 92), ("id", "ID", 34), ("behavior", "Behavior", 112),
                ("conf", "Conf.", 50)]
        self.alert_tree = ttk.Treeview(tf, columns=[c[0] for c in cols], show="headings",
                                       selectmode="browse")
        for key, title, w in cols:
            self.alert_tree.heading(key, text=title)
            self.alert_tree.column(key, width=w, anchor="w", stretch=key == "behavior")
        self.alert_tree.tag_configure("pending", foreground=theme.MUTED)
        self.alert_tree.tag_configure("saved", foreground=theme.DARK)
        self.alert_tree.tag_configure("error", foreground=theme.RED)
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.alert_tree.yview)
        self.alert_tree.configure(yscrollcommand=sb.set)
        self.alert_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.alert_tree.bind("<Double-1>", lambda _e: self.open_selected_screenshot())

    def _build_footer(self):
        f = ttk.Frame(self)
        f.pack(fill="x", padx=16, pady=10)
        self.progress = ttk.Progressbar(f, maximum=1.0, length=320)
        self.progress.pack(side="left")
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(f, textvariable=self.status_var, foreground=theme.MUTED).pack(
            side="left", padx=12)

    def _set_running(self, running: bool):
        self.btn_upload.state(["disabled"] if running else ["!disabled"])
        self.btn_start.state(["disabled"] if running or not self.video_path else ["!disabled"])
        self.btn_stop.state(["!disabled"] if running else ["disabled"])

    # -------------------------------------------------------------- actions
    def upload_video(self):
        path = filedialog.askopenfilename(title="Select exam video", filetypes=VIDEO_TYPES)
        if path:
            self.video_path = path
            self.start()

    def start(self):
        if not self.video_path or (self.worker and self.worker.is_alive()):
            return
        self.alert_tree.delete(*self.alert_tree.get_children())
        self.live_alerts.clear()
        for v in self.stat_vars.values():
            v.set("0")
        self.progress["value"] = 0
        self.events = queue.Queue()
        self.worker = VideoProcessor(self.video_path, self.store, self.events)
        self.worker.start()
        self.status_var.set(f"Starting {Path(self.video_path).name}…")
        self._set_running(True)

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.status_var.set("Stopping…")

    def open_selected_screenshot(self):
        sel = self.alert_tree.selection()
        if not sel:
            if self.live_alerts:
                sel = (self.alert_tree.get_children()[0],)    # newest
            else:
                AlertHistoryWindow(self, self.store)   # nothing live -> pick from history
                return
        ScreenshotViewer(self, self.live_alerts[sel[0]])

    # ------------------------------------------------------------ polling
    def _poll(self):
        if self.worker is not None:
            item = self.worker.pop_latest_frame()
            if item is not None:
                frame, progress, stats = item
                self._show_frame(frame)
                self.progress["value"] = progress
                for k in ("students", "suspected", "alerts"):
                    self.stat_vars[k].set(str(stats[k]))
                total = f"/{stats['total']}" if stats["total"] else ""
                self.status_var.set(f"Frame {stats['frame']}{total} · "
                                    f"{stats['fps']:.1f} FPS · {Path(self.video_path).name}")
        try:
            while True:
                self._handle_event(self.events.get_nowait())
        except queue.Empty:
            pass
        self.after(self.POLL_MS, self._poll)

    def _show_frame(self, frame):
        w = max(self.video_lbl.winfo_width(), 100)
        h = max(self.video_lbl.winfo_height(), 100)
        fh, fw = frame.shape[:2]
        scale = min(w / fw, h / fh)
        img = cv2.resize(frame, (max(1, int(fw * scale)), max(1, int(fh * scale))),
                         interpolation=cv2.INTER_AREA)
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.video_lbl.configure(image=self._photo, text="")

    def _handle_event(self, ev):
        kind = ev[0]
        if kind == "status":
            self.status_var.set(ev[1])
        elif kind == "alert":
            rec, saved = ev[1], ev[2]
            self.live_alerts[rec.id] = asdict(rec)
            self.alert_tree.insert("", 0, iid=rec.id, tags=("pending",), values=(
                rec.time, rec.student_id, rec.behavior, f"{rec.confidence:.0%}"))
            self.notifier.cheating_alert(rec, saved)
        elif kind == "alert_saved":
            rec = ev[1]
            self.live_alerts[rec.id] = asdict(rec)
            if self.alert_tree.exists(rec.id):
                self.alert_tree.item(rec.id, tags=("saved",))
        elif kind == "db_error":
            self.status_var.set(f"Database error: {ev[1]}")
        elif kind == "error":
            self._set_running(False)
            messagebox.showerror("Processing error", ev[1], parent=self)
        elif kind == "finished":
            s = ev[1]
            self._set_running(False)
            self.progress["value"] = 1.0 if not s["stopped"] else self.progress["value"]
            msg = (f"{'Stopped' if s['stopped'] else 'Finished'} · {s['frames']} frames · "
                   f"{s['students']} students tracked · {s['alerts']} alerts · {s['seconds']}s")
            self.status_var.set(msg)
            if s["output"]:
                self.notifier.info("Processing complete",
                                   f"{s['alerts']} alerts. Annotated video saved to "
                                   f"outputs/{Path(s['output']).name}")

    def on_close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno("Exit", "A video is still being processed. Stop and exit?"):
                return
            self.worker.stop()
            self.worker.join(timeout=3)
        self.destroy()
