"""Alert History window + Screenshot Viewer."""
import io
import os
import platform
import subprocess
import threading
import tkinter as tk
import urllib.request
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from ui import theme


def open_path(path):
    """Open a file or folder with the OS default application."""
    path = str(path)
    if platform.system() == "Windows":
        os.startfile(path)                       # noqa: S606
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


# ---------------------------------------------------------------------------
class ScreenshotViewer(tk.Toplevel):
    MAX_W, MAX_H = 960, 620

    def __init__(self, master, alert: dict):
        super().__init__(master)
        self.alert = alert
        self.title(f"Screenshot — Student {alert.get('student_id')} · "
                   f"{alert.get('behavior')}")
        self.configure(bg=theme.CARD)
        self.transient(master)

        info = (f"{alert.get('date', '')}  {alert.get('time', '')}   |   "
                f"Student ID {alert.get('student_id')}   |   {alert.get('behavior')}   |   "
                f"Confidence {float(alert.get('confidence', 0)):.0%}   |   "
                f"{alert.get('video_name', '')} @ {alert.get('video_time', '')}")
        ttk.Label(self, text=info, style="Section.TLabel").pack(padx=14, pady=(12, 6),
                                                                 anchor="w")
        self.img_label = tk.Label(self, bg="#111827", fg="white",
                                  text="Loading screenshot…", width=100, height=25)
        self.img_label.pack(padx=14, pady=6)

        bar = ttk.Frame(self, style="Card.TFrame")
        bar.pack(fill="x", padx=14, pady=(4, 12))
        path = alert.get("screenshot_path", "")
        if path and Path(path).exists():
            ttk.Button(bar, text="Open file", command=lambda: open_path(path)).pack(side="left")
            ttk.Button(bar, text="Open folder",
                       command=lambda: open_path(Path(path).parent)).pack(side="left", padx=6)
        if alert.get("screenshot_url"):
            import webbrowser
            ttk.Button(bar, text="Open Firebase URL",
                       command=lambda: webbrowser.open(alert["screenshot_url"])
                       ).pack(side="left")
        ttk.Button(bar, text="Close", command=self.destroy).pack(side="right")

        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        """Local file first; download from Firebase Storage if it's not on this PC."""
        try:
            path = self.alert.get("screenshot_path", "")
            if path and Path(path).exists():
                img = Image.open(path)
            elif self.alert.get("screenshot_url"):
                with urllib.request.urlopen(self.alert["screenshot_url"], timeout=15) as r:
                    img = Image.open(io.BytesIO(r.read()))
            else:
                raise FileNotFoundError("Screenshot not found locally and no URL saved.")
            img.load()
            img.thumbnail((self.MAX_W, self.MAX_H))
            self.after(0, self._show, img)
        except Exception as e:
            self.after(0, lambda: self.img_label.configure(text=f"Could not load: {e}"))

    def _show(self, img):
        self._photo = ImageTk.PhotoImage(img)      # keep a reference
        self.img_label.configure(image=self._photo, text="", width=img.width,
                                 height=img.height)


# ---------------------------------------------------------------------------
class AlertHistoryWindow(tk.Toplevel):
    COLUMNS = [("date", "Date", 95), ("time", "Time", 95), ("student_id", "Student", 70),
               ("behavior", "Behavior", 140), ("confidence", "Confidence", 85),
               ("video_name", "Video", 150), ("video_time", "Video time", 80),
               ("storage", "Saved in", 170)]

    def __init__(self, master, store):
        super().__init__(master)
        self.store = store
        self.rows: dict[str, dict] = {}
        self.title("Alert History")
        self.geometry("1000x520")
        self.configure(bg=theme.CARD)

        top = ttk.Frame(self, style="Card.TFrame")
        top.pack(fill="x", padx=14, pady=(12, 6))
        ttk.Label(top, text="Alert History", font=theme.FONT_TITLE,
                  style="Card.TLabel").pack(side="left")
        self.count_lbl = ttk.Label(top, text="", style="Muted.TLabel")
        self.count_lbl.pack(side="left", padx=12)
        ttk.Button(top, text="Refresh", command=self.refresh).pack(side="right")
        ttk.Button(top, text="Open Screenshot", style="Accent.TButton",
                   command=self.open_selected).pack(side="right", padx=6)

        frame = ttk.Frame(self, style="Card.TFrame")
        frame.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        self.tree = ttk.Treeview(frame, columns=[c[0] for c in self.COLUMNS],
                                 show="headings", selectmode="browse")
        for key, title, width in self.COLUMNS:
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor="w")
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<Double-1>", lambda _e: self.open_selected())

        self.refresh()

    def refresh(self):
        self.count_lbl.configure(text=f"Loading from {self.store.name}…")
        threading.Thread(target=self._fetch, daemon=True).start()

    def _fetch(self):
        try:
            rows = self.store.list_alerts()
            self.after(0, self._populate, rows)
        except Exception as e:
            err = str(e)
            self.after(0, lambda: self.count_lbl.configure(text=f"Error: {err}"))

    def _populate(self, rows):
        self.tree.delete(*self.tree.get_children())
        self.rows.clear()
        for r in rows:
            vals = [r.get(k, "") for k, _, _ in self.COLUMNS]
            vals[4] = f"{float(r.get('confidence', 0)):.0%}"
            iid = self.tree.insert("", "end", values=vals)
            self.rows[iid] = r
        self.count_lbl.configure(text=f"{len(rows)} alerts · {self.store.name}")

    def open_selected(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("Alert History", "Select an alert first.", parent=self)
            return
        ScreenshotViewer(self, self.rows[sel[0]])
