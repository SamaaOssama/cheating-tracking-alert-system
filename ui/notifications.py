"""
Immediate cheating notifications:
  * in-app toast popup (top-right of the app window, stacks, auto-closes)
  * system notification through `plyer` (Windows/macOS/Linux) if available
  * a beep
"""
import logging
import threading
import tkinter as tk

import config
from ui import theme

log = logging.getLogger(__name__)


class Notifier:
    WIDTH = 330

    def __init__(self, root: tk.Tk):
        self.root = root
        self.toasts: list[tk.Toplevel] = []

    def cheating_alert(self, rec, screenshot_saved: bool):
        lines = [f"Behavior: {rec.behavior}",
                 f"Student ID: {rec.student_id}   Confidence: {rec.confidence:.0%}",
                 f"Time: {rec.time}   (video {rec.video_time})",
                 "Screenshot saved successfully." if screenshot_saved
                 else "Screenshot could not be saved!"]
        self.toast("⚠  Cheating Alert Detected", lines, theme.RED)
        self.root.bell()
        if config.SYSTEM_NOTIFICATIONS:
            threading.Thread(target=self._system_notify,
                             args=("Cheating Alert Detected", "\n".join(lines[:3])),
                             daemon=True).start()

    def info(self, title: str, message: str):
        self.toast(title, [message], theme.ACCENT)

    # ------------------------------------------------------------------
    def toast(self, title: str, lines: list[str], color: str):
        t = tk.Toplevel(self.root)
        t.overrideredirect(True)
        t.attributes("-topmost", True)
        t.configure(bg=color)
        body = tk.Frame(t, bg=theme.CARD)
        body.pack(fill="both", expand=True, padx=(5, 0))   # colored left stripe
        tk.Label(body, text=title, font=theme.FONT_BOLD, fg=color, bg=theme.CARD,
                 anchor="w").pack(fill="x", padx=12, pady=(10, 4))
        for ln in lines:
            tk.Label(body, text=ln, font=theme.FONT_SMALL, fg=theme.DARK, bg=theme.CARD,
                     anchor="w", justify="left", wraplength=self.WIDTH - 30
                     ).pack(fill="x", padx=12)
        tk.Frame(body, height=10, bg=theme.CARD).pack()
        for w in [t, body, *body.winfo_children()]:
            w.bind("<Button-1>", lambda _e, tt=t: self._close(tt))

        self.toasts.append(t)
        self._layout()
        t.after(config.NOTIFICATION_SECONDS * 1000, lambda: self._close(t))

    def _close(self, t):
        if t in self.toasts:
            self.toasts.remove(t)
            t.destroy()
            self._layout()

    def _layout(self):
        self.root.update_idletasks()
        # bottom-right corner, newest at the bottom, stacking upwards
        x = self.root.winfo_rootx() + self.root.winfo_width() - self.WIDTH - 24
        y = self.root.winfo_rooty() + self.root.winfo_height() - 56
        for t in reversed(self.toasts[-4:]):      # show at most 4 at once
            t.update_idletasks()
            h = t.winfo_reqheight()
            y -= h
            t.geometry(f"{self.WIDTH}x{h}+{x}+{y}")
            y -= 8

    @staticmethod
    def _system_notify(title, message):
        try:
            from plyer import notification
            notification.notify(title=title, message=message,
                                app_name=config.APP_TITLE, timeout=6,
                                app_icon=str(config.ICON_ICO)
                                if config.ICON_ICO.exists() else "")
        except Exception as e:      # plyer missing / no notification daemon
            log.debug("System notification unavailable: %s", e)
