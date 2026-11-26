"""Shared colors, fonts and ttk styles."""
import platform
from tkinter import ttk

BG = "#f1f5f9"
CARD = "#ffffff"
DARK = "#0f172a"
MUTED = "#64748b"
BORDER = "#e2e8f0"
ACCENT = "#2563eb"
RED = "#dc2626"
GREEN = "#16a34a"

_FAMILY = {"Windows": "Segoe UI", "Darwin": "Helvetica Neue"}.get(platform.system(),
                                                                  "DejaVu Sans")
FONT = (_FAMILY, 10)
FONT_BOLD = (_FAMILY, 10, "bold")
FONT_TITLE = (_FAMILY, 16, "bold")
FONT_BIG = (_FAMILY, 20, "bold")
FONT_SMALL = (_FAMILY, 9)


def apply(root):
    root.configure(bg=BG)
    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".", font=FONT, background=BG)
    s.configure("TFrame", background=BG)
    s.configure("Card.TFrame", background=CARD)
    s.configure("TLabel", background=BG, foreground=DARK)
    s.configure("Card.TLabel", background=CARD, foreground=DARK)
    s.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=FONT_SMALL)
    s.configure("Section.TLabel", background=CARD, foreground=DARK, font=FONT_BOLD)

    s.configure("TButton", padding=(12, 7), font=FONT, background=CARD,
                bordercolor=BORDER, focuscolor=CARD)
    s.map("TButton", background=[("active", "#e2e8f0"), ("disabled", BG)])
    s.configure("Accent.TButton", background=ACCENT, foreground="white",
                bordercolor=ACCENT, font=FONT_BOLD)
    s.map("Accent.TButton", background=[("active", "#1d4ed8"), ("disabled", "#93c5fd")])
    s.configure("Danger.TButton", background=RED, foreground="white",
                bordercolor=RED, font=FONT_BOLD)
    s.map("Danger.TButton", background=[("active", "#b91c1c"), ("disabled", "#fca5a5")])

    s.configure("Treeview", rowheight=26, background=CARD, fieldbackground=CARD,
                bordercolor=BORDER, font=FONT_SMALL)
    s.configure("Treeview.Heading", font=FONT_BOLD, background=BG, relief="flat")
    s.map("Treeview", background=[("selected", "#dbeafe")],
          foreground=[("selected", DARK)])
    s.configure("Horizontal.TProgressbar", troughcolor=BORDER, background=ACCENT,
                bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT)
    return s
