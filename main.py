"""Entry point: python main.py"""
import logging
import os
import sys

# make imports work no matter where the script is launched from
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)   # YOLO weights download next to the project

from ui.app import CheatingAlertApp  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    CheatingAlertApp().mainloop()
