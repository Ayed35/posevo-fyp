"""Error logging of the live app (REPORT_NOTES 2026-11-24).
streamlit-webrtc logs an exception in the video callback to a logger that only has a NullHandler, so the
error was invisible and the worker thread stopped (video frozen, counter stopped). Here every error of
the app and of streamlit-webrtc is printed in the terminal AND appended to outputs/posevo_errors.log.
Text only (traceback, exercise, frame number): never an image or a landmark."""
import logging
import os
import sys
from pathlib import Path

from config import OUTPUT_DIR

ERROR_LOG = Path(os.environ.get("POSEVO_ERROR_LOG") or OUTPUT_DIR / "posevo_errors.log")   # env: tests
_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger():
    log = logging.getLogger("posevo")
    if getattr(log, "_posevo_ready", False):
        return log
    log.setLevel(logging.INFO)
    log.propagate = False
    handlers = [logging.StreamHandler(sys.stderr)]
    try:
        handlers.append(logging.FileHandler(ERROR_LOG, encoding="utf-8"))
    except OSError:
        pass
    for h in handlers:
        h.setFormatter(logging.Formatter(_FORMAT))
        h.setLevel(logging.WARNING)
        log.addHandler(h)
    webrtc = logging.getLogger("streamlit_webrtc")        # its own errors were swallowed (NullHandler)
    for h in handlers:
        webrtc.addHandler(h)
    webrtc.setLevel(logging.ERROR)        # not its "frames dropped" warnings
    log._posevo_ready = True
    return log
