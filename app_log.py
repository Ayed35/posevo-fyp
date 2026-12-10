import logging
import os
import sys
from pathlib import Path

from config import OUTPUT_DIR

ERROR_LOG = Path(os.environ.get("POSEVO_ERROR_LOG") or OUTPUT_DIR / "posevo_errors.log")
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
    webrtc = logging.getLogger("streamlit_webrtc")
    for h in handlers:
        webrtc.addHandler(h)
    webrtc.setLevel(logging.ERROR)
    log._posevo_ready = True
    return log
