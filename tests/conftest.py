"""Shared test set-up: tests never write into the real outputs/ logs (perf_log.csv, live_diag.csv,
posevo_errors.log). Before 6 Dec 2026 the counter tests wrote simulated errors into posevo_errors.log,
which made the real log harder to read."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_log  # noqa: E402
import perf_log  # noqa: E402


@pytest.fixture(autouse=True, scope="session")
def _test_error_log(tmp_path_factory):
    """The error log file of the whole test session goes to a temporary folder."""
    app_log.ERROR_LOG = tmp_path_factory.mktemp("logs") / "posevo_errors.log"


@pytest.fixture(autouse=True)
def _test_perf_logs(tmp_path, monkeypatch):
    """camera.PosevoProcessor.finish() appends a row to perf_log.csv and live_diag.csv: temporary files."""
    perf, diag = perf_log.append_perf, perf_log.append_diag
    monkeypatch.setattr(perf_log, "append_perf", lambda row, path=tmp_path / "perf.csv": perf(row, path))
    monkeypatch.setattr(perf_log, "append_diag",
                        lambda ex, d, path=tmp_path / "diag.csv", now=None: diag(ex, d, path, now))
    import camera
    monkeypatch.setattr(camera, "append_perf", perf_log.append_perf)
    monkeypatch.setattr(camera, "append_diag", perf_log.append_diag)
