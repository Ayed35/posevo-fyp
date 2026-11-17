"""Screen-level checks with Streamlit's AppTest (no camera): sign in, role routing, forced password change.
The database is a temporary file (POSEVO_DB), never outputs/posevo.db.  Run:  pytest -v"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest  # noqa: E402

from db import Store  # noqa: E402


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("POSEVO_DB", str(tmp_path / "ui.db"))
    s = Store()
    admin = s.create_user("trainer", "Trainer", "Admin-pass-123", role="admin")
    s.create_user("ayed", "Ayed", "user-pass-456")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    return at, s, admin


def sign_in(at, username, password):
    [t for t in at.text_input if t.label == "Username"][0].input(username)
    [t for t in at.text_input if t.label == "Password"][0].input(password)
    [b for b in at.button if b.label == "Sign in"][0].click()
    at.run()


def text(at):
    return " ".join(m.value for m in at.markdown) + " ".join(e.value for e in at.error)


def test_signed_out_sees_only_sign_in(app):
    at, _, _ = app
    at.session_state.page = "admin_users"
    at.run()
    assert "Sign in" in text(at) and "Users</div>" not in text(at)


def test_wrong_password_shows_generic_error(app):
    at, _, _ = app
    sign_in(at, "ayed", "wrong-pass-1")
    assert [e.value for e in at.error] == ["Wrong username or password."]


def test_user_signs_in_to_home_and_cannot_open_admin_pages(app):
    at, _, _ = app
    sign_in(at, "ayed", "user-pass-456")
    assert not at.exception and "Pick your exercise" in text(at)
    for page in ("admin_users", "admin_settings", "admin_progress"):
        at.session_state.page = page
        at.run()
        assert "You do not have access to that page." in text(at)
        assert "Accounts on this device" not in text(at) and "Feedback messages" not in text(at)


def test_admin_sees_users_without_passwords(app):
    at, _, _ = app
    sign_in(at, "trainer", "Admin-pass-123")
    page = text(at)
    assert not at.exception and "Accounts on this device" in page and "@ayed" in page
    assert "user-pass-456" not in page and "$2b$" not in page
    at.session_state.page = "admin_settings"
    at.run()
    assert not at.exception and "Feedback messages" in text(at)


def test_reset_password_forces_change_at_next_sign_in(app):
    at, s, admin = app
    temp = s.reset_password(admin, s.find_user("ayed").id)
    sign_in(at, "ayed", temp)
    assert "New password" in text(at)
    at.session_state.page = "home"
    at.run()
    assert "Pick your exercise" not in text(at)          # nothing else opens before the change


def test_progress_and_account_pages_render(app):
    at, s, _ = app
    user = s.find_user("ayed")
    s.save_set(user, {"exercise": "squat", "reps": 10, "clean_reps": 7, "incomplete": 1, "duration_s": 40.0,
                      "corrections": {"hips_below_knees": 3}})
    sign_in(at, "ayed", "user-pass-456")
    for page, expected in (("progress", "Recent sessions"), ("account", "My data")):
        at.session_state.page = page
        at.run()
        assert not at.exception and expected in text(at)
        if page == "progress":
            assert "Go lower" in text(at)      # main correction of the saved set


def test_admin_reset_button_shows_one_time_password_once(app):
    at, s, _ = app
    sign_in(at, "trainer", "Admin-pass-123")
    ayed = s.find_user("ayed")
    at.button(key=f"reset-{ayed.id}").click()
    at.run()
    msg = [m.value for m in at.success]
    assert msg and "One-time password for @ayed" in msg[0]
    temp = msg[0].split("**")[1]
    assert s.authenticate("ayed", temp)[0].must_change
    at.run()                                                  # next run: not shown again
    assert not any("One-time password" in m.value for m in at.success)
