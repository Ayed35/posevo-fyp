"""End-to-end UI tests in a real browser (Playwright + Chromium) against a real `streamlit run app.py`
(step 1d of the webcam/UI test plan, 9 Dec 2026; report 5.2 functional testing).

Everything runs on a TEMPORARY database (POSEVO_DB), never outputs/posevo.db; the error log and the voice-clip
cache of the test server are temporary folders too (POSEVO_ERROR_LOG, POSEVO_AUDIO_CACHE). No camera is used.
Each test makes its own accounts (unique names), so the tests do not depend on each other's order.

Admin:    add user (one-time password shown once), reset password, deactivate / activate, delete (with the
          confirmation step), exercise off / on, sensitivity, edit a feedback message (+ new voice clip).
User:     edit profile, voice cues off, change password (current + new + confirm), download CSV, delete history,
          delete account.
Security: a normal user cannot open Users / Settings (no button, no direct URL), lock-out after 5 wrong passwords,
          no password or hash in any page or in the CSV, a deactivated account cannot sign in, a one-time
          password works only once.

Needs:  pip install playwright && python -m playwright install chromium   (skipped if missing)
Run:    pytest -v tests/test_e2e_ui.py      (about 2-3 minutes: one server, one browser per test)"""
import itertools
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import feedback_messages as fm  # noqa: E402
from db import TEMP_LENGTH, Store  # noqa: E402

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

ADMIN, ADMIN_PW = "boss", "Boss-pass-2026"
TIMEOUT = 20_000                        # ms: one Streamlit rerun takes well under a second here
LOOK_ALIKES = set("Oo0Il1")
_ids = itertools.count(1)
expect.set_options(timeout=TIMEOUT)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    """One app server on a free port with a temporary database, log and audio cache."""
    tmp = tmp_path_factory.mktemp("e2e")
    db = tmp / "e2e.db"
    s = Store(db)
    s.create_user(ADMIN, "Boss", ADMIN_PW, role="admin")
    port = _free_port()
    env = {**os.environ, "POSEVO_DB": str(db), "POSEVO_ERROR_LOG": str(tmp / "errors.log"),
           "POSEVO_AUDIO_CACHE": str(tmp / "audio")}
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port),
                             "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://localhost:{port}"
    for _ in range(120):
        try:
            if urllib.request.urlopen(url + "/_stcore/health", timeout=1).status == 200:
                break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.fail("the app did not start")
    yield {"url": url, "store": s, "admin": s.find_user(ADMIN), "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=20)
    fm.set_overrides({})          # this process's message texts back to the defaults for the other tests


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:                       # chromium not installed
            pytest.skip(f"Chromium for Playwright is not installed: {e}")
        yield b
        b.close()


@pytest.fixture
def page(browser, server):
    ctx = browser.new_context(viewport={"width": 1440, "height": 1100}, accept_downloads=True)
    pg = ctx.new_page()
    pg.set_default_timeout(TIMEOUT)
    pg.seen = []                     # HTML of every screen this test looked at (scanned for secrets)
    yield pg
    ctx.close()


# ------------------------------------------------------------------ helpers

def new_user(server, prefix="u", password="User-pass-123", **kw):
    """A fresh account made directly in the database (unique name per test)."""
    name = f"{prefix}{next(_ids)}{int(time.time() * 1000) % 100000}"
    return server["store"].create_user(name, name.capitalize(), password, actor=server["admin"], **kw), password


def open_app(page, server):
    page.goto(server["url"])
    expect(page.get_by_text("while you move").first).to_be_visible()


def form(page, button):
    return page.locator('[data-testid="stForm"]').filter(has=page.get_by_role("button", name=button, exact=True))


def sign_in(page, username, password):
    f = form(page, "Sign in")
    f.get_by_role("textbox", name="Username", exact=True).fill(username)
    f.get_by_role("textbox", name="Password", exact=True).fill(password)
    f.get_by_role("button", name="Sign in", exact=True).click()


def sign_in_ok(page, server, username, password, landing="Pick your exercise"):
    open_app(page, server)
    sign_in(page, username, password)
    expect(page.get_by_text(landing).first).to_be_visible()
    remember(page)


def remember(page):
    page.wait_for_timeout(300)
    page.seen.append(page.content())


def nav(page, label, text):
    page.locator(".st-key-topnav").get_by_role("button", name=label, exact=True).click()
    expect(page.get_by_text(text).first).to_be_visible()
    remember(page)


def wait_for(fn, timeout=10.0):
    """Polls the database until fn() is true (the app writes it from another process)."""
    end = time.time() + timeout
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.2)
    return fn()


def manage(page, user_id):
    """Opens the user's Manage menu on the Users page and returns its content."""
    body = page.locator('[data-testid="stPopoverBody"]').filter(has=page.locator(f".st-key-reset-{user_id}"))
    if not body.is_visible():                 # the menu stays open after an action in it (Streamlit popover)
        page.locator(f".st-key-manage-{user_id}").get_by_role("button").first.click()
    expect(body).to_be_visible()
    return body


def shown_one_time_password(page, username):
    box = page.locator('[data-testid="stAlertContentSuccess"]').filter(has_text=f"One-time password for @{username}")
    expect(box).to_be_visible()
    return box.locator("strong").inner_text().strip()


def assert_no_secrets(texts, secrets):
    for html in texts:
        assert "$2b$" not in html and "$2a$" not in html and "password_hash" not in html
        for s in secrets:
            i = html.find(s)
            assert i < 0, f"a password appears in the page: ...{html[max(0, i - 160):i + len(s) + 20]}..."


def save_settings(page):
    page.get_by_role("button", name="Save changes").click()
    expect(page.get_by_text("Changes saved.").first).to_be_visible()


# ------------------------------------------------------------------ admin

def test_admin_add_user_one_time_password_shown_once(page, server):
    sign_in_ok(page, server, ADMIN, ADMIN_PW, "Accounts on this device")
    username = f"new{next(_ids)}{int(time.time()) % 10000}"
    page.locator('[data-testid="stPopoverButton"]').filter(has_text="Add user").click()
    f = form(page, "Add user")
    f.get_by_role("textbox", name="Display name", exact=True).fill("New Person")
    f.get_by_role("textbox", name="Username", exact=True).fill(username)
    f.get_by_role("button", name="Add user", exact=True).click()
    temp = shown_one_time_password(page, username)
    assert len(temp) == TEMP_LENGTH and not set(temp) & LOOK_ALIKES
    u = server["store"].find_user(username)
    assert u is not None and u.must_change and u.role == "user"
    nav(page, "Settings", "Feedback messages")              # shown once: gone when the page is opened again
    nav(page, "Users", "Accounts on this device")
    expect(page.get_by_text(f"@{username}").first).to_be_visible()
    assert temp not in page.content()


def test_admin_reset_password(page, server):
    user, pw = new_user(server)
    sign_in_ok(page, server, ADMIN, ADMIN_PW, "Accounts on this device")
    manage(page, user.id).get_by_role("button", name="Reset password").click()
    temp = shown_one_time_password(page, user.username)
    assert not set(temp) & LOOK_ALIKES
    s = server["store"]
    assert s.authenticate(user.username, pw)[0] is None              # old password no longer works
    signed, _ = s.authenticate(user.username, temp)
    assert signed is not None and signed.must_change                   # must change it at sign-in


def test_admin_deactivate_and_activate(page, server, browser):
    user, pw = new_user(server)
    sign_in_ok(page, server, ADMIN, ADMIN_PW, "Accounts on this device")
    manage(page, user.id).get_by_role("button", name="Deactivate").click()
    assert wait_for(lambda: not server["store"].get_user(user.id).active)
    expect(page.locator(f".st-key-act-{user.id}").get_by_role("button", name="Activate")).to_be_attached()
    manage(page, user.id).get_by_role("button", name="Activate").click()
    assert wait_for(lambda: server["store"].get_user(user.id).active)


def test_admin_delete_user_needs_confirmation(page, server):
    user, _ = new_user(server)
    sign_in_ok(page, server, ADMIN, ADMIN_PW, "Accounts on this device")
    body = manage(page, user.id)
    body.get_by_role("button", name="Delete…").click()
    page.wait_for_timeout(800)
    assert server["store"].get_user(user.id) is not None                 # first click only asks
    body = manage(page, user.id) if not page.locator(f".st-key-del-{user.id}").is_visible() else body
    expect(page.get_by_text(f"Delete @{user.username} and all their sets?").first).to_be_visible()
    page.locator(f".st-key-del-{user.id}").get_by_role("button", name="Yes, delete").click()
    expect(page.get_by_text(f"@{user.username} deleted.").first).to_be_visible()
    assert server["store"].get_user(user.id) is None


def test_admin_exercise_off_hides_it_and_on_shows_it(page, server, browser):
    s = server["store"]
    user, pw = new_user(server)
    sign_in_ok(page, server, ADMIN, ADMIN_PW, "Accounts on this device")
    nav(page, "Settings", "Feedback messages")
    page.locator(".st-key-on-lunge").locator("label").first.click()
    save_settings(page)
    assert wait_for(lambda: not s.exercise_settings()["lunge"]["enabled"])
    other = browser.new_context().new_page()
    other.set_default_timeout(TIMEOUT)
    other.seen = []
    sign_in_ok(other, server, user.username, pw)
    assert other.locator(".st-key-excard-lunge").count() == 0
    expect(other.locator(".st-key-excard-squat")).to_be_visible()
    page.locator(".st-key-on-lunge").locator("label").first.click()      # back on
    save_settings(page)
    assert wait_for(lambda: s.exercise_settings()["lunge"]["enabled"])
    nav(other, "Workout", "Pick your exercise")               # a reload would sign out: open the page again
    expect(other.locator(".st-key-excard-lunge")).to_be_visible()
    other.context.close()


def test_admin_sensitivity(page, server):
    s = server["store"]
    sign_in_ok(page, server, ADMIN, ADMIN_PW, "Accounts on this device")
    nav(page, "Settings", "Feedback messages")
    page.locator(".st-key-sens-squat").get_by_text("Strict", exact=True).click()
    save_settings(page)
    assert wait_for(lambda: s.exercise_settings()["squat"]["sensitivity"] == "strict")
    page.locator(".st-key-sens-squat").get_by_text("Standard", exact=True).click()
    save_settings(page)
    assert wait_for(lambda: s.exercise_settings()["squat"]["sensitivity"] == "standard")


def test_admin_edit_message_makes_new_voice_clip(page, server):
    s, new_text = server["store"], "Sit a bit lower"
    sign_in_ok(page, server, ADMIN, ADMIN_PW, "Accounts on this device")
    nav(page, "Settings", "Feedback messages")
    box = page.locator(".st-key-msg-squat-hips_below_knees input")
    expect(box).to_have_value(fm.DEFAULT_CORRECTIONS["squat"]["hips_below_knees"][0])
    box.fill(new_text)
    save_settings(page)
    assert wait_for(lambda: s.message_overrides().get(("squat", "hips_below_knees")) == new_text)
    clips = list((server["tmp"] / "audio").glob("*.wav"))
    assert clips, "no voice clip was made for the edited message"
    page.locator(".st-key-msg-squat-hips_below_knees input").fill("Go lower")     # back to the default
    save_settings(page)
    assert wait_for(lambda: ("squat", "hips_below_knees") not in s.message_overrides())


# ------------------------------------------------------------------ user

def test_user_edit_profile_and_voice_off(page, server):
    user, pw = new_user(server)
    sign_in_ok(page, server, user.username, pw)
    nav(page, "Account", "My data")
    f = form(page, "Save profile")
    f.get_by_role("textbox", name="Display name", exact=True).fill("Changed Name")
    f.get_by_text("Advanced", exact=True).click()
    f.get_by_text("Off (on-screen only)", exact=True).click()
    f.get_by_role("button", name="Save profile").click()
    expect(page.get_by_text("Profile saved.").first).to_be_visible()
    u = server["store"].get_user(user.id)
    assert (u.display_name, u.experience, u.voice_on) == ("Changed Name", "advanced", False)
    expect(page.get_by_text("CN", exact=True).first).to_be_visible()          # avatar initials follow the name


def test_user_change_password_current_new_confirm(page, server):
    user, pw = new_user(server)
    new_pw = "Fresh-pass-789"
    sign_in_ok(page, server, user.username, pw)
    nav(page, "Account", "My data")
    f = form(page, "Update password")

    def submit(current, new, confirm):
        f.get_by_role("textbox", name="Current password", exact=True).fill(current)
        f.get_by_role("textbox", name="New password", exact=True).fill(new)
        f.get_by_role("textbox", name="Confirm new password", exact=True).fill(confirm)
        f.get_by_role("button", name="Update password").click()

    submit(pw, new_pw, new_pw + "x")
    expect(page.get_by_text("The two new passwords are different.").first).to_be_visible()
    submit("Wrong-pass-000", new_pw, new_pw)
    expect(page.get_by_text("The current password is wrong.").first).to_be_visible()
    submit(pw, new_pw, new_pw)
    expect(page.get_by_text("Password updated").first).to_be_visible()
    remember(page)
    s = server["store"]
    assert s.authenticate(user.username, pw)[0] is None and s.authenticate(user.username, new_pw)[0] is not None
    assert_no_secrets(page.seen, [pw, new_pw])


def test_user_download_csv(page, server):
    user, pw = new_user(server)
    server["store"].save_set(user, {"exercise": "squat", "reps": 10, "clean_reps": 7, "tip_reps": 2,
                                    "incomplete": 1, "duration_s": 40.0, "corrections": {"feet_flat": 3}})
    sign_in_ok(page, server, user.username, pw)
    nav(page, "Account", "My data")
    with page.expect_download() as dl:
        page.get_by_role("button", name="Download my data (CSV)").click()
    csv_text = Path(dl.value.path()).read_text()
    assert dl.value.suggested_filename == f"posevo_{user.username}.csv"
    lines = csv_text.splitlines()
    assert lines[1].startswith(user.username) and "squat:feet_flat" in lines[3]
    assert lines[4].split(",")[1:8] == ["squat", "10", "7", "2", "3", "1", "40.0"]
    assert_no_secrets([csv_text], [pw])


def test_user_delete_history(page, server):
    user, pw = new_user(server)
    s = server["store"]
    s.save_set(user, {"exercise": "squat", "reps": 5, "clean_reps": 5, "incomplete": 0, "duration_s": 20.0,
                      "corrections": {}})
    sign_in_ok(page, server, user.username, pw)
    nav(page, "Account", "My data")
    page.locator('[data-testid="stPopoverButton"]').filter(has_text="Delete workout history").click()
    page.locator(".st-key-del-hist").get_by_role("button").click()
    expect(page.get_by_text("Workout history deleted.").first).to_be_visible()
    assert s.sets(user, user.id) == []
    assert s.get_user(user.id) is not None                     # the account itself stays


def test_user_delete_account(page, server):
    user, pw = new_user(server)
    s = server["store"]
    sign_in_ok(page, server, user.username, pw)
    nav(page, "Account", "My data")
    page.locator('[data-testid="stPopoverButton"]').filter(has_text="Delete my account").click()
    page.locator(".st-key-del-acc-pw input").fill("Wrong-pass-000")
    page.locator(".st-key-del-acc").get_by_role("button").click()
    expect(page.get_by_text("The password is wrong.").first).to_be_visible()
    assert s.get_user(user.id) is not None
    page.locator(".st-key-del-acc-pw input").fill(pw)
    page.locator(".st-key-del-acc").get_by_role("button").click()
    expect(page.get_by_text("while you move").first).to_be_visible()       # signed out, back at sign in
    assert s.get_user(user.id) is None
    sign_in(page, user.username, pw)
    expect(page.get_by_text("Wrong username or password.").first).to_be_visible()


# ------------------------------------------------------------------ security

def test_user_cannot_open_admin_pages(page, server):
    user, pw = new_user(server)
    sign_in_ok(page, server, user.username, pw)
    bar = page.locator(".st-key-topnav")
    for label in ("Users", "Settings"):
        assert bar.get_by_role("button", name=label, exact=True).count() == 0
    # direct attempts: query parameters and paths (the app keeps the page in the server-side session only)
    for path in ("/?page=admin_users", "/?page=admin_settings", "/admin_users", "/admin_settings",
                 "/?page=admin_progress&view_user=1"):
        page.goto(server["url"] + path)
        page.wait_for_timeout(1500)
        html = page.content()
        assert "Accounts on this device" not in html and "Feedback messages" not in html, path
        assert "Exercises, sensitivity and feedback messages" not in html, path


def test_lock_out_after_five_wrong_passwords(page, server):
    user, pw = new_user(server)
    open_app(page, server)
    for i in range(5):
        sign_in(page, user.username, f"Wrong-pass-{i}00")
        expect(page.get_by_text("Wrong username or password.").first).to_be_visible()
        page.wait_for_timeout(300)
    sign_in(page, user.username, pw)                            # right password, but locked now
    expect(page.get_by_text("Too many attempts").first).to_be_visible()
    expect(page.get_by_text("Pick your exercise")).to_have_count(0)


def test_no_password_or_hash_in_any_page_or_csv(page, server, browser):
    s = server["store"]
    user, pw = new_user(server)
    s.save_set(user, {"exercise": "push_up", "reps": 8, "clean_reps": 6, "incomplete": 1, "duration_s": 30.0,
                      "corrections": {"sagging": 2}})
    sign_in_ok(page, server, user.username, pw)
    nav(page, "My progress", "Recent sessions")
    nav(page, "Account", "My data")
    with page.expect_download() as dl:
        page.get_by_role("button", name="Download my data (CSV)").click()
    csv_text = Path(dl.value.path()).read_text()
    nav(page, "Workout", "Pick your exercise")
    admin_page = browser.new_context().new_page()
    admin_page.set_default_timeout(TIMEOUT)
    admin_page.seen = []
    sign_in_ok(admin_page, server, ADMIN, ADMIN_PW, "Accounts on this device")
    manage(admin_page, user.id).get_by_role("button", name="Progress").click()
    expect(admin_page.get_by_text("workout numbers only").first).to_be_visible()
    remember(admin_page)
    admin_page.get_by_role("button", name="← Back to users").click()
    nav(admin_page, "Settings", "Feedback messages")
    nav(admin_page, "Account", "My data")
    hashes = [r[0] for r in sqlite3_rows(s.path, "SELECT password_hash FROM users")]
    pages = page.seen + admin_page.seen + [csv_text]
    assert len(pages) >= 8
    assert_no_secrets(pages, [pw, ADMIN_PW] + hashes)
    admin_page.context.close()


def sqlite3_rows(path, sql):
    import sqlite3
    with sqlite3.connect(path) as c:
        return c.execute(sql).fetchall()


def test_deactivated_account_cannot_sign_in(page, server):
    s = server["store"]
    user, pw = new_user(server)
    s.set_active(server["admin"], user.id, False)
    open_app(page, server)
    sign_in(page, user.username, pw)
    expect(page.get_by_text("This account is deactivated").first).to_be_visible()
    expect(page.get_by_text("Pick your exercise")).to_have_count(0)


def test_deactivated_while_signed_in_is_signed_out(page, server):
    s = server["store"]
    user, pw = new_user(server)
    sign_in_ok(page, server, user.username, pw)
    s.set_active(server["admin"], user.id, False)
    page.locator(".st-key-topnav").get_by_role("button", name="My progress", exact=True).click()
    expect(page.get_by_text("while you move").first).to_be_visible()      # next click: signed out
    expect(page.get_by_text("Recent sessions")).to_have_count(0)


def test_one_time_password_works_only_once(page, server):
    s = server["store"]
    user, _ = new_user(server)
    temp = s.reset_password(server["admin"], user.id)
    new_pw = "Mine-pass-4321"
    open_app(page, server)
    sign_in(page, user.username, temp)
    expect(page.get_by_text("Choose a new one to continue").first).to_be_visible()
    f = form(page, "Update password")
    f.get_by_role("textbox", name="Temporary password", exact=True).fill(temp)
    f.get_by_role("textbox", name="New password", exact=True).fill(new_pw)
    f.get_by_role("textbox", name="Confirm new password", exact=True).fill(new_pw)
    f.get_by_role("button", name="Update password").click()
    expect(page.get_by_text("Pick your exercise").first).to_be_visible()
    page.locator(".st-key-topnav").get_by_role("button", name="Sign out").click()
    expect(page.get_by_text("while you move").first).to_be_visible()
    sign_in(page, user.username, temp)                                    # second use of the one-time password
    expect(page.get_by_text("Wrong username or password.").first).to_be_visible()
    sign_in(page, user.username, new_pw)
    expect(page.get_by_text("Pick your exercise").first).to_be_visible()
