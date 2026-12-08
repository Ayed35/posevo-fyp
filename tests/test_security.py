"""Security tests for accounts (decisions 27-30): passwords only as salted hashes, admins never see
passwords, normal users cannot use admin pages or admin actions, lock-out, one-time reset passwords,
only numbers stored per set.  Run:  pytest -v"""
import sqlite3
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import feedback_messages as fm  # noqa: E402
from db import ADMIN_PAGES, MAX_FAILED, Store, User, can_open  # noqa: E402

ADMIN_PW, USER_PW = "Admin-pass-123", "user-pass-456"
SUMMARY = {"exercise": "squat", "reps": 10, "clean_reps": 7, "incomplete": 1, "duration_s": 42.0,
           "corrections": {"hips_below_knees": 2, "feet_flat": 1}, "rep_quality": ["good"] * 7}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db")
    yield s
    fm.set_overrides({})          # messages back to the defaults for the other tests


@pytest.fixture
def admin(store):
    return store.create_user("trainer", "Trainer", ADMIN_PW, role="admin")      # first admin: allowed


@pytest.fixture
def user(store, admin):
    return store.create_user("ayed", "Ayed", USER_PW)


def raw_rows(store):
    with sqlite3.connect(store.path) as c:
        return c.execute("SELECT username, password_hash FROM users").fetchall()


# ---------------------------------------------------------------- passwords

def test_password_is_not_stored_as_text(store, admin, user):
    for username, h in raw_rows(store):
        pw = ADMIN_PW if username == "trainer" else USER_PW
        assert pw not in h and h.startswith("$2b$") and len(h) == 60    # bcrypt hash
    db_bytes = Path(store.path).read_bytes()
    assert ADMIN_PW.encode() not in db_bytes and USER_PW.encode() not in db_bytes


def test_same_password_gives_different_hashes(store, admin):
    store.create_user("user1", "U1", "Same-pass-1")
    store.create_user("user2", "U2", "Same-pass-1")
    hashes = dict(raw_rows(store))
    assert hashes["user1"] != hashes["user2"]                                  # salted


def test_no_user_object_carries_a_password_or_hash(store, admin, user):
    for u in [user, store.get_user(user.id), store.authenticate("ayed", USER_PW)[0]] + \
             [row["user"] for row in store.list_users(admin)]:
        fields = asdict(u)
        assert not any("pass" in k or "hash" in k for k in fields)
        assert USER_PW not in str(fields) and "$2b$" not in str(fields)


def test_sign_in_right_and_wrong(store, user):
    assert store.authenticate("ayed", USER_PW)[0].id == user.id
    assert store.authenticate("AYED ", USER_PW)[0].id == user.id        # username not case sensitive
    u, msg = store.authenticate("ayed", "wrong-pass-1")
    assert u is None and msg == store.authenticate("nobody", "x")[1]     # does not reveal if the user exists


def test_lock_after_too_many_wrong_passwords(store, user):
    for _ in range(MAX_FAILED):
        store.authenticate("ayed", "wrong-pass-1")
    u, msg = store.authenticate("ayed", USER_PW)
    assert u is None and "Too many attempts" in msg


@pytest.mark.parametrize("pw", ["short1", "nonumbersatall", "12345678901", "x" * 70 + "1"])
def test_weak_passwords_rejected(store, pw):
    with pytest.raises(ValueError):
        store.create_user("newuser", "New", pw)


def test_reset_gives_one_time_password_that_must_be_changed(store, admin, user):
    temp = store.reset_password(admin, user.id)
    assert store.authenticate("ayed", USER_PW)[0] is None                # old password no longer works
    u, _ = store.authenticate("ayed", temp)
    assert u.must_change and can_open(u, "change_password") and not can_open(u, "home")
    u = store.change_password(u, temp, "Brand-new-pass-9")
    assert not u.must_change and can_open(u, "home")
    assert store.authenticate("ayed", temp)[0] is None                   # one-time: gone after the change
    assert temp not in str(raw_rows(store))


def test_change_password_needs_the_current_one(store, user):
    with pytest.raises(ValueError):
        store.change_password(user, "wrong-pass-1", "Brand-new-pass-9")


# ---------------------------------------------------------------- roles

@pytest.mark.parametrize("page", sorted(ADMIN_PAGES))
def test_normal_user_cannot_open_admin_pages(user, page):
    assert not can_open(user, page)


def test_admin_opens_admin_pages_and_signed_out_opens_nothing(admin):
    assert all(can_open(admin, p) for p in ADMIN_PAGES)
    assert not can_open(None, "home") and not can_open(None, "admin_users") and can_open(None, "signin")


def test_deactivated_admin_loses_admin_pages(admin):
    assert not can_open(replace(admin, active=False), "admin_users")


def test_normal_user_cannot_call_admin_actions(store, admin, user):
    actions = [lambda: store.list_users(user), lambda: store.reset_password(user, admin.id),
               lambda: store.set_active(user, admin.id, False), lambda: store.delete_user(user, admin.id),
               lambda: store.create_user("x_user", "X", "Good-pass-1", actor=user),
               lambda: store.create_user("x_admin", "X", "Good-pass-1", role="admin"),
               lambda: store.set_exercise(user, "squat", False, "strict"),
               lambda: store.set_message(user, "squat", "hips_below_knees", "Sit deeper")]
    for act in actions:
        with pytest.raises(PermissionError):
            act()


def test_forged_admin_object_is_checked_against_the_database(store, user):
    """A user object edited in memory to say 'admin' is not trusted: the role is read again from the DB."""
    fake = replace(user, role="admin")
    with pytest.raises(PermissionError):
        store.list_users(fake)


def test_user_sees_only_own_history_admin_sees_numbers(store, admin, user):
    other = store.create_user("other", "Other", "Other-pass-1")
    store.save_set(user, SUMMARY)
    with pytest.raises(PermissionError):
        store.sets(other, user.id)
    assert len(store.sets(admin, user.id)) == 1 and len(store.sets(user, user.id)) == 1


def test_deactivated_user_cannot_sign_in_or_act(store, admin, user):
    store.set_active(admin, user.id, False)
    assert store.authenticate("ayed", USER_PW)[0] is None
    with pytest.raises(PermissionError):
        store.save_set(user, SUMMARY)


def test_admin_cannot_remove_themselves(store, admin):
    with pytest.raises(ValueError):
        store.set_active(admin, admin.id, False)
    with pytest.raises(ValueError):
        store.delete_own_account(admin, ADMIN_PW)            # the only admin


# ---------------------------------------------------------------- data stored

def test_only_numbers_stored_per_set(store, user):
    store.save_set(user, SUMMARY)
    with sqlite3.connect(store.path) as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(sets)")]
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert cols == ["id", "user_id", "exercise", "started_at", "reps", "clean_reps", "incomplete", "duration_s",
                    "tip_reps"]
    assert tables == {"users", "sets", "set_corrections", "exercise_settings", "message_overrides"}
    s = store.sets(user, user.id)[0]
    assert s["reps"] == 10 and s["corrections"] == {"hips_below_knees": 2, "feet_flat": 1}


def test_export_delete_history_and_delete_account(store, admin, user):
    store.save_set(user, SUMMARY)
    csv_text = store.export_csv(user)
    assert "ayed" in csv_text and "squat" in csv_text and "$2b$" not in csv_text
    store.delete_history(user)
    assert store.sets(user, user.id) == []
    store.delete_own_account(user, USER_PW)
    assert store.find_user("ayed") is None


def test_admin_message_edit_and_validation(store, admin):
    store.set_message(admin, "squat", "hips_below_knees", "Sit a bit deeper")
    assert fm.CORRECTIONS["squat"]["hips_below_knees"] == ("Sit a bit deeper", "advice")
    store.set_message(admin, "squat", "hips_below_knees", "Go lower")           # back to the default
    assert store.message_overrides() == {}
    for bad in ("", "x" * 70, "one two three four five six seven eight nine", "Baja más"):
        with pytest.raises(ValueError):
            store.set_message(admin, "squat", "hips_below_knees", bad)


def test_exercise_settings(store, admin):
    store.set_exercise(admin, "lunge", False, "gentle")
    assert store.exercise_settings()["lunge"] == {"enabled": False, "sensitivity": "gentle"}
    with pytest.raises(ValueError):
        store.set_exercise(admin, "lunge", True, "extreme")


def test_tip_reps_saved_exported_and_old_database_migrated(tmp_path):
    """Decision 35: tip_reps column; a database made before it gets the column (old sets: 0)."""
    import sqlite3 as sq
    path = tmp_path / "old.db"
    with sq.connect(path) as c:      # sets table as it was before decision 35
        c.execute("CREATE TABLE sets (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, exercise TEXT NOT NULL, "
                  "started_at TEXT NOT NULL, reps INTEGER NOT NULL, clean_reps INTEGER NOT NULL, "
                  "incomplete INTEGER NOT NULL, duration_s REAL NOT NULL)")
    s = Store(path)
    u = s.create_user("trainer", "Trainer", ADMIN_PW, role="admin")
    s.save_set(u, {**SUMMARY, "clean_reps": 9, "tip_reps": 2})
    row = s.sets(u, u.id)[0]
    assert row["tip_reps"] == 2 and row["clean_reps"] == 9
    lines = s.export_csv(u).splitlines()
    assert "with_tips" in lines[3] and lines[4].split(",")[3:6] == ["9", "2", "1"]
    fm.set_overrides({})


def test_temporary_password_has_no_look_alike_characters():
    """9 Dec 2026 (Ayed typed a one-time password wrong): no O/o/0 and no I/l/1, letters and digits only,
    12 characters, always accepted by the password policy."""
    from db import TEMP_LENGTH, check_password_policy, temporary_password
    seen = set()
    for _ in range(2000):
        p = temporary_password()
        assert len(p) == TEMP_LENGTH and p.isalnum()
        assert not set(p) & set("Oo0Il1"), p
        check_password_policy(p)
        seen.add(p)
    assert len(seen) == 2000                  # random, no repeats
