"""Local accounts and workout history (decisions 27-30). SQLite file on this device only
(outputs/posevo.db, git-ignored); nothing leaves the machine (decision 1).

Security rules enforced HERE, not only in the UI:
- Passwords are stored only as salted bcrypt hashes. No function returns a hash or a password; admins can
  never see a password. "Reset password" makes a one-time temporary password that must be changed at the
  next sign-in (must_change).
- Every admin action takes the acting user and raises PermissionError unless that user is an active admin.
- A user can only read and change their own data; an admin can read any user's workout numbers.
- 5 wrong passwords in a row lock the account for LOCK_MINUTES.
Stored per set (decision 29): user, exercise, time, reps, clean reps, incomplete count, corrections per error
type, duration. Never frames, images or video. Decision 35: clean rep = no correction (advice does not break
it); tip_reps = clean reps with advice only; reps - clean_reps = reps with a correction. Sets saved before
18 Nov 2026 counted only reps without any cue as clean (tip_reps 0 there).
"""
import csv
import io
import os
import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

import bcrypt

import feedback_messages as fm
from config import OUTPUT_DIR
from live_engine import SENSITIVITIES

DB_PATH = OUTPUT_DIR / "posevo.db"   # POSEVO_DB (environment) overrides it, e.g. for tests
ROLES = ("user", "admin")
EXPERIENCE = ("beginner", "intermediate", "advanced")
MAX_FAILED, LOCK_MINUTES = 5, 5
PASSWORD_MIN, PASSWORD_MAX = 8, 64        # bcrypt uses at most 72 bytes
USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,32}$")
MESSAGE_MAX_WORDS, MESSAGE_MAX_CHARS = 8, 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'admin')),
    active INTEGER NOT NULL DEFAULT 1,
    must_change INTEGER NOT NULL DEFAULT 0,
    experience TEXT NOT NULL DEFAULT 'beginner',
    voice_on INTEGER NOT NULL DEFAULT 1,
    failed_count INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT,
    created_at TEXT NOT NULL,
    last_active TEXT
);
CREATE TABLE IF NOT EXISTS sets (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    exercise TEXT NOT NULL,
    started_at TEXT NOT NULL,
    reps INTEGER NOT NULL,
    clean_reps INTEGER NOT NULL,
    incomplete INTEGER NOT NULL,
    duration_s REAL NOT NULL,
    tip_reps INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS set_corrections (
    set_id INTEGER NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
    criterion TEXT NOT NULL,
    count INTEGER NOT NULL,
    PRIMARY KEY (set_id, criterion)
);
CREATE TABLE IF NOT EXISTS exercise_settings (
    exercise TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL DEFAULT 1,
    sensitivity TEXT NOT NULL DEFAULT 'standard'
);
CREATE TABLE IF NOT EXISTS message_overrides (
    exercise TEXT NOT NULL,
    criterion TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (exercise, criterion)
);
"""


# Page access (the app router asks can_open() before drawing any page)
PUBLIC_PAGES = {"signin"}
USER_PAGES = {"home", "workout", "summary", "progress", "account", "change_password"}
ADMIN_PAGES = {"admin_users", "admin_settings", "admin_progress"}


def can_open(user, page):
    """True if this user may see this page. Signed out: sign-in only. A user who must change the password:
    only the change-password page. Admin pages: active admins only."""
    if page in PUBLIC_PAGES:
        return True
    if user is None or not user.active:
        return False
    if user.must_change:
        return page == "change_password"
    if page in ADMIN_PAGES:
        return user.is_admin
    return page in USER_PAGES


@dataclass(frozen=True)
class User:
    """What the app may know about a user: no password, no hash."""
    id: int
    username: str
    display_name: str
    role: str
    active: bool
    must_change: bool
    experience: str
    voice_on: bool
    created_at: str
    last_active: str = None

    @property
    def is_admin(self):
        return self.role == "admin" and self.active


USER_COLUMNS = "id, username, display_name, role, active, must_change, experience, voice_on, created_at, last_active"


def _user(row):
    if row is None:
        return None
    d = dict(row)
    return User(d["id"], d["username"], d["display_name"], d["role"], bool(d["active"]), bool(d["must_change"]),
                d["experience"], bool(d["voice_on"]), d["created_at"], d["last_active"])


def _now():
    return datetime.now().isoformat(timespec="seconds")


def hash_password(password):
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("ascii")


def check_password_policy(password, username=None):
    """Raises ValueError with a message for the user if the password is not acceptable."""
    if not isinstance(password, str) or len(password) < PASSWORD_MIN:
        raise ValueError(f"Use at least {PASSWORD_MIN} characters.")
    if len(password.encode("utf-8")) > PASSWORD_MAX:
        raise ValueError(f"Use at most {PASSWORD_MAX} characters.")
    if not (re.search(r"[A-Za-z]", password) and re.search(r"\d", password)):
        raise ValueError("Use letters and at least one number.")
    if username and password.lower() == username.lower():
        raise ValueError("The password cannot be the username.")


def password_strength(password):
    """'weak' / 'fair' / 'good' / 'strong' for the meter on the account screen."""
    score = sum([len(password) >= 8, len(password) >= 12, bool(re.search(r"[a-z]", password)) and
                 bool(re.search(r"[A-Z]", password)), bool(re.search(r"\d", password)),
                 bool(re.search(r"[^A-Za-z0-9]", password))])
    return ["weak", "weak", "fair", "good", "strong", "strong"][score]


# Characters for one-time passwords: no look-alikes (O/o/0, I/l/1), no symbols, so a user can copy it by hand
# from the admin's screen without mistakes (Ayed, 9 Dec 2026: he typed one wrong). 56 symbols ^ 12 = ~70 bits.
TEMP_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789"
TEMP_LENGTH = 12


def temporary_password():
    """One-time password for a new account or a reset: 12 characters from TEMP_ALPHABET, at least one
    letter and one digit (so it also passes the password policy)."""
    while True:
        p = "".join(secrets.choice(TEMP_ALPHABET) for _ in range(TEMP_LENGTH))
        if re.search(r"\d", p) and re.search(r"[A-Za-z]", p):
            return p


_DUMMY_HASH = hash_password("dummy-password-1")


class Store:
    def __init__(self, path=None):
        self.path = path or os.environ.get("POSEVO_DB") or DB_PATH
        with self._conn() as c:
            c.executescript(SCHEMA)
            cols = [r[1] for r in c.execute("PRAGMA table_info(sets)")]
            if "tip_reps" not in cols:      # database made before decision 35
                c.execute("ALTER TABLE sets ADD COLUMN tip_reps INTEGER NOT NULL DEFAULT 0")
            for ex in fm.CORRECTIONS:
                c.execute("INSERT OR IGNORE INTO exercise_settings (exercise) VALUES (?)", (ex,))
        self.apply_message_overrides()

    def _conn(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        return c

    def _run(self, sql, args=()):
        with self._conn() as c:
            return c.execute(sql, args)

    def _one(self, sql, args=()):
        with self._conn() as c:
            return c.execute(sql, args).fetchone()

    def _all(self, sql, args=()):
        with self._conn() as c:
            return c.execute(sql, args).fetchall()

    # ------------------------------------------------------------ permission helpers

    def _fresh(self, actor):
        """The actor as stored now (role / active may have changed since sign-in)."""
        if actor is None:
            raise PermissionError("Sign in first.")
        u = self.get_user(actor.id)
        if u is None or not u.active:
            raise PermissionError("This account is not active.")
        return u

    def require_admin(self, actor):
        u = self._fresh(actor)
        if not u.is_admin:
            raise PermissionError("Admins only.")
        return u

    def _self_or_admin(self, actor, user_id):
        u = self._fresh(actor)
        if u.id != user_id and not u.is_admin:
            raise PermissionError("You can only see your own data.")
        return u

    # ------------------------------------------------------------ users

    def has_admin(self):
        return self._one("SELECT 1 FROM users WHERE role = 'admin' AND active = 1") is not None

    def get_user(self, user_id):
        return _user(self._one(f"SELECT {USER_COLUMNS} FROM users WHERE id = ?", (user_id,)))

    def find_user(self, username):
        return _user(self._one(f"SELECT {USER_COLUMNS} FROM users WHERE username = ?", (username.strip().lower(),)))

    def create_user(self, username, display_name, password, role="user", actor=None, must_change=False):
        """Sign-up (actor None, role 'user'), admin 'Add user' (actor = admin), or the very first admin
        when there is no admin yet (first start)."""
        username = username.strip().lower()
        if role not in ROLES:
            raise ValueError("Unknown role.")
        if actor is not None or role == "admin":
            if not (role == "admin" and actor is None and not self.has_admin()):
                self.require_admin(actor)
        if not USERNAME_RE.match(username):
            raise ValueError("Username: 3-32 characters, lower-case letters, numbers, . _ -")
        display_name = display_name.strip() or username
        if len(display_name) > 40:
            raise ValueError("Display name: at most 40 characters.")
        check_password_policy(password, username)
        try:
            cur = self._run("INSERT INTO users (username, display_name, password_hash, role, must_change, created_at)"
                            " VALUES (?, ?, ?, ?, ?, ?)",
                            (username, display_name, hash_password(password), role, int(must_change), _now()))
        except sqlite3.IntegrityError:
            raise ValueError("This username is taken.") from None
        return self.get_user(cur.lastrowid)

    def authenticate(self, username, password):
        """(User, None) on success, else (None, message). The message does not say whether the username
        exists. Inactive and locked accounts cannot sign in."""
        row = self._one("SELECT id, password_hash, active, failed_count, locked_until FROM users WHERE username = ?",
                        ((username or "").strip().lower(),))
        stored = row["password_hash"] if row else _DUMMY_HASH          # same work whether or not the user exists
        ok = bcrypt.checkpw((password or "").encode("utf-8")[:72], stored.encode("ascii"))
        if row is None:
            return None, "Wrong username or password."
        if row["locked_until"] and datetime.fromisoformat(row["locked_until"]) > datetime.now():
            return None, f"Too many attempts. Try again in {LOCK_MINUTES} minutes."
        if not ok:
            failed = row["failed_count"] + 1
            locked = (datetime.now() + timedelta(minutes=LOCK_MINUTES)).isoformat(timespec="seconds") \
                if failed >= MAX_FAILED else None
            self._run("UPDATE users SET failed_count = ?, locked_until = ? WHERE id = ?",
                      (0 if locked else failed, locked, row["id"]))
            return None, "Wrong username or password."
        if not row["active"]:
            return None, "This account is deactivated. Ask your trainer."
        self._run("UPDATE users SET failed_count = 0, locked_until = NULL, last_active = ? WHERE id = ?",
                  (_now(), row["id"]))
        return self.get_user(row["id"]), None

    def _verify(self, user_id, password):
        row = self._one("SELECT password_hash FROM users WHERE id = ?", (user_id,))
        return row is not None and bcrypt.checkpw((password or "").encode("utf-8")[:72],
                                                  row["password_hash"].encode("ascii"))

    def change_password(self, actor, current, new):
        u = self._fresh(actor)
        if not self._verify(u.id, current):
            raise ValueError("The current password is wrong.")
        if current == new:
            raise ValueError("Choose a new password, not the same one.")
        check_password_policy(new, u.username)
        self._run("UPDATE users SET password_hash = ?, must_change = 0 WHERE id = ?", (hash_password(new), u.id))
        return self.get_user(u.id)

    def reset_password(self, actor, user_id):
        """Admin: returns a one-time temporary password (shown once); the user must change it at sign-in."""
        self.require_admin(actor)
        if self.get_user(user_id) is None:
            raise ValueError("No such user.")
        temp = temporary_password()
        self._run("UPDATE users SET password_hash = ?, must_change = 1, failed_count = 0, locked_until = NULL "
                  "WHERE id = ?", (hash_password(temp), user_id))
        return temp

    def update_profile(self, actor, display_name, username, experience, voice_on):
        u = self._fresh(actor)
        username = username.strip().lower()
        if not USERNAME_RE.match(username):
            raise ValueError("Username: 3-32 characters, lower-case letters, numbers, . _ -")
        if experience not in EXPERIENCE:
            raise ValueError("Unknown experience level.")
        display_name = display_name.strip() or username
        if len(display_name) > 40:
            raise ValueError("Display name: at most 40 characters.")
        try:
            self._run("UPDATE users SET display_name = ?, username = ?, experience = ?, voice_on = ? WHERE id = ?",
                      (display_name, username, experience, int(bool(voice_on)), u.id))
        except sqlite3.IntegrityError:
            raise ValueError("This username is taken.") from None
        return self.get_user(u.id)

    def _other_admins(self, user_id):
        return self._one("SELECT COUNT(*) n FROM users WHERE role = 'admin' AND active = 1 AND id != ?",
                         (user_id,))["n"]

    def set_active(self, actor, user_id, active):
        admin = self.require_admin(actor)
        if user_id == admin.id:
            raise ValueError("You cannot deactivate your own account.")
        self._run("UPDATE users SET active = ? WHERE id = ?", (int(bool(active)), user_id))

    def delete_user(self, actor, user_id):
        admin = self.require_admin(actor)
        if user_id == admin.id:
            raise ValueError("You cannot delete your own account here.")
        self._run("DELETE FROM users WHERE id = ?", (user_id,))

    def delete_own_account(self, actor, password):
        u = self._fresh(actor)
        if not self._verify(u.id, password):
            raise ValueError("The password is wrong.")
        if u.role == "admin" and not self._other_admins(u.id):
            raise ValueError("You are the only admin. Make another admin first.")
        self._run("DELETE FROM users WHERE id = ?", (u.id,))

    def list_users(self, actor):
        """Admin: every user with workout numbers (sessions, clean rate, last active). No passwords."""
        self.require_admin(actor)
        rows = self._all(f"""SELECT {', '.join('u.' + c.strip() for c in USER_COLUMNS.split(','))},
                                COUNT(s.id) sessions, SUM(s.reps) reps, SUM(s.clean_reps) clean
                             FROM users u LEFT JOIN sets s ON s.user_id = u.id
                             GROUP BY u.id ORDER BY u.role DESC, u.username""")
        out = []
        for r in rows:
            d = dict(r)
            out.append({"user": _user(r), "sessions": d["sessions"],
                        "clean_rate": (d["clean"] / d["reps"]) if d["reps"] else None})
        return out

    # ------------------------------------------------------------ workout history

    def save_set(self, actor, summary, started_at=None):
        u = self._fresh(actor)
        if summary["exercise"] not in fm.CORRECTIONS:
            raise ValueError("Unknown exercise.")
        with self._conn() as c:
            cur = c.execute("INSERT INTO sets (user_id, exercise, started_at, reps, clean_reps, incomplete, duration_s,"
                            " tip_reps) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (u.id, summary["exercise"], started_at or _now(), int(summary["reps"]),
                             int(summary["clean_reps"]), int(summary["incomplete"]), float(summary["duration_s"]),
                             int(summary.get("tip_reps", 0))))
            for crit, n in summary["corrections"].items():
                if crit in fm.CORRECTIONS[summary["exercise"]]:
                    c.execute("INSERT INTO set_corrections (set_id, criterion, count) VALUES (?, ?, ?)",
                              (cur.lastrowid, crit, int(n)))
            c.execute("UPDATE users SET last_active = ? WHERE id = ?", (_now(), u.id))
        return cur.lastrowid

    def sets(self, actor, user_id, exercise=None):
        """Sets of one user, newest first, each with its corrections {criterion: count}."""
        self._self_or_admin(actor, user_id)
        q = "SELECT * FROM sets WHERE user_id = ?" + (" AND exercise = ?" if exercise else "") + \
            " ORDER BY started_at DESC, id DESC"
        rows = [dict(r) for r in self._all(q, (user_id, exercise) if exercise else (user_id,))]
        if rows:
            ids = [r["id"] for r in rows]
            corr = self._all(f"SELECT * FROM set_corrections WHERE set_id IN ({','.join('?' * len(ids))})", ids)
            by_set = {}
            for c in corr:
                by_set.setdefault(c["set_id"], {})[c["criterion"]] = c["count"]
            for r in rows:
                r["corrections"] = by_set.get(r["id"], {})
        return rows

    def delete_history(self, actor):
        u = self._fresh(actor)
        self._run("DELETE FROM sets WHERE user_id = ?", (u.id,))

    def export_csv(self, actor):
        """The signed-in user's own data as CSV text (one row per set, one column per error type)."""
        u = self._fresh(actor)
        rows = self.sets(u, u.id)
        crits = [f"{ex}:{c}" for ex, items in fm.CORRECTIONS.items() for c in items]
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["username", "display_name", "experience"])
        w.writerow([u.username, u.display_name, u.experience])
        w.writerow([])
        w.writerow(["started_at", "exercise", "reps", "clean_reps", "with_tips", "with_corrections", "incomplete",
                    "duration_s"] + crits)
        for r in reversed(rows):
            w.writerow([r["started_at"], r["exercise"], r["reps"], r["clean_reps"], r["tip_reps"],
                        r["reps"] - r["clean_reps"], r["incomplete"], r["duration_s"]]
                       + [r["corrections"].get(k.split(":")[1], "") if k.startswith(r["exercise"] + ":") else ""
                          for k in crits])
        return buf.getvalue()

    # ------------------------------------------------------------ admin settings

    def exercise_settings(self):
        return {r["exercise"]: {"enabled": bool(r["enabled"]), "sensitivity": r["sensitivity"]}
                for r in self._all("SELECT * FROM exercise_settings")}

    def set_exercise(self, actor, exercise, enabled, sensitivity):
        self.require_admin(actor)
        if exercise not in fm.CORRECTIONS or sensitivity not in SENSITIVITIES:
            raise ValueError("Unknown exercise or sensitivity.")
        self._run("UPDATE exercise_settings SET enabled = ?, sensitivity = ? WHERE exercise = ?",
                  (int(bool(enabled)), sensitivity, exercise))

    def message_overrides(self):
        return {(r["exercise"], r["criterion"]): r["text"] for r in self._all("SELECT * FROM message_overrides")}

    def set_message(self, actor, exercise, criterion, text):
        """Admin edits a feedback message. The default text in feedback_messages.py is used again when the
        edited text equals it (the override is removed)."""
        self.require_admin(actor)
        if exercise not in fm.DEFAULT_CORRECTIONS or criterion not in fm.DEFAULT_CORRECTIONS[exercise]:
            raise ValueError("Unknown message.")
        text = " ".join(text.split())
        if not text or len(text) > MESSAGE_MAX_CHARS or len(text.split()) > MESSAGE_MAX_WORDS or not text.isascii():
            raise ValueError(f"Messages must be English, 1-{MESSAGE_MAX_WORDS} words, at most {MESSAGE_MAX_CHARS} "
                             "characters.")
        if text == fm.DEFAULT_CORRECTIONS[exercise][criterion][0]:
            self._run("DELETE FROM message_overrides WHERE exercise = ? AND criterion = ?", (exercise, criterion))
        else:
            self._run("INSERT OR REPLACE INTO message_overrides (exercise, criterion, text) VALUES (?, ?, ?)",
                      (exercise, criterion, text))
        self.apply_message_overrides()

    def apply_message_overrides(self):
        fm.set_overrides(self.message_overrides())
