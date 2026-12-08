"""Account screens (UI_SPEC 1, 6, 7): sign in / create account, forced password change, my progress, my account.
All rules (hashing, policy, permissions) are in db.py; this file only draws forms and shows messages."""
from collections import Counter
from datetime import datetime

import streamlit as st

import feedback_messages as fm
from db import EXPERIENCE, password_strength
from ui_common import COLOURS, EXERCISE_ORDER, esc, go, sign_out, stat, store
from ui_motion import hero_title, marquee, signin_stage


def _signed_in(user):
    st.session_state.user_id = user.id
    st.session_state.page = "admin_users" if user.is_admin else "home"
    st.rerun()


# ---------------------------------------------------------------- 1. sign in

def page_signin():
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.markdown(
            '<div class="pv-logo">POSEVO</div>' + hero_title(["Fix your form", "while you move."]) +
            '<div class="pv-muted" style="font-size:17px;max-width:560px;animation:fu .6s .3s cubic-bezier(.2,.8,.2,1) '
            'backwards">Your webcam watches your joints and corrects '
            'your posture in real time, with voice and colour cues, for five exercises.</div>' + signin_stage() +
            '<div style="display:flex;gap:14px;margin-top:18px;flex-wrap:wrap">'
            '<div class="pv-card" style="flex:1;min-width:180px"><h4>Runs on this device</h4>Video is processed '
            'locally and never saved or sent.</div>'
            '<div class="pv-card" style="flex:1;min-width:180px"><h4>Voice cues</h4>Short spoken corrections during '
            'every rep.</div>'
            '<div class="pv-card" style="flex:1;min-width:180px"><h4>Rep counter</h4>Counts full reps and flags '
            'incomplete ones.</div></div>', unsafe_allow_html=True)
    with right:
        s = store()
        if not s.has_admin():
            _first_admin_form()
            return
        st.markdown('<div class="pv-title" style="font-size:44px;margin-top:40px">Sign in</div>'
                    '<div class="pv-muted" style="margin-bottom:12px">Use the account your trainer created, or make '
                    'a new one.</div>', unsafe_allow_html=True)
        with st.form("signin"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary"):
                user, error = s.authenticate(username, password)
                if user:
                    _signed_in(user)
                st.error(error)
        with st.expander("Create account"):
            with st.form("signup"):
                name = st.text_input("Display name")
                username = st.text_input("Username", key="su-user")
                pw = st.text_input("Password", type="password", key="su-pw")
                pw2 = st.text_input("Confirm password", type="password", key="su-pw2")
                if st.form_submit_button("Create account", type="primary"):
                    if pw != pw2:
                        st.error("The two passwords are different.")
                    else:
                        try:
                            user = s.create_user(username, name, pw)        # role 'user' only
                            _signed_in(s.authenticate(user.username, pw)[0])
                        except ValueError as e:
                            st.error(str(e))
        st.markdown('<div class="pv-note">Only your workout numbers (reps, corrections, dates) are stored on this '
                    'device. Passwords are stored hashed. No images or video are ever saved.</div>',
                    unsafe_allow_html=True)
    st.markdown(marquee([fm.EXERCISE_NAMES[e] for e in EXERCISE_ORDER]), unsafe_allow_html=True)


def _first_admin_form():
    """First start only: no admin exists yet, so the first account made here is the admin (trainer)."""
    st.markdown('<div class="pv-title" style="font-size:44px;margin-top:40px">First start</div>'
                '<div class="pv-muted" style="margin-bottom:12px">Create the trainer (admin) account for this device.'
                '</div>', unsafe_allow_html=True)
    with st.form("first-admin"):
        name = st.text_input("Display name", value="Trainer")
        username = st.text_input("Username", value="admin")
        pw = st.text_input("Password", type="password")
        pw2 = st.text_input("Confirm password", type="password")
        if st.form_submit_button("Create admin account", type="primary"):
            if pw != pw2:
                st.error("The two passwords are different.")
            else:
                try:
                    user = store().create_user(username, name, pw, role="admin")
                    _signed_in(store().authenticate(user.username, pw)[0])
                except ValueError as e:
                    st.error(str(e))


# ---------------------------------------------------------------- forced password change

def password_form(user, key, forced=False, border=True):
    # clear_on_submit: the three password fields are emptied after every submit. Without it the typed passwords
    # stayed in the page (input value) after "Password updated" (found by tests/test_e2e_ui.py, 9 Dec 2026).
    with st.form(key, border=border, clear_on_submit=True):
        current = st.text_input("Temporary password" if forced else "Current password", type="password")
        new = st.text_input("New password", type="password")
        confirm = st.text_input("Confirm new password", type="password")
        if st.form_submit_button("Update password", type="primary"):
            if new != confirm:
                st.error("The two new passwords are different.")
            else:
                try:
                    store().change_password(user, current, new)
                    st.session_state.flash = f"Password updated (strength: {password_strength(new)})."
                    go("home" if not user.is_admin else "admin_users") if forced else st.rerun()
                except ValueError as e:
                    st.error(str(e))
    st.caption("At least 8 characters, letters and at least one number. Longer is stronger.")


def page_change_password(user):
    c = st.columns([1, 1.2, 1])[1]
    with c:
        st.markdown('<div class="pv-logo">POSEVO</div><div class="pv-title" style="font-size:44px">New password'
                    '</div><div class="pv-muted" style="margin-bottom:12px">Your password was reset. Choose a new '
                    'one to continue.</div>', unsafe_allow_html=True)
        password_form(user, "forced-pw", forced=True)
        if st.button("Sign out"):
            sign_out()
            st.rerun()


# ---------------------------------------------------------------- 6. progress

def progress_view(actor, target):
    """My progress (actor == target) or an admin viewing a user (numbers only)."""
    names = {"all": "All", **fm.EXERCISE_NAMES}
    choice = st.radio("Exercise", list(names), format_func=names.get, horizontal=True, label_visibility="collapsed",
                      key=f"prog-ex-{target.id}")
    sets = store().sets(actor, target.id, None if choice == "all" else choice)
    if not sets:
        st.markdown('<div class="pv-card"><h4>No sessions yet</h4>Finish a set and it shows up here.</div>',
                    unsafe_allow_html=True)
        return
    last = list(reversed(sets[:8]))
    bars = ""
    for i, s in enumerate(last):
        pct = round(100 * s["clean_reps"] / s["reps"]) if s["reps"] else 0
        colour = COLOURS["good"] if i == len(last) - 1 else "#3A404B"
        day = datetime.fromisoformat(s["started_at"]).strftime("%-d %b")
        bars += (f'<div class="c"><b style="color:#F2F4F7">{pct}%</b><div class="b" style="height:{max(4, pct * 1.8)}px;'
                 f'background:{colour};animation-delay:{i * 0.07:.2f}s"></div>{day}</div>')
    reps = sum(s["reps"] for s in sets)
    clean = round(100 * sum(s["clean_reps"] for s in sets) / reps) if reps else 0
    corr = Counter()
    for s in sets:
        for crit, n in s["corrections"].items():
            corr[(s["exercise"], crit)] += n
    top = fm.CORRECTIONS[corr.most_common(1)[0][0][0]][corr.most_common(1)[0][0][1]][0] \
        if corr and corr.most_common(1)[0][1] > 0 else "—"
    left, right = st.columns([2, 1], gap="large")
    left.markdown(f'<div class="pv-card"><h4>Clean reps per session · last {len(last)} sessions</h4>'
                  f'<div class="pv-cols">{bars}</div></div>', unsafe_allow_html=True)
    with right:
        stat(st, "Total reps", reps)
        stat(st, "Clean rate", f"{clean}%", delay=0.08)
        stat(st, "Top cue", top, small=True, delay=0.16)
    rows = ""
    for s in sets[:20]:
        main = max(s["corrections"], key=s["corrections"].get) if any(s["corrections"].values()) else None
        rows += (f'<tr><td>{datetime.fromisoformat(s["started_at"]).strftime("%-d %b %H:%M")}</td>'
                 f'<td>{esc(fm.EXERCISE_NAMES[s["exercise"]])}</td><td>{s["reps"]}</td>'
                 f'<td>{round(100 * s["clean_reps"] / s["reps"]) if s["reps"] else 0}%</td>'
                 f'<td>{esc(fm.CORRECTIONS[s["exercise"]][main][0]) if main else "—"}</td></tr>')
    st.markdown(f'<div class="pv-card"><h4>Recent sessions</h4><table class="pv-table"><tr><th>Date</th>'
                f'<th>Exercise</th><th>Reps</th><th>Clean</th><th>Main cue</th></tr>{rows}</table></div>',
                unsafe_allow_html=True)


def page_progress(user):
    st.markdown('<div class="pv-title">My progress</div>', unsafe_allow_html=True)
    progress_view(user, user)


# ---------------------------------------------------------------- 7. account

def page_account(user):
    initials = "".join(w[0] for w in user.display_name.split()[:2]).upper() or "?"
    since = datetime.fromisoformat(user.created_at).strftime("%b %Y")
    st.markdown(f'<div style="display:flex;gap:18px;align-items:center;margin:10px 0 18px">'
                f'<div style="width:64px;height:64px;border-radius:50%;background:#C8F542;color:#0B0D10;'
                f'font-family:Barlow Condensed;font-weight:800;font-size:28px;display:flex;align-items:center;'
                f'justify-content:center">{esc(initials)}</div><div><div class="pv-title" style="margin:0">My account'
                f'</div><div class="pv-muted">Member since {since} · {esc(user.role)}</div></div></div>',
                unsafe_allow_html=True)
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))
    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(key="card-profile"):
        st.markdown('<div class="pv-h4" role="heading" aria-level="4">Profile</div>', unsafe_allow_html=True)
        with st.form("profile", border=False):
            name = st.text_input("Display name", value=user.display_name)
            username = st.text_input("Username", value=user.username)
            level = st.radio("Experience level", EXPERIENCE, index=EXPERIENCE.index(user.experience),
                             format_func=str.capitalize, horizontal=True)
            voice = st.radio("Voice cues", ["On", "Off (on-screen only)"], index=0 if user.voice_on else 1,
                             horizontal=True)
            if st.form_submit_button("Save profile", type="primary"):
                try:
                    store().update_profile(user, name, username, level, voice == "On")
                    st.session_state.flash = "Profile saved."
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
    with c2, st.container(key="card-password"):
        st.markdown('<div class="pv-h4" role="heading" aria-level="4">Change password</div>', unsafe_allow_html=True)
        password_form(user, "change-pw", border=False)
    with st.container(key="card-data"):
        st.markdown('<div class="pv-h4" role="heading" aria-level="4">My data</div><div style="margin-bottom:6px">Posevo stores only your workout '
                    'numbers (reps, corrections, dates) on this device. You can download them or delete them at any '
                    'time.</div>', unsafe_allow_html=True)
        _data_actions(user)


def _data_actions(user):
    """Download / delete buttons, grouped on the left."""
    row = st.container(horizontal=True, gap="small")
    row.download_button("Download my data (CSV)", store().export_csv(user), file_name=f"posevo_{user.username}.csv",
                       mime="text/csv")
    with row.popover("Delete workout history"):
        st.write("This deletes all your saved sets. It cannot be undone.")
        if st.button("Yes, delete my history", key="del-hist"):
            store().delete_history(user)
            st.session_state.flash = "Workout history deleted."
            st.rerun()
    with row.popover("Delete my account"):
        st.write("This deletes your account and all your sets. Enter your password to confirm.")
        pw = st.text_input("Password", type="password", key="del-acc-pw")
        if st.button("Delete my account", key="del-acc"):
            try:
                store().delete_own_account(user, pw)
                sign_out()
                st.rerun()
            except ValueError as e:
                st.error(str(e))
