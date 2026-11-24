"""Admin screens (UI_SPEC 8, 9; decision 30): users (add, activate/deactivate, delete, reset password, view
progress) and settings (exercises on/off, sensitivity, feedback text). Admins never see a password: a reset
shows the new ONE-TIME temporary password once, and the user must change it at the next sign-in.
db.py checks the admin role again on every action (the router check alone is not trusted)."""
from datetime import datetime

import streamlit as st

import audio
import feedback_messages as fm
from db import ROLES, temporary_password
from exercise_config import EXERCISES
from live_engine import SENSITIVITIES
from ui_account import progress_view
from ui_common import COLOURS, EXERCISE_ORDER, esc, go, store

NOTE = ('<div class="pv-note">Admins never see passwords. Passwords are stored only as salted hashes, which cannot be '
        'turned back into the password. "Reset password" creates a one-time temporary password that the user must '
        'change at their next sign-in. Admins see workout numbers only; there is no video to view, because none is '
        'ever stored.</div>')


def _show_temp(username, temp):
    st.session_state.temp_pw = (username, temp)


def page_admin_users(admin):
    s = store()
    st.markdown('<div class="pv-title">Users</div><div class="pv-muted">Accounts on this device</div>',
                unsafe_allow_html=True)
    if "temp_pw" in st.session_state:
        username, temp = st.session_state.pop("temp_pw")
        st.success(f"One-time password for @{username}: **{temp}**  \nGive it to the user now; it is shown only once "
                   "and must be changed at the next sign-in.")
    if st.session_state.get("flash"):
        st.info(st.session_state.pop("flash"))
    top = st.columns([3, 1])
    query = top[0].text_input("Search users", placeholder="Search users", label_visibility="collapsed")
    with top[1].popover("+ Add user", use_container_width=True):
        with st.form("add-user"):
            name = st.text_input("Display name")
            username = st.text_input("Username")
            role = st.radio("Role", ROLES, format_func=str.capitalize, horizontal=True)
            if st.form_submit_button("Add user", type="primary"):
                temp = temporary_password()
                try:
                    s.create_user(username, name, temp, role=role, actor=admin, must_change=True)
                    _show_temp(username.strip().lower(), temp)
                    st.rerun()
                except (ValueError, PermissionError) as e:
                    st.error(str(e))
    users = [r for r in s.list_users(admin)
             if not query or query.lower() in (r["user"].username + " " + r["user"].display_name).lower()]
    widths = [2.4, 0.9, 0.9, 0.9, 1.1, 1.0, 1.2]
    head = st.columns(widths)
    for col, h in zip(head, ["User", "Role", "Sessions", "Clean rate", "Last active", "Status", "Actions"]):
        col.markdown(f'<div class="pv-muted" style="font-size:12px;font-weight:700;text-transform:uppercase;'
                     f'letter-spacing:1px">{h}</div>', unsafe_allow_html=True)
    for r in users:
        u = r["user"]
        c = st.columns(widths, vertical_alignment="center")
        c[0].markdown(f'<b>{esc(u.display_name)}</b><br><span class="pv-muted">@{esc(u.username)}</span>',
                      unsafe_allow_html=True)
        c[1].write(u.role.capitalize())
        c[2].markdown(str(r["sessions"]))
        c[3].write(f"{round(100 * r['clean_rate'])}%" if r["clean_rate"] is not None else "—")
        c[4].write(datetime.fromisoformat(u.last_active).strftime("%-d %b") if u.last_active else "—")
        colour = COLOURS["ok"] if u.active else COLOURS["muted"]
        c[5].markdown(f'<b style="color:{colour}">{"● Active" if u.active else "○ Inactive"}</b>',
                      unsafe_allow_html=True)
        # one "Manage" menu per user instead of four buttons squeezed into one column (their labels were cut off)
        with c[6].popover("Manage", key=f"manage-{u.id}", width="stretch"):
            st.markdown(f'<div class="pv-muted" style="margin-bottom:4px">@{esc(u.username)}</div>',
                        unsafe_allow_html=True)
            if st.button("Progress", key=f"prog-{u.id}", width="stretch", icon=":material/insights:"):
                go("admin_progress", view_user=u.id)
            if st.button("Reset password", key=f"reset-{u.id}", width="stretch", icon=":material/key:"):
                _show_temp(u.username, s.reset_password(admin, u.id))
                st.rerun()
            if u.id != admin.id:
                if st.button("Deactivate" if u.active else "Activate", key=f"act-{u.id}", width="stretch",
                             icon=":material/block:" if u.active else ":material/check_circle:"):
                    s.set_active(admin, u.id, not u.active)
                    st.rerun()
                if st.session_state.get("confirm_delete") != u.id:
                    if st.button("Delete…", key=f"ask-del-{u.id}", width="stretch", icon=":material/delete:"):
                        st.session_state.confirm_delete = u.id
                        st.rerun()
                else:
                    st.markdown(f'<div style="color:{COLOURS["warning"]};font-size:14px">Delete @{esc(u.username)} '
                                'and all their sets? This cannot be undone.</div>', unsafe_allow_html=True)
                    if st.button("Yes, delete", key=f"del-{u.id}", type="primary", width="stretch"):
                        st.session_state.pop("confirm_delete", None)
                        s.delete_user(admin, u.id)
                        st.session_state.flash = f"@{u.username} deleted."
                        st.rerun()
                    if st.button("Cancel", key=f"cancel-del-{u.id}", width="stretch"):
                        st.session_state.pop("confirm_delete", None)
                        st.rerun()
    st.markdown(NOTE, unsafe_allow_html=True)


def page_admin_progress(admin):
    target = store().get_user(st.session_state.get("view_user"))
    if target is None:
        go("admin_users")
    if st.button("← Back to users"):
        go("admin_users")
    st.markdown(f'<div class="pv-title">{esc(target.display_name)}</div><div class="pv-muted" '
                f'style="margin:-10px 0 14px">@{esc(target.username)} · workout numbers only</div>',
                unsafe_allow_html=True)
    progress_view(admin, target)


def page_admin_settings(admin):
    s = store()
    st.markdown('<div class="pv-title">Settings</div><div class="pv-muted" style="margin:-10px 0 14px">Exercises, '
                'sensitivity and feedback messages</div>', unsafe_allow_html=True)
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))
    settings = s.exercise_settings()
    with st.form("admin-settings"):
        st.markdown('<div class="pv-card"><h4>Exercises and sensitivity</h4>Sensitivity moves each threshold inside its '
                    'calibrated confidence range. Gentle gives fewer alerts (good for beginners); Strict flags '
                    'smaller deviations.</div>', unsafe_allow_html=True)
        new_ex = {}
        for ex in EXERCISE_ORDER:
            c = st.columns([2, 1, 3], vertical_alignment="center")
            view = "Front view" if EXERCISES[ex]["view"] == "front" else "Side view"
            c[0].markdown(f'<b>{esc(fm.EXERCISE_NAMES[ex])}</b><br><span class="pv-muted">{view} · '
                          f'{len(fm.CORRECTIONS[ex])} checks</span>', unsafe_allow_html=True)
            on = c[1].toggle("On", value=settings[ex]["enabled"], key=f"on-{ex}")
            level = c[2].radio("Sensitivity", SENSITIVITIES, index=SENSITIVITIES.index(settings[ex]["sensitivity"]),
                               format_func=str.capitalize, horizontal=True, key=f"sens-{ex}",
                               label_visibility="collapsed")
            new_ex[ex] = (on, level)
        st.markdown('<div class="pv-card" style="margin-top:18px"><h4>Feedback messages</h4>Shown on screen and '
                    'spoken aloud. Keep them short: under 6 words works best during a rep.</div>',
                    unsafe_allow_html=True)
        new_msg = {}
        for ex in EXERCISE_ORDER:
            st.markdown(f'**{esc(fm.EXERCISE_NAMES[ex])}**')
            for crit, (text, sev) in fm.CORRECTIONS[ex].items():
                c = st.columns([2, 4, 1], vertical_alignment="center")
                c[0].markdown(f'<span class="pv-muted">{esc(fm.CHECK_LABELS[ex][crit])}</span>', unsafe_allow_html=True)
                new_msg[(ex, crit)] = c[1].text_input(f"Message for {crit}", value=text, key=f"msg-{ex}-{crit}",
                                                      label_visibility="collapsed")
                c[2].markdown(f'<b style="color:{COLOURS[sev]}">{fm.SEVERITY_LABELS[sev]}</b>', unsafe_allow_html=True)
        saved = st.form_submit_button("Save changes", type="primary")
    if saved:
        errors, changed = [], []
        for ex, (on, level) in new_ex.items():
            if (on, level) != (settings[ex]["enabled"], settings[ex]["sensitivity"]):
                s.set_exercise(admin, ex, on, level)
        for (ex, crit), text in new_msg.items():
            if " ".join(text.split()) != fm.CORRECTIONS[ex][crit][0]:
                try:
                    s.set_message(admin, ex, crit, text)
                    changed.append(fm.CORRECTIONS[ex][crit][0])
                except ValueError as e:
                    errors.append(f"{fm.EXERCISE_NAMES[ex]} / {fm.CHECK_LABELS[ex][crit]}: {e}")
        if changed:
            with st.spinner("Preparing the new voice cues..."):
                for text in changed:
                    audio.render(text)        # new text -> new clip (name = hash of the text, decision 32)
        for e in errors:
            st.error(e)
        if not errors:
            st.session_state.flash = "Changes saved."
            st.rerun()
