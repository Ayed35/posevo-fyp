"""Shared parts of the Streamlit screens: style (UI_SPEC visual system), the database handle, the signed-in
user, page navigation and the top bar. No feedback text here (feedback_messages.py)."""
import html
import os

import streamlit as st

from db import Store
from ui_motion import MOTION_CSS, count_up

EXERCISE_ORDER = ["squat", "push_up", "lunge", "deadlift", "shoulder"]
HOME_CHECKS = {"squat": "Depth, heels, trunk lean, hip path", "push_up": "Body line, depth, lockout",
               "lunge": "Front knee, back knee, chest", "deadlift": "Hip rise, trunk flexion, lockout",
               "shoulder": "Lockout, depth, arm symmetry"}
COLOURS = {"good": "#C8F542", "advice": "#FFC23D", "warning": "#FF7A2F", "ok": "#C8F542", "muted": "#8A93A0",
           "unchecked": "#8A93A0"}   # counted rep whose evaluation failed (logged)

CSS = """
<style>
@font-face{font-family:'Barlow Condensed';font-weight:800;src:url('app/static/fonts/BarlowCondensed-ExtraBold.ttf')}
@font-face{font-family:'Barlow Condensed';font-weight:700;src:url('app/static/fonts/BarlowCondensed-Bold.ttf')}
@font-face{font-family:'Inter';font-weight:100 900;src:url('app/static/fonts/Inter-Variable.ttf')}
html,body,[class*="css"],.stApp,button,input,textarea,select{font-family:Inter,system-ui,sans-serif}
.stApp{background:#0B0D10}
header[data-testid="stHeader"]{background:transparent}
#MainMenu,footer,[data-testid="stAppDeployButton"],[data-testid="stMainMenu"],[data-testid="stDecoration"]{display:none!important}
.block-container{padding-top:1.4rem;max-width:1400px}
.pv-logo{font-family:'Barlow Condensed';font-weight:800;font-size:30px;letter-spacing:2px;color:#C8F542;line-height:50px}
.pv-logo small{font-family:Inter;font-size:12px;letter-spacing:1.5px;color:#A7AFBA;margin-left:8px}
.pv-hero{font-family:'Barlow Condensed';font-weight:800;font-size:72px;line-height:.95;text-transform:uppercase;margin:18px 0}
.pv-title{font-family:'Barlow Condensed';font-weight:800;font-size:56px;line-height:1;text-transform:uppercase;margin:4px 0 18px}
.pv-muted{color:#A7AFBA;font-size:15px}
.pv-card{background:#14171C;border:1px solid #22262E;border-radius:16px;padding:20px;margin-bottom:14px;
  animation:fu .5s cubic-bezier(.2,.8,.2,1) backwards;transition:border-color .25s,transform .25s}
.pv-card:hover{border-color:#3A404B;transform:translateY(-2px)}
.pv-card.still,.pv-stat.still{animation:none}
.pv-card.still:hover{transform:none}
.pv-card h4{font-family:Inter,system-ui,sans-serif;font-size:12px;font-weight:700;color:#A7AFBA;text-transform:uppercase;letter-spacing:1px;margin:0 0 12px}
.pv-ex{background:#14171C;border:1px solid #22262E;border-radius:20px;padding:22px;min-height:352px;
  transition:transform .25s,box-shadow .25s,border-color .25s;animation:fu .6s cubic-bezier(.2,.8,.2,1) backwards}
.pv-ex:hover{transform:translateY(-6px);box-shadow:0 18px 40px -12px rgba(200,245,66,.4);border-color:#C8F542}
.pv-ex .name{font-family:'Barlow Condensed';font-weight:800;font-size:34px;text-transform:uppercase;line-height:1}
.pv-tag{display:inline-block;margin-top:12px;border:1px solid #2E333C;border-radius:999px;padding:4px 10px;font-size:12px;color:#A7AFBA}
.pv-row{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:10px 12px;border-radius:10px;background:#0E1116;margin-bottom:8px;font-size:15px}
.pv-row b{font-size:13px;white-space:nowrap}
.pv-step{display:flex;gap:12px;align-items:flex-start;margin-bottom:10px;font-size:15px}
.pv-step span{flex:none;width:26px;height:26px;border-radius:50%;background:#C8F542;color:#0B0D10;font-weight:800;
  display:flex;align-items:center;justify-content:center;font-size:13px}
.pv-chips{display:flex;gap:8px;flex-wrap:wrap}
.pv-chip{width:36px;height:36px;border-radius:10px;color:#0B0D10;font-weight:800;font-size:14px;display:flex;align-items:center;justify-content:center}
.pv-legend{display:flex;gap:16px;font-size:12px;color:#A7AFBA;margin-top:12px;flex-wrap:wrap}
.pv-bar{height:8px;border-radius:99px;background:#0E1116;overflow:hidden;margin-top:8px}
.pv-bar div{height:100%;border-radius:99px;transform-origin:left;animation:growx 1.2s cubic-bezier(.2,.8,.2,1) both}
.pv-stat{background:#14171C;border:1px solid #22262E;border-radius:16px;padding:18px 20px;animation:fu .6s cubic-bezier(.2,.8,.2,1) backwards;margin-bottom:12px;
  transition:border-color .25s,transform .25s}
.pv-stat:hover{border-color:#3A404B;transform:translateY(-2px)}
.pv-stat .k{font-size:12px;font-weight:700;color:#A7AFBA;text-transform:uppercase;letter-spacing:1px}
.pv-stat .v{font-family:'Barlow Condensed';font-weight:800;font-size:56px;line-height:1;margin-top:6px}
.pv-stat .v.small{font-size:30px;line-height:1.2}
.pv-stat .v small{font-size:22px;color:#A7AFBA;margin-left:6px}
.pv-note{color:#A7AFBA;font-size:13px;margin-top:14px}
.pv-cols{display:flex;align-items:flex-end;gap:12px;height:240px;padding-top:10px}
.pv-cols .c{flex:1;display:flex;flex-direction:column;align-items:center;gap:6px;font-size:12px;color:#A7AFBA}
.pv-cols .b{width:100%;max-width:56px;border-radius:10px 10px 4px 4px;transform-origin:bottom;animation:growy .9s cubic-bezier(.2,.8,.2,1) both}
.pv-table{width:100%;border-collapse:collapse;font-size:15px}
.pv-table th{text-align:left;font-size:12px;color:#A7AFBA;text-transform:uppercase;letter-spacing:1px;padding:8px 10px;border-bottom:1px solid #22262E}
.pv-table td{padding:12px 10px;border-bottom:1px solid #1B1F26;transition:background .2s}
.pv-table tr:hover td{background:#0E1116}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button{border-radius:12px;min-height:46px;font-weight:600;
  border:1px solid #2E333C;background:#14171C;color:#F2F4F7;transition:transform .2s,box-shadow .2s;width:100%}
.stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover{transform:translateY(-2px);border-color:#C8F542;color:#F2F4F7}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primaryFormSubmit"]{background:#C8F542;color:#0B0D10;border:none;font-weight:800}
.stButton>button[kind="primary"]:hover,.stFormSubmitButton>button[kind="primaryFormSubmit"]:hover{box-shadow:0 10px 30px -6px rgba(200,245,66,.7);color:#0B0D10}
.stButton>button:disabled{opacity:.4;transform:none}
[data-testid="stForm"]{background:#14171C;border:1px solid #22262E;border-radius:16px;padding:20px}
.stTextInput input{background:#0E1116}
@keyframes fu{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
@keyframes growx{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes growy{from{transform:scaleY(0)}to{transform:scaleY(1)}}
@media (prefers-reduced-motion: reduce){*,*::before,*::after{animation:none !important;transition:none !important}}
</style>
""" + "<style>" + MOTION_CSS + """
@media (prefers-reduced-motion: reduce){*,*::before,*::after{animation:none !important;transition:none !important}}
</style>"""


def esc(text):
    return html.escape(str(text))


@st.cache_resource
def _store(path):
    return Store(path)


def store():
    """One database handle per database file (outputs/posevo.db on this device; POSEVO_DB in tests)."""
    return _store(os.environ.get("POSEVO_DB"))


def current_user():
    """The signed-in user, read again from the database on every run: a deactivated or deleted account
    is signed out at once, and a role change takes effect immediately."""
    uid = st.session_state.get("user_id")
    if uid is None:
        return None
    u = store().get_user(uid)
    if u is None or not u.active:
        sign_out()
        return None
    return u


def sign_out():
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.session_state.page = "signin"


def go(page, **kw):
    st.session_state.page = page
    st.session_state.update(kw)
    st.rerun()


def top_bar(user, active):
    """Logo + navigation (UI_SPEC). Users: Workout, My progress, Account. Admins: Users, Exercises & messages,
    Workout, Account."""
    if user.is_admin:
        items = [("admin_users", "Users"), ("admin_settings", "Exercises & messages"), ("home", "Workout"),
                 ("account", "Account")]
    else:
        items = [("home", "Workout"), ("progress", "My progress"), ("account", "Account")]
    cols = st.columns([2.2] + [1.1] * len(items) + [1])
    badge = "<small>ADMIN</small>" if user.is_admin else ""
    cols[0].markdown(f'<div class="pv-logo">POSEVO{badge}</div>', unsafe_allow_html=True)
    for col, (page, label) in zip(cols[1:], items):
        if col.button(label, key=f"nav-{page}", type="primary" if page == active else "secondary"):
            go(page)
    if cols[-1].button("Sign out", key="nav-signout"):
        sign_out()
        st.rerun()


def stat(col, key, value, extra="", small=False, delay=0.0):
    """A stat card; whole numbers count up from 0 (ui_motion.count_up, the real number stays in the text)."""
    shown = count_up(value, delay + 0.1) if isinstance(value, int) and not isinstance(value, bool) else esc(value)
    col.markdown(f'<div class="pv-stat" style="animation-delay:{delay:.2f}s"><div class="k">{esc(key)}</div>'
                 f'<div class="v{" small" if small else ""}">{shown}<small>{esc(extra)}</small></div></div>',
                 unsafe_allow_html=True)


def page_fade(page):
    """Light fade-in when the PAGE changes, not on every rerun: the animation name contains the page name, so it
    restarts only when the name changes (a rerun of the same page keeps the same name, nothing replays)."""
    name = "pv-in-" + "".join(c for c in page if c.isalnum() or c == "_")
    st.markdown(f'<style>[data-testid="stMainBlockContainer"]{{animation:{name} .45s cubic-bezier(.2,.8,.2,1) backwards}}'
                f'@keyframes {name}{{from{{opacity:0;transform:translateY(8px)}}}}</style>', unsafe_allow_html=True)
