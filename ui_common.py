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
:root{--ease-out:cubic-bezier(.23,1,.32,1)}
.pv-card{background:#14171C;border:1px solid #22262E;border-radius:16px;padding:20px;margin-bottom:14px;
  animation:fu .3s var(--ease-out) backwards}
.pv-card.still,.pv-stat.still{animation:none}
.pv-card h4,.pv-h4{font-family:Inter,system-ui,sans-serif;font-size:12px;font-weight:700;color:#A7AFBA;text-transform:uppercase;letter-spacing:1px;margin:0 0 12px}
/* keyed containers (st.container(key=...) -> class st-key-<key>): cards that hold real widgets */
[class*="st-key-card-"],[class*="st-key-excard-"]{background:#14171C;border:1px solid #22262E;border-radius:16px;
  padding:20px;animation:fu .3s var(--ease-out) backwards}
[class*="st-key-card-"] [data-testid="stForm"]{background:none;border:none;padding:0}
/* exercise card: the whole card is the Start button (the button's ::after covers the card) */
[class*="st-key-excard-"]{border-radius:20px;padding:22px;position:relative;
  transition:border-color .2s ease,box-shadow .2s ease,transform .2s var(--ease-out)}
[class*="st-key-excard-"] [data-testid="stElementContainer"],[class*="st-key-excard-"] .stButton,
[class*="st-key-excard-"] .stButton>div,[class*="st-key-excard-"] .stButton button{position:static}
[class*="st-key-excard-"] .stButton button::after{content:"";position:absolute;inset:0;border-radius:20px}
/* press feedback on the card, never on its button: a transform on the button would make it the containing block of
   ::after, the overlay would shrink mid-click and the click would be lost */
[class*="st-key-excard-"] .stButton button:active{transform:none}
[class*="st-key-excard-"]:active{transform:scale(.985)}
[class*="st-key-excard-"]:has(button:focus-visible){outline:2px solid #C8F542;outline-offset:2px}
@media (hover:hover) and (pointer:fine){
  [class*="st-key-excard-"]:hover{border-color:#C8F542;box-shadow:0 14px 34px -14px rgba(200,245,66,.45);transform:translateY(-2px)}}
.pv-ex{min-height:334px;display:flex;flex-direction:column}
.pv-ex .pv-tag{margin-top:auto;align-self:flex-start}
.pv-ex .pv-muted{margin-bottom:12px}
/* camera off: the component (still mounted, so Start works) is hidden; the 16:9 placeholder shows instead */
.st-key-pv-cam:has(.pv-camoff) [data-testid="stElementContainer"]:has(iframe){display:none}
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
.pv-stat{background:#14171C;border:1px solid #22262E;border-radius:16px;padding:18px 20px;animation:fu .3s var(--ease-out) backwards;margin-bottom:12px}
.pv-stat .sub{font-size:13px;color:#A7AFBA;margin-top:8px}
.pv-sev{font-size:11px;font-weight:700;letter-spacing:.5px;text-transform:uppercase;margin-right:10px}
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
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button,[data-testid="stPopoverButton"]{border-radius:12px;min-height:46px;font-weight:600;
  border:1px solid #2E333C;background:#14171C;color:#F2F4F7;transition:transform .16s var(--ease-out),border-color .15s ease,box-shadow .2s ease;
  white-space:nowrap}
.stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover,[data-testid="stPopoverButton"]:hover{border-color:#C8F542;color:#F2F4F7}
.stButton>button:active,.stDownloadButton>button:active,.stFormSubmitButton>button:active{transform:scale(.97)}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primaryFormSubmit"]{background:#C8F542;color:#0B0D10;border:none;font-weight:800}
.stButton>button[kind="primary"]:hover,.stFormSubmitButton>button[kind="primaryFormSubmit"]:hover{box-shadow:0 10px 30px -6px rgba(200,245,66,.7);color:#0B0D10}
.stButton>button:disabled{opacity:.4;transform:none}
.stButton>button[kind="tertiary"]{background:none;border-color:transparent;color:#A7AFBA}
.stButton>button[kind="tertiary"]:hover{color:#F2F4F7;border-color:#2E333C}
[data-testid="stForm"]{background:#14171C;border:1px solid #22262E;border-radius:16px;padding:20px}
.stTextInput input{background:#0E1116}
@keyframes fu{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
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
    """Logo + navigation (UI_SPEC), the buttons grouped on the right. Users: Workout, My progress, Account.
    Admins: Users, Settings (exercises, sensitivity, messages), Workout, Account."""
    if user.is_admin:
        items = [("admin_users", "Users"), ("admin_settings", "Settings"), ("home", "Workout"), ("account", "Account")]
    else:
        items = [("home", "Workout"), ("progress", "My progress"), ("account", "Account")]
    logo, nav = st.columns([1, 3], vertical_alignment="center")
    badge = "<small>ADMIN</small>" if user.is_admin else ""
    logo.markdown(f'<div class="pv-logo">POSEVO{badge}</div>', unsafe_allow_html=True)
    with nav, st.container(horizontal=True, horizontal_alignment="right", gap="small", key="topnav"):
        for page, label in items:
            if st.button(label, key=f"nav-{page}", type="primary" if page == active else "secondary"):
                go(page)
        if st.button("Sign out", key="nav-signout", type="tertiary"):
            sign_out()
            st.rerun()


def stat(col, key, value, extra="", small=False, delay=0.0, sub=""):
    """A stat card; whole numbers count up from 0 (ui_motion.count_up, the real number stays in the text).
    sub = one short line under the number (e.g. how the number is made up)."""
    shown = count_up(value, delay + 0.1) if isinstance(value, int) and not isinstance(value, bool) else esc(value)
    line = f'<div class="sub">{esc(sub)}</div>' if sub else ""
    col.markdown(f'<div class="pv-stat" style="animation-delay:{delay:.2f}s"><div class="k">{esc(key)}</div>'
                 f'<div class="v{" small" if small else ""}">{shown}<small>{esc(extra)}</small></div>{line}</div>',
                 unsafe_allow_html=True)


def page_fade(page):
    """Light fade-in when the PAGE changes, not on every rerun: the animation name contains the page name, so it
    restarts only when the name changes (a rerun of the same page keeps the same name, nothing replays)."""
    name = "pv-in-" + "".join(c for c in page if c.isalnum() or c == "_")
    st.markdown(f'<style>[data-testid="stMainBlockContainer"]{{animation:{name} .2s ease-out backwards}}'
                f'@keyframes {name}{{from{{opacity:0}}}}</style>', unsafe_allow_html=True)
