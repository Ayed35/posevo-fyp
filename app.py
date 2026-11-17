"""POSEVO: the Streamlit app, phase 1 of UI_SPEC (choose exercise -> camera setup + body check ->
live workout -> set summary). Runs LOCALLY:  streamlit run app.py
The camera stream goes from the browser to this Python process over localhost only (no STUN/TURN
server, decision 31); frames are processed in memory and never saved. Usage statistics are off
(.streamlit/config.toml). Phase 2 (accounts, progress, admin) is added later.
UI chrome (titles, buttons) is here; every feedback / setup text comes from feedback_messages.py."""
import html
import uuid

import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

import feedback_messages as fm
from audio import AudioPlayer, render_all
from camera import MEDIA_CONSTRAINTS, RTC_CONFIGURATION, PosevoProcessor
from exercise_config import EXERCISES

st.set_page_config(page_title="Posevo", page_icon="static/favicon.png", layout="wide",
                   initial_sidebar_state="collapsed")

EXERCISE_ORDER = ["squat", "push_up", "lunge", "deadlift", "shoulder"]
HOME_CHECKS = {"squat": "Depth, heels, trunk lean, hip path", "push_up": "Body line, depth, lockout",
               "lunge": "Front knee, back knee, chest", "deadlift": "Hip rise, trunk flexion, lockout",
               "shoulder": "Lockout, depth, arm symmetry"}
COLOURS = {"good": "#C8F542", "advice": "#FFC23D", "warning": "#FF7A2F", "ok": "#C8F542"}

CSS = """
<style>
@font-face{font-family:'Barlow Condensed';font-weight:800;src:url('app/static/fonts/BarlowCondensed-ExtraBold.ttf')}
@font-face{font-family:'Barlow Condensed';font-weight:700;src:url('app/static/fonts/BarlowCondensed-Bold.ttf')}
@font-face{font-family:'Inter';font-weight:100 900;src:url('app/static/fonts/Inter-Variable.ttf')}
html,body,[class*="css"],.stApp,button,input{font-family:Inter,system-ui,sans-serif}
.stApp{background:#0B0D10}
header[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}
.block-container{padding-top:1.6rem;max-width:1400px}
.pv-logo{font-family:'Barlow Condensed';font-weight:800;font-size:30px;letter-spacing:2px;color:#C8F542}
.pv-title{font-family:'Barlow Condensed';font-weight:800;font-size:56px;line-height:1;text-transform:uppercase;margin:4px 0 18px}
.pv-muted{color:#A7AFBA;font-size:15px}
.pv-card{background:#14171C;border:1px solid #22262E;border-radius:16px;padding:20px;margin-bottom:14px;
  animation:fu .5s cubic-bezier(.2,.8,.2,1) both}
.pv-card h4{font-size:12px;font-weight:700;color:#A7AFBA;text-transform:uppercase;letter-spacing:1px;margin:0 0 12px}
.pv-ex{background:#14171C;border:1px solid #22262E;border-radius:20px;padding:22px;min-height:150px;
  transition:transform .25s,box-shadow .25s,border-color .25s;animation:fu .6s cubic-bezier(.2,.8,.2,1) both}
.pv-ex:hover{transform:translateY(-6px);box-shadow:0 18px 40px -12px rgba(200,245,66,.4);border-color:#C8F542}
.pv-ex .name{font-family:'Barlow Condensed';font-weight:800;font-size:34px;text-transform:uppercase;line-height:1}
.pv-ex .view{display:inline-block;margin-top:12px;border:1px solid #2E333C;border-radius:999px;padding:4px 10px;font-size:12px;color:#A7AFBA}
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
.pv-stat{background:#14171C;border:1px solid #22262E;border-radius:16px;padding:18px 20px;animation:fu .6s both}
.pv-stat .k{font-size:12px;font-weight:700;color:#A7AFBA;text-transform:uppercase;letter-spacing:1px}
.pv-stat .v{font-family:'Barlow Condensed';font-weight:800;font-size:64px;line-height:1;margin-top:6px}
.pv-stat .v small{font-size:22px;color:#A7AFBA;margin-left:6px}
.pv-note{color:#A7AFBA;font-size:13px;margin-top:14px}
.stButton>button{border-radius:12px;height:50px;font-weight:600;border:1px solid #2E333C;background:#14171C;
  color:#F2F4F7;transition:transform .2s,box-shadow .2s;width:100%}
.stButton>button:hover{transform:translateY(-2px);border-color:#C8F542;color:#F2F4F7}
.stButton>button[kind="primary"]{background:#C8F542;color:#0B0D10;border:none;font-weight:800}
.stButton>button[kind="primary"]:hover{box-shadow:0 10px 30px -6px rgba(200,245,66,.7);color:#0B0D10}
.stButton>button:disabled{opacity:.4;transform:none}
@keyframes fu{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
@keyframes growx{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@media (prefers-reduced-motion: reduce){*{animation:none !important;transition:none !important}}
</style>
"""


@st.cache_resource(show_spinner="Preparing voice cues (first start only)...")
def audio_player():
    render_all()          # every message to a local WAV clip, once (decision 32)
    return AudioPlayer()


def esc(text):
    return html.escape(str(text))


def go(page, **kw):
    st.session_state.page = page
    st.session_state.update(kw)
    st.rerun()


# ---------------------------------------------------------------- 2. choose exercise

def page_home():
    st.markdown('<div class="pv-logo">POSEVO</div>', unsafe_allow_html=True)
    st.markdown('<div class="pv-muted" style="margin-top:22px">Real-time form feedback · runs on this device</div>'
                '<div class="pv-title">Pick your exercise</div>', unsafe_allow_html=True)
    cols = st.columns(len(EXERCISE_ORDER))
    for i, (col, ex) in enumerate(zip(cols, EXERCISE_ORDER)):
        view = "Front view" if EXERCISES[ex]["view"] == "front" else "Side view"
        with col:
            st.markdown(f'<div class="pv-ex" style="animation-delay:{0.1 + i * 0.08:.2f}s">'
                        f'<div class="name">{esc(fm.EXERCISE_NAMES[ex])}</div>'
                        f'<div class="pv-muted" style="margin-top:8px">{esc(HOME_CHECKS[ex])}</div>'
                        f'<div class="view">{view}</div></div>', unsafe_allow_html=True)
            if st.button("Start →", key=f"start-{ex}", type="primary"):
                go("workout", exercise=ex, set_id=uuid.uuid4().hex[:8])
    st.markdown('<div class="pv-note">Each exercise needs a specific camera angle. The next screen shows where '
                'to place your laptop.</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- 3 + 4. setup and live workout

def rows(items):
    """[(label, icon, state word, colour)] -> HTML rows (status is never colour only)."""
    return "".join(f'<div class="pv-row"><span>{esc(l)}</span><b style="color:{c}">{i} {esc(s)}</b></div>'
                   for l, i, s, c in items)


def setup_panel(ex, snap, proc):
    steps = "".join(f'<div class="pv-step"><span>{k + 1}</span><div>{esc(t)}</div></div>'
                    for k, t in enumerate(fm.CAMERA_PLACEMENT[ex]))
    st.markdown(f'<div class="pv-card"><h4>Placement for {esc(fm.EXERCISE_NAMES[ex].lower())}</h4>{steps}</div>',
                unsafe_allow_html=True)
    checks = snap.get("checks") or {}
    order = ["in_frame", "one_person", "orientation_front" if EXERCISES[ex]["view"] == "front" else "orientation_side",
             "start_pose", "measuring"]
    items = []
    for key in order:
        ok = checks.get(key)
        if key == "measuring" and not ok:
            progress = snap.get("progress", 0.0)
            items.append((fm.BODY_CHECKS[key], "…", f"Hold still {int(progress * 100)}%", COLOURS["advice"]))
        elif ok:
            items.append((fm.BODY_CHECKS[key], "✓", "OK", COLOURS["ok"]))
        else:
            items.append((fm.BODY_CHECKS[key], "✗", "Not yet", COLOURS["warning"]))
    hint = snap.get("hint") or fm.SETUP["body_not_in_frame"]
    st.markdown(f'<div class="pv-card"><h4>Body check</h4>{rows(items)}'
                f'<div class="pv-muted" style="margin-top:6px">{esc(hint)}</div></div>', unsafe_allow_html=True)
    ready = snap.get("phase") == "ready"
    if st.button("Start workout", type="primary", disabled=not ready, key="start-workout"):
        proc.start_requested = True
    st.markdown('<div class="pv-note">The button unlocks when all checks pass.</div>', unsafe_allow_html=True)


def live_panel(ex, snap, proc):
    state = snap.get("check_state", {})
    items = []
    for crit, label in fm.CHECK_LABELS[ex].items():
        s = state.get(crit, "ok")
        if s == "ok":
            items.append((label, "✓", "Good", COLOURS["ok"]))
        else:
            items.append((label, "!", fm.CORRECTIONS[ex][crit][0], COLOURS[s]))
    st.markdown(f'<div class="pv-card"><h4>Form checks</h4>{rows(items)}</div>', unsafe_allow_html=True)
    reps = snap.get("rep_quality", [])[-12:]
    first = len(snap.get("rep_quality", [])) - len(reps)
    chips = "".join(f'<div class="pv-chip" style="background:{COLOURS[q]}">{first + k + 1}</div>'
                    for k, q in enumerate(reps)) or '<div class="pv-muted">No reps yet</div>'
    legend = (f'<div class="pv-legend"><span style="color:{COLOURS["good"]}">■ Clean</span>'
              f'<span style="color:{COLOURS["advice"]}">■ Advice</span>'
              f'<span style="color:{COLOURS["warning"]}">■ Correction</span></div>')
    st.markdown(f'<div class="pv-card"><h4>Last reps</h4><div class="pv-chips">{chips}</div>{legend}</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Resume" if proc.paused else "Pause", key="pause"):
            proc.set_paused(not proc.paused)
    with c2:
        if st.button("Unmute voice" if proc.muted else "Mute voice", key="mute"):
            proc.muted = not proc.muted


@st.fragment(run_every=0.4)
def side_panel(ctx, ex):
    proc = ctx.video_processor if ctx.state.playing else None
    if proc is None:
        steps = "".join(f'<div class="pv-step"><span>{k + 1}</span><div>{esc(t)}</div></div>'
                        for k, t in enumerate(fm.CAMERA_PLACEMENT[ex]))
        st.markdown(f'<div class="pv-card"><h4>Set up your camera</h4>{steps}'
                    f'<div class="pv-muted">Press <b>Start</b> under the camera area to turn the camera on. '
                    f'The video is processed on this device and never recorded.</div></div>', unsafe_allow_html=True)
        return
    snap = proc.snapshot
    if snap.get("phase") == "live":
        live_panel(ex, snap, proc)
        if st.button("End set", type="primary", key="end-set"):
            summary = proc.finish()
            st.session_state.summary = summary
            st.session_state.page = "summary"
            st.rerun(scope="app")
    else:
        setup_panel(ex, snap, proc)


def page_workout():
    ex = st.session_state.exercise
    player = audio_player()
    sensitivity = st.session_state.get("sensitivity", "standard")   # admin setting (phase 2)
    top = st.columns([1, 3])
    with top[0]:
        if st.button("← Back to exercises", key="back"):
            go("home")
    st.markdown(f'<div class="pv-title" style="font-size:40px">{esc(fm.EXERCISE_NAMES[ex])}</div>',
                unsafe_allow_html=True)
    left, right = st.columns([2.3, 1], gap="large")
    with left:
        ctx = webrtc_streamer(
            key=f"cam-{ex}-{st.session_state.set_id}",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            server_rtc_configuration=RTC_CONFIGURATION,
            frontend_rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints=MEDIA_CONSTRAINTS,
            video_processor_factory=lambda: PosevoProcessor(ex, sensitivity, player),
            async_processing=True,
            video_html_attrs={"style": {"width": "100%", "borderRadius": "20px", "border": "1px solid #22262E",
                                        "background": "#0E1116"}, "autoPlay": True, "muted": True,
                              "playsInline": True},
        )
        st.markdown('<div class="pv-note">Camera on · processed on this device · nothing recorded</div>',
                    unsafe_allow_html=True)
    with right:
        side_panel(ctx, ex)


# ---------------------------------------------------------------- 5. set summary

def page_summary():
    s = st.session_state.get("summary")
    ex = st.session_state.exercise
    if not s:
        st.markdown('<div class="pv-title">No set recorded</div><div class="pv-muted">The set ended before the '
                    'body check passed, so there is nothing to show.</div>', unsafe_allow_html=True)
        if st.button("Choose exercise", type="primary"):
            go("home")
        return
    reps, clean = s["reps"], s["clean_reps"]
    pct = f"{round(100 * clean / reps)}%" if reps else "-"
    dur = int(round(s["duration_s"]))
    st.markdown(f'<div class="pv-muted">Set complete · {esc(fm.EXERCISE_NAMES[ex])}</div>'
                '<div class="pv-title">Nice work</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    stats = [("Reps", reps, ""), ("Clean reps", clean, pct), ("Duration", f"{dur // 60}:{dur % 60:02d}", ""),
             ("Incomplete", s["incomplete"], "")]
    for i, (col, (k, v, extra)) in enumerate(zip(cols, stats)):
        col.markdown(f'<div class="pv-stat" style="animation-delay:{i * 0.08:.2f}s"><div class="k">{k}</div>'
                     f'<div class="v">{v}<small>{extra}</small></div></div>', unsafe_allow_html=True)
    corr = s["corrections"]
    total = max(sum(corr.values()), 1)
    bars = ""
    for crit, n in sorted(corr.items(), key=lambda kv: -kv[1]):
        text, sev = fm.CORRECTIONS[ex][crit]
        bars += (f'<div style="margin-bottom:14px"><div style="display:flex;justify-content:space-between">'
                 f'<span>{esc(text)}</span><b>{n}×</b></div><div class="pv-bar"><div style="width:{100 * n / total:.0f}%;'
                 f'background:{COLOURS[sev]}"></div></div></div>')
    top = max(corr, key=corr.get) if corr and max(corr.values()) > 0 else None
    tip = fm.TIPS[ex][top] if top else fm.CLEAN_SET_TIP
    st.write("")
    c1, c2 = st.columns([1.4, 1], gap="large")
    c1.markdown(f'<div class="pv-card"><h4>Corrections this set</h4>{bars}</div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="pv-card"><h4>Next set tip</h4><div style="font-size:17px;line-height:1.5">'
                f'{esc(tip)}</div></div>', unsafe_allow_html=True)
    b1, b2, _ = st.columns([1, 1, 2])
    if b1.button("Another set", type="primary"):
        go("workout", set_id=uuid.uuid4().hex[:8])
    if b2.button("Choose exercise"):
        go("home")
    st.markdown('<div class="pv-note">Only numbers are kept: reps, corrections and time. No video was recorded.'
                '</div>', unsafe_allow_html=True)


st.markdown(CSS, unsafe_allow_html=True)
st.session_state.setdefault("page", "home")
{"home": page_home, "workout": page_workout, "summary": page_summary}[st.session_state.page]()
