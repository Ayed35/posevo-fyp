"""Workout screens (UI_SPEC 2-5): choose exercise -> camera setup + body check -> live workout -> set summary.
The camera stream goes from the browser to this Python process over localhost only (no STUN/TURN server,
decision 31); frames are processed in memory and never saved. The set's numbers are saved to the local
database when the set ends (decision 29)."""
import uuid
from datetime import datetime, timedelta

import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

import feedback_messages as fm
from audio import AudioPlayer, render_all
from camera import MEDIA_CONSTRAINTS, RTC_CONFIGURATION, PosevoProcessor
from exercise_config import EXERCISES
from ui_common import COLOURS, EXERCISE_ORDER, HOME_CHECKS, esc, go, stat, store
from ui_motion import camera_placeholder, count_up, donut, figure


@st.cache_resource(show_spinner="Preparing voice cues (first start only)...")
def audio_player():
    render_all()          # every message to a local WAV clip, once (decision 32)
    return AudioPlayer()


def enabled_exercises():
    settings = store().exercise_settings()
    return [ex for ex in EXERCISE_ORDER if settings.get(ex, {}).get("enabled", True)]


# ---------------------------------------------------------------- choose exercise

def page_home(user):
    sets = store().sets(user, user.id)
    week = [s for s in sets if datetime.fromisoformat(s["started_at"]) > datetime.now() - timedelta(days=7)]
    reps = sum(s["reps"] for s in sets)
    clean = f"{round(100 * sum(s['clean_reps'] for s in sets) / reps)}%" if reps else "-"
    left, c1, c2 = st.columns([3, 1, 1])
    left.markdown(f'<div class="pv-muted" style="margin-top:22px">Welcome back, {esc(user.display_name)}</div>'
                  '<div class="pv-title">Pick your exercise</div>', unsafe_allow_html=True)
    stat(c1, "This week", len(week), " sessions")
    stat(c2, "Clean reps", clean, delay=0.08)
    exercises = enabled_exercises()
    if not exercises:
        st.info("No exercise is turned on. Ask your trainer.")
        return
    cols = st.columns(len(exercises))
    for i, (col, ex) in enumerate(zip(cols, exercises)):
        view = "Front view" if EXERCISES[ex]["view"] == "front" else "Side view"
        # the card is a keyed container holding the Start button; CSS stretches the button over the whole card
        with col, st.container(key=f"excard-{ex}"):
            st.markdown(f'<div class="pv-ex">{figure(ex, delay=-0.7 * i)}'
                        f'<div class="name">{esc(fm.EXERCISE_NAMES[ex])}</div>'
                        f'<div class="pv-muted" style="margin-top:8px">{esc(HOME_CHECKS[ex])}</div>'
                        f'<div class="pv-tag">{view}</div></div>'
                        f'<style>.st-key-excard-{ex}{{animation-delay:{0.05 + i * 0.05:.2f}s}}</style>',
                        unsafe_allow_html=True)
            if st.button("Start →", key=f"start-{ex}", type="primary", width="stretch"):
                go("workout", exercise=ex, set_id=uuid.uuid4().hex[:8])
    st.markdown('<div class="pv-note">Each exercise needs a specific camera angle. The next screen shows where '
                'to place your laptop.</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- setup and live workout

def rows(items):
    """[(label, icon, state word, colour)] -> HTML rows (status is never colour only)."""
    return "".join(f'<div class="pv-row"><span>{esc(l)}</span><b style="color:{c}">{i} {esc(s)}</b></div>'
                   for l, i, s, c in items)


def steps_html(ex):
    return "".join(f'<div class="pv-step"><span>{k + 1}</span><div>{esc(t)}</div></div>'
                   for k, t in enumerate(fm.CAMERA_PLACEMENT[ex]))


def setup_panel(ex, snap, proc):
    st.markdown(f'<div class="pv-card"><h4>Placement for {esc(fm.EXERCISE_NAMES[ex].lower())}</h4>{steps_html(ex)}'
                '</div>', unsafe_allow_html=True)
    checks = snap.get("checks") or {}
    order = ["in_frame", "one_person", "orientation_front" if EXERCISES[ex]["view"] == "front" else "orientation_side",
             "start_pose", "measuring"]
    items = []
    for key in order:
        ok = checks.get(key)
        if key == "measuring" and not ok:
            items.append((fm.BODY_CHECKS[key], "…", f"Hold still {int(snap.get('progress', 0.0) * 100)}%",
                          COLOURS["advice"]))
        elif ok:
            items.append((fm.BODY_CHECKS[key], "✓", "OK", COLOURS["ok"]))
        else:
            items.append((fm.BODY_CHECKS[key], "✗", "Not yet", COLOURS["warning"]))
    hint = snap.get("hint") or fm.SETUP["body_not_in_frame"]
    st.markdown(f'<div class="pv-card still"><h4>Body check</h4>{rows(items)}'
                f'<div class="pv-muted" style="margin-top:6px">{esc(hint)}</div></div>', unsafe_allow_html=True)
    if st.button("Start workout", type="primary", disabled=snap.get("phase") != "ready", key="start-workout"):
        proc.start_requested = True
    st.markdown('<div class="pv-note">The button unlocks when all checks pass.</div>', unsafe_allow_html=True)


def live_panel(ex, snap, proc):
    state = snap.get("check_state", {})
    items = []
    for crit, label in fm.CHECK_LABELS[ex].items():
        s = state.get(crit, "ok")
        items.append((label, "✓", "Good", COLOURS["ok"]) if s == "ok" else
                     (label, "!", fm.CORRECTIONS[ex][crit][0], COLOURS[s]))
    # panels refreshed every 0.4 s: no entrance animation ("still"), so nothing blinks when a value changes
    st.markdown(f'<div class="pv-card still"><h4>Form checks</h4>{rows(items)}</div>', unsafe_allow_html=True)
    quality = snap.get("rep_quality", [])
    reps = quality[-12:]
    first = len(quality) - len(reps)
    # only the newest chip pops; this HTML changes only when a rep is added, so the pop is not replayed
    chips = "".join(f'<div class="pv-chip{" new" if k == len(reps) - 1 else ""}" style="background:{COLOURS[q]}">'
                    f'{first + k + 1}</div>' for k, q in enumerate(reps)) or '<div class="pv-muted">No reps yet</div>'
    legend = (f'<div class="pv-legend"><span style="color:{COLOURS["good"]}">■ Clean</span>'
              f'<span style="color:{COLOURS["advice"]}">■ Clean with tips</span>'
              f'<span style="color:{COLOURS["warning"]}">■ Correction</span></div>')
    st.markdown(f'<div class="pv-card still"><h4>Last reps</h4><div class="pv-chips">{chips}</div>{legend}</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    if c1.button("Resume" if proc.paused else "Pause", key="pause"):
        proc.set_paused(not proc.paused)
    if c2.button("Unmute voice" if proc.muted else "Mute voice", key="mute"):
        proc.muted = not proc.muted


@st.fragment(run_every=0.4)
def side_panel(ctx, ex, user):
    proc = ctx.video_processor if ctx.state.playing else None
    if proc is None:
        st.markdown(f'<div class="pv-card"><h4>Set up your camera</h4>{steps_html(ex)}'
                    '<div class="pv-muted">Press <b>Start camera</b> under the camera area to turn it on. '
                    'The video is processed on this device and never recorded.</div></div>', unsafe_allow_html=True)
        return
    snap = proc.snapshot
    if snap.get("phase") == "live":
        live_panel(ex, snap, proc)
        if st.button("End set", type="primary", key="end-set"):
            summary = proc.finish()
            if summary is not None:
                store().save_set(user, summary)      # numbers only (decision 29)
            st.session_state.summary = summary
            st.session_state.page = "summary"
            st.rerun(scope="app")
    else:
        setup_panel(ex, snap, proc)


def page_workout(user):
    ex = st.session_state.get("exercise")
    if ex not in enabled_exercises():
        go("home")
    player = audio_player()
    sensitivity = store().exercise_settings()[ex]["sensitivity"]     # admin setting (decision 30)
    muted = not user.voice_on
    if st.button("← Back to exercises", key="back"):
        go("home")
    st.markdown(f'<div class="pv-title" style="font-size:40px">{esc(fm.EXERCISE_NAMES[ex])}</div>',
                unsafe_allow_html=True)
    left, right = st.columns([2.3, 1], gap="large")

    def factory():
        proc = PosevoProcessor(ex, sensitivity, player)
        proc.muted = muted                       # account setting: voice cues on/off
        return proc

    cam_key = f"cam_on_{st.session_state.set_id}"
    cam_on = st.session_state.get(cam_key, False)
    view = "Front view" if EXERCISES[ex]["view"] == "front" else "Side view"
    with left:
        cam = st.container(key="pv-cam")
        with cam:
            ctx = webrtc_streamer(
            key=f"cam-{ex}-{st.session_state.set_id}",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            server_rtc_configuration=RTC_CONFIGURATION,
            frontend_rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints=MEDIA_CONSTRAINTS,
            video_processor_factory=factory,
            async_processing=True,
            desired_playing_state=cam_on,    # our Start/Stop buttons below; this hides the component's own buttons
            video_html_attrs={"style": {"width": "100%", "aspectRatio": "16 / 9", "borderRadius": "20px",
                                        "border": "1px solid #22262E", "background": "#0E1116"},
                              "autoPlay": True, "muted": True, "playsInline": True},
            )
            # one element always follows the component (never inserted before it, so it is not re-mounted)
            if cam_on:
                st.markdown("", unsafe_allow_html=True)
            else:   # camera off: 16:9 placeholder; CSS hides the component's small empty box (ui_common)
                st.markdown(camera_placeholder(ex, view, fm.CAMERA_PLACEMENT[ex][0]), unsafe_allow_html=True)
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            if not cam_on and st.button("Start camera", key="cam-start", type="primary", icon=":material/videocam:"):
                st.session_state[cam_key] = True
                st.rerun()
            if cam_on and st.button("Stop camera", key="cam-stop", icon=":material/videocam_off:"):
                st.session_state[cam_key] = False
                st.rerun()
            st.markdown('<div class="pv-note" style="margin:0">Processed on this device · nothing recorded</div>',
                        unsafe_allow_html=True)
    with right:
        side_panel(ctx, ex, user)


# ---------------------------------------------------------------- set summary

def page_summary(user):
    s = st.session_state.get("summary")
    ex = st.session_state.get("exercise")
    if not s or ex is None:
        st.markdown('<div class="pv-title">No set recorded</div><div class="pv-muted">The set ended before the '
                    'body check passed, so there is nothing to show.</div>', unsafe_allow_html=True)
        if st.button("Choose exercise", type="primary"):
            go("home")
        return
    reps, clean = s["reps"], s["clean_reps"]          # clean = no correction; tips do not break it (decision 35)
    tips = s.get("tip_reps", 0)
    pct = f" / {round(100 * clean / reps)}%" if reps else ""
    dur = int(round(s["duration_s"]))
    st.markdown(f'<div class="pv-muted">Set complete · {esc(fm.EXERCISE_NAMES[ex])}</div>'
                f'<div class="pv-title">Nice work, {esc(user.display_name)}</div>', unsafe_allow_html=True)
    perfect = clean - tips                            # clean = perfect (no cue) + with tips
    corrected = s.get("correction_reps", reps - clean)
    cards = [("Reps", reps, "", "counted"), ("Clean reps", clean, pct, f"{perfect} perfect + {tips} with tips"),
             ("With corrections", corrected, "", "need a fix"), ("Duration", f"{dur // 60}:{dur % 60:02d}", "", "min:s"),
             ("Incomplete", s["incomplete"], "", "not counted")]
    if s.get("unchecked_reps"):      # counted, but the form check failed (error logged)
        cards.append(("Not checked", s["unchecked_reps"], "", "check failed"))
    for i, (col, (k, v, extra, sub)) in enumerate(zip(st.columns(len(cards)), cards)):
        stat(col, k, v, extra, delay=i * 0.04, sub=sub)
    st.markdown('<div class="pv-note" style="margin-top:0">Clean = no correction. Tips (yellow) do not break a '
                'clean rep.</div>', unsafe_allow_html=True)
    corr = s["corrections"]
    total = max(sum(corr.values()), 1)
    bars = ""
    for crit, n in sorted(((c, n) for c, n in corr.items() if n > 0), key=lambda kv: -kv[1]):   # 0x cues hidden
        text, sev = fm.CORRECTIONS[ex][crit]
        bars += (f'<div style="margin-bottom:14px"><div style="display:flex;justify-content:space-between">'
                 f'<span>{esc(text)}</span><span><span class="pv-sev" style="color:{COLOURS[sev]}">'
                 f'{esc(fm.SEVERITY_LABELS[sev])}</span><b>{n}×</b></span></div><div class="pv-bar"><div style="width:{100 * n / total:.0f}%;'
                 f'background:{COLOURS[sev]}"></div></div></div>')
    bars = bars or '<div class="pv-muted">—</div>'      # no cue in this set
    top = max(corr, key=corr.get) if corr and max(corr.values()) > 0 else None
    tip = fm.TIPS[ex][top] if top else fm.CLEAN_SET_TIP
    c1, c2 = st.columns([1.4, 1], gap="large")
    c1.markdown(f'<div class="pv-card"><h4>Cues this set</h4>{bars}</div>', unsafe_allow_html=True)
    unchecked = s.get("unchecked_reps", 0)
    parts = [("Perfect", perfect, COLOURS["good"]), ("With tips", tips, COLOURS["advice"]),
             ("With corrections", corrected, COLOURS["warning"])]
    if unchecked:
        parts.append(("Not checked", unchecked, COLOURS["unchecked"]))
    share = round(100 * clean / reps) if reps else 0
    c2.markdown(f'<div class="pv-card"><h4>Rep quality</h4>{donut(parts, count_up(share, 0.2) + "%", "clean", group=("Clean", clean, 2))}</div>',
                unsafe_allow_html=True)
    c2.markdown(f'<div class="pv-card"><h4>Next set tip</h4><div style="font-size:17px;line-height:1.5">'
                f'{esc(tip)}</div></div>', unsafe_allow_html=True)
    with st.container(horizontal=True, gap="small"):
        if st.button("Another set", type="primary"):
            new = uuid.uuid4().hex[:8]
            go("workout", set_id=new, **{f"cam_on_{new}": True})    # same exercise, camera straight back on
        if st.button("Choose exercise"):
            go("home")
        if not user.is_admin and st.button("View progress"):
            go("progress")
    st.markdown('<div class="pv-note">Saved to your history: reps, corrections and time only. No video was '
                'recorded.</div>', unsafe_allow_html=True)
