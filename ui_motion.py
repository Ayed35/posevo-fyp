"""Motion graphics of the POSEVO interface: CSS keyframes + inline SVG only (no JavaScript library).
- Stick figures (generic, our own design) for the five exercises, built as nested SVG groups that rotate
  around their joints (a "puppet": shin around the ankle, thigh around the knee, ...). The joint angles at
  the top and bottom of each movement were solved once with simple 2-link inverse kinematics so the feet
  stay on the floor (REPORT_NOTES 2026-11-24).
- The knee-angle read-out on the sign-in screen is a CSS counter driven by a registered custom property
  (@property --knee), animated with the SAME keyframe percentages and easing as the figure.
- Count-up numbers (summary/stat cards) use @property --n; the real number stays in the page text
  (screen readers, tests) and the animated copy is drawn with ::after.
- Every animation stops under prefers-reduced-motion (rule in ui_common.CSS).
Entrance animations sit on HTML that is re-created only when its content changes, so a Streamlit rerun with
the same content does not replay them. Panels refreshed every 0.4 s on the workout page use no entrance
animation (class "still"), so nothing blinks."""
import html


def esc(text):
    return html.escape(str(text))


LIME = "#C8F542"
DUR = {"squat": 3.2, "push_up": 2.6, "lunge": 3.0, "deadlift": 3.4, "shoulder": 2.6}


def _line(x1, y1, x2, y2):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>'


def _joint(x, y, r=5.5):
    return f'<circle class="j" cx="{x}" cy="{y}" r="{r}"/>'


def _g(cls, ox, oy, inner):
    """A group that rotates around (ox, oy) with the keyframes '<cls>'. The start pose is also written inline, so a
    figure without animation (reduced motion, camera placeholder) still stands in the right pose."""
    stand = KF[cls][0] if cls in KF else "none"
    return f'<g class="{cls}" style="transform-origin:{ox}px {oy}px;transform:{stand}">{inner}</g>'


def _head(x, y, r=11):
    return f'<circle class="h" cx="{x}" cy="{y}" r="{r}"/>'


def _floor(x1, x2, y):
    return f'<line class="fl" x1="{x1}" y1="{y}" x2="{x2}" y2="{y}"/>'


# ---------------------------------------------------------------- figures (side view, facing right)

def _squat():
    # standing: ankle (100,250) knee (100,180) hip (100,110) shoulder (100,30); arm 70
    arm = _g("sq-arm", 100, 30, _line(100, 30, 100, 100) + _joint(100, 100, 4.5))
    torso = _g("sq-torso", 100, 110, _line(100, 110, 100, 30) + _head(104, 11) + arm + _joint(100, 30))
    thigh = _g("sq-thigh", 100, 180, _line(100, 180, 100, 110) + torso + _joint(100, 110))
    shin = _g("sq-shin", 100, 250, _line(100, 250, 100, 180) + thigh + _joint(100, 180))
    return (_floor(40, 175, 256) + _line(100, 250, 126, 252) + shin + _joint(100, 250)), "0 0 200 270"


def _deadlift():
    # standing: ankle (100,250) knee (100,185) hip (100,115) shoulder (100,35); arm 88 -> bar at (100,123)
    arm = _g("dl-arm", 100, 35, _line(100, 35, 100, 123) + '<circle class="plate" cx="100" cy="123" r="20"/>'
             + _joint(100, 123, 4.5))
    torso = _g("dl-torso", 100, 115, _line(100, 115, 100, 35) + _head(103, 18) + arm + _joint(100, 35))
    thigh = _g("dl-thigh", 100, 185, _line(100, 185, 100, 115) + torso + _joint(100, 115))
    shin = _g("dl-shin", 100, 250, _line(100, 250, 100, 185) + thigh + _joint(100, 185))
    return (_floor(40, 175, 256) + _line(100, 250, 126, 252) + shin + _joint(100, 250)), "0 0 200 270"


def _lunge():
    # hip (85,124) moves down 48; legs hang from the hip (thigh 68, shin 68) and rotate to keep the feet down
    leg = lambda p: _g(f"lu-{p}t", 85, 124, _line(85, 124, 85, 192) + _g(f"lu-{p}s", 85, 192, _line(85, 192, 85, 260))
                       + _joint(85, 192))
    upper = _line(85, 124, 85, 44) + _head(88, 27) + _line(85, 44, 85, 112) + _joint(85, 44) + _joint(85, 112, 4.5)
    body = f'<g class="lu-hip">{leg("b")}{leg("f")}{upper}{_joint(85, 124)}</g>'
    return (_floor(10, 190, 246) + _line(150, 240, 174, 243) + _line(18, 238, 4, 244) + body), "0 0 200 260"


def _push_up():
    # feet (20,98) are the pivot; shoulder 125 along the body; arm 22 + 22 down to the hands
    fore = _g("pu-fore", 145, 120, _line(145, 120, 145, 142) + _joint(145, 142, 4))
    arm = _g("pu-up", 145, 98, _line(145, 98, 145, 120) + fore + _joint(145, 120, 4.5))
    body = _g("pu-body", 20, 98, _line(20, 98, 145, 98) + _head(160, 94, 10) + arm + _joint(82, 98)
              + _joint(145, 98))
    return (_floor(5, 195, 104) + body + _joint(20, 98)), "0 -5 200 120"


def _shoulder():
    # front view: shoulders (70,80) (130,80); upper arm 30 + forearm 30 pointing up in the local frame
    def arm(p, x):
        fore = _g(f"sp-{p}f", x, 50, _line(x, 50, x, 20) + _joint(x, 20, 4.5))
        return _g(f"sp-{p}u", x, 80, _line(x, 80, x, 50) + fore + _joint(x, 50, 4.5))
    legs = _line(84, 150, 82, 250) + _line(116, 150, 118, 250) + _joint(83, 200) + _joint(117, 200)
    torso = (_line(70, 80, 130, 80) + _line(70, 80, 84, 150) + _line(130, 80, 116, 150) + _line(84, 150, 116, 150)
             + _head(100, 56, 13))
    bar = '<g class="sp-bar"><line class="bar" x1="22" y1="50" x2="178" y2="50"/></g>'
    return (_floor(40, 160, 256) + legs + torso + bar + arm("l", 70) + arm("r", 130)
            + _joint(70, 80) + _joint(130, 80) + _joint(84, 150) + _joint(116, 150)), "0 0 200 270"


FIGURES = {"squat": _squat, "push_up": _push_up, "lunge": _lunge, "deadlift": _deadlift, "shoulder": _shoulder}


def figure(exercise, cls="", delay=0.0):
    """Inline SVG of the animated stick figure for one exercise. delay < 0 starts mid-movement."""
    inner, box = FIGURES[exercise]()
    return (f'<svg class="pv-fig fig-{exercise} {cls}" viewBox="{box}" role="img" '
            f'aria-label="Animated stick figure: {esc(exercise.replace("_", " "))}" '
            f'style="--d:{DUR[exercise]}s;--delay:{delay:.2f}s">{inner}</svg>')


def _kf(name, stand, bottom, extra=""):
    """Keyframes: standing 0-12 %, bottom 50-58 %, standing 100 % (one rep)."""
    return (f"@keyframes {name}{{0%,12%,100%{{transform:{stand}}}50%,58%{{transform:{bottom}}}{extra}}}")


# keyframe angles (2-link IK, solved once, see the docstring): group -> (start pose, bottom pose)
KF = {
    # squat: shin 3 -> 30, thigh -5 -> -105 (knee 175 -> 75), torso 2 -> 110, arm 0 -> -125
    "sq-shin": ("rotate(3deg)", "rotate(30deg)"), "sq-thigh": ("rotate(-5deg)", "rotate(-105deg)"),
    "sq-torso": ("rotate(2deg)", "rotate(110deg)"), "sq-arm": ("rotate(0deg)", "rotate(-125deg)"),
    # deadlift (conventional start): shin 0 -> 6.8, thigh 0 -> -83.9, torso 0 -> 142.1, arm 0 -> -65
    "dl-shin": ("rotate(0deg)", "rotate(6.8deg)"), "dl-thigh": ("rotate(0deg)", "rotate(-83.9deg)"),
    "dl-torso": ("rotate(0deg)", "rotate(142.1deg)"), "dl-arm": ("rotate(0deg)", "rotate(-65deg)"),
    # lunge: hip down 48; front thigh -41.4 -> -89.9, shin 24.2 -> 92.5; back thigh 16.9 -> -0.8, shin 27 -> 92.5
    "lu-hip": ("translateY(0)", "translateY(48px)"), "lu-ft": ("rotate(-41.4deg)", "rotate(-89.9deg)"),
    "lu-fs": ("rotate(24.2deg)", "rotate(92.5deg)"), "lu-bt": ("rotate(16.9deg)", "rotate(-0.8deg)"),
    "lu-bs": ("rotate(27deg)", "rotate(92.5deg)"),
    # push-up: body -18 -> -8 around the feet, upper arm 18 -> 80.8, forearm 0 -> -120.2
    "pu-body": ("rotate(-18deg)", "rotate(-8deg)"), "pu-up": ("rotate(18deg)", "rotate(80.8deg)"),
    "pu-fore": ("rotate(0deg)", "rotate(-120.2deg)"),
    # shoulder press (front): the press is UP, so the bottom pose (elbows out, forearms up) is the start (0 %)
    # and the top (arms straight) is the middle of the rep
    "sp-lu": ("rotate(-90deg)", "rotate(-30deg)"), "sp-lf": ("rotate(90deg)", "rotate(0deg)"),
    "sp-ru": ("rotate(90deg)", "rotate(30deg)"), "sp-rf": ("rotate(-90deg)", "rotate(0deg)"),
    "sp-bar": ("translateY(0)", "translateY(-22px)"),
}

FIGURE_CSS = "".join([
    ".pv-fig{display:block;overflow:visible;filter:drop-shadow(0 0 5px rgba(200,245,66,.45))}",
    ".pv-fig line{stroke:#C8F542;stroke-width:7;stroke-linecap:round}",
    ".pv-fig .j{fill:#C8F542;stroke:#0B0D10;stroke-width:2}",
    ".pv-fig .h{fill:#0B0D10;stroke:#C8F542;stroke-width:5}",
    ".pv-fig .fl{stroke:#2E333C;stroke-width:3;stroke-dasharray:2 9}",
    ".pv-fig .plate{fill:#0B0D10;stroke:#C8F542;stroke-width:5}",
    ".pv-fig .bar{stroke:#F2F4F7;stroke-width:6}",
    ".pv-fig g{transform-box:view-box;animation:var(--d) cubic-bezier(.45,0,.55,1) var(--delay) infinite both}",
    ".pv-fig.static g{animation:none}",
    "".join(f".pv-fig .{c}{{animation-name:{c}}}" for c in KF),
    "".join(_kf(c, stand, bottom) for c, (stand, bottom) in KF.items()),
])

MOTION_CSS = FIGURE_CSS + """
@property --knee{syntax:'<integer>';inherits:false;initial-value:175}
@property --n{syntax:'<integer>';inherits:false;initial-value:0}
/* sign-in stage: grid + slow scan line + figure + knee read-out */
.pv-stage{position:relative;overflow:hidden;border:1px solid #22262E;border-radius:20px;height:320px;margin-top:24px;
  background-color:#0E1116;background-image:linear-gradient(rgba(200,245,66,.06) 1px,transparent 1px),
  linear-gradient(90deg,rgba(200,245,66,.06) 1px,transparent 1px);background-size:32px 32px;
  animation:fu .6s .35s cubic-bezier(.2,.8,.2,1) both}
.pv-stage::after{content:"";position:absolute;left:0;right:0;top:0;height:90px;pointer-events:none;
  background:linear-gradient(180deg,transparent,rgba(200,245,66,.10) 85%,rgba(200,245,66,.35));
  border-bottom:1px solid rgba(200,245,66,.45);animation:scan 6s linear infinite;will-change:transform}
@keyframes scan{from{transform:translateY(-100px)}to{transform:translateY(330px)}}
@media (prefers-reduced-motion: reduce){.pv-stage::after{display:none}}
.pv-stage .pv-fig{position:absolute;left:8%;bottom:8px;height:300px;width:auto}
.pv-readout{position:absolute;right:22px;top:22px;display:flex;flex-direction:column;gap:10px;align-items:flex-end}
.pv-pill{background:#0B0D10;border:1px solid #2E333C;border-radius:999px;padding:6px 12px;font-size:12px;color:#A7AFBA;
  display:flex;gap:8px;align-items:center;letter-spacing:.5px}
.pv-pill i{width:8px;height:8px;border-radius:50%;background:#FF7A2F;display:inline-block;animation:blink 1.6s ease-in-out infinite}
@keyframes blink{50%{opacity:.25}}
.pv-knee{background:#0B0D10;border:1px solid #2E333C;border-radius:16px;padding:12px 18px;text-align:right}
.pv-knee .k{font-size:11px;font-weight:700;color:#A7AFBA;letter-spacing:1.5px}
.pv-knee .v{font-family:'Barlow Condensed';font-weight:800;font-size:64px;line-height:1;color:#C8F542;
  counter-reset:knee var(--knee);animation:knee 3.2s cubic-bezier(.45,0,.55,1) infinite both;font-variant-numeric:tabular-nums}
.pv-knee .v::before{content:counter(knee) "°";content:counter(knee) "°" / ""}
@keyframes knee{0%,12%,100%{--knee:175}50%,58%{--knee:75}}
.pv-scale{position:absolute;left:0;right:0;bottom:0;height:1px;background:#22262E}
/* hero title: word by word */
.pv-hero .w{display:inline-block;animation:word .7s cubic-bezier(.2,.8,.2,1) both}
@keyframes word{from{opacity:0;transform:translateY(.45em);filter:blur(6px)}to{opacity:1;transform:none;filter:none}}
/* marquee */
.pv-marquee{overflow:hidden;border-top:1px solid #22262E;border-bottom:1px solid #22262E;margin-top:34px;padding:12px 0;
  -webkit-mask-image:linear-gradient(90deg,transparent,#000 8%,#000 92%,transparent);
  mask-image:linear-gradient(90deg,transparent,#000 8%,#000 92%,transparent)}
.pv-marquee .track{display:flex;width:max-content;animation:marquee 28s linear infinite}
.pv-marquee span{font-family:'Barlow Condensed';font-weight:800;font-size:26px;letter-spacing:3px;color:#3A404B;
  padding:0 22px;white-space:nowrap}
.pv-marquee span b{color:#C8F542;font-weight:800;margin-left:44px}
@keyframes marquee{to{transform:translateX(-50%)}}
/* exercise cards */
.pv-ex .pv-fig{height:124px;width:100%;margin:4px 0 14px}
.pv-ex .pv-fig line:not(.fl):not(.bar){stroke-width:9}
.pv-ex .pv-fig{filter:none;transition:filter .25s}
.pv-ex:hover .pv-fig{filter:drop-shadow(0 0 7px rgba(200,245,66,.6))}
/* count-up numbers */
.pv-cnt{--n:var(--to);counter-reset:n var(--n);animation:cnt 1.1s cubic-bezier(.2,.8,.2,1) var(--cd,0s) both}
.pv-cnt::after{content:counter(n);content:counter(n) / ""}
@keyframes cnt{from{--n:0}}
.pv-sr{position:absolute!important;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
/* donut */
.pv-donut{display:flex;gap:22px;align-items:center;flex-wrap:wrap}
.pv-donut svg{width:150px;height:150px;flex:none;transform:rotate(-90deg)}
.pv-donut circle{fill:none;stroke-width:14}
.pv-donut .seg{stroke-dasharray:var(--seg) 100;animation:draw .9s cubic-bezier(.2,.8,.2,1) var(--sd) both}
@keyframes draw{from{stroke-dasharray:0 100}}
.pv-donut .mid{position:relative;width:150px;height:150px;flex:none}
.pv-donut .mid .c{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.pv-donut .mid .c b{font-family:'Barlow Condensed';font-weight:800;font-size:40px;line-height:1}
.pv-donut .mid .c small{font-size:11px;color:#A7AFBA;letter-spacing:1px;text-transform:uppercase}
.pv-donut ul{list-style:none;margin:0;padding:0;font-size:14px}
.pv-donut li{display:flex;gap:10px;align-items:center;margin-bottom:8px}
.pv-donut li i{width:12px;height:12px;border-radius:4px;display:inline-block}
.pv-donut li b{margin-left:auto;padding-left:16px}
.pv-donut li.grp{font-weight:700;color:#F2F4F7;margin-bottom:6px}
.pv-donut li.sub{padding-left:14px;color:#A7AFBA}
/* camera off: 16:9 placeholder with a whole-body frame guide */
.pv-camoff{position:relative;aspect-ratio:16/9;width:100%;background:#0E1116;border:1px solid #22262E;border-radius:20px;
  overflow:hidden;display:flex;align-items:flex-end;justify-content:center;padding-bottom:8%}
.pv-guide{position:relative;height:72%;aspect-ratio:3/4;border:2px dashed #2E333C;border-radius:14px 14px 0 0;border-bottom:none;
  display:flex;align-items:flex-end;justify-content:center}
.pv-guide.wide{height:40%;aspect-ratio:2/1}
.pv-guide .tag{position:absolute;top:-11px;left:50%;transform:translateX(-50%);background:#0E1116;padding:0 10px;
  font-size:12px;letter-spacing:.5px;color:#A7AFBA;white-space:nowrap}
.pv-guide .pv-fig{height:88%;width:auto;filter:none;opacity:.9;margin-bottom:-2px}
.pv-guide.wide .pv-fig{height:80%}
.pv-floor{position:absolute;left:6%;right:6%;bottom:14.2%;border-top:2px solid #2E333C}
.pv-camcap{position:absolute;left:24px;top:18px;display:flex;flex-direction:column;gap:2px}
.pv-camcap b{font-family:'Barlow Condensed';font-weight:800;font-size:22px;letter-spacing:1px;text-transform:uppercase}
.pv-camcap span{font-size:13px;color:#A7AFBA}
/* rep chips: only the newest one pops */
.pv-chip.new{animation:pop .2s cubic-bezier(.23,1,.32,1) both}
@keyframes pop{from{transform:scale(.9);opacity:0}}
"""


def hero_title(lines):
    """Hero heading revealed word by word. lines: list of strings (one per line)."""
    out, i = [], 0
    for line in lines:
        words = []
        for w in line.split():
            words.append(f'<span class="w" style="animation-delay:{0.12 + i * 0.09:.2f}s">{esc(w)}</span>')
            i += 1
        out.append(" ".join(words))
    return f'<div class="pv-hero" aria-label="{esc(" ".join(lines))}">{"<br>".join(out)}</div>'


def signin_stage():
    return ('<div class="pv-stage" aria-hidden="true">' + figure("squat") +
            '<div class="pv-readout"><div class="pv-pill"><i></i>LIVE · demo</div>'
            '<div class="pv-knee"><div class="k">KNEE ANGLE</div><div class="v"></div></div></div>'
            '<div class="pv-scale"></div></div>')


def marquee(names):
    items = "".join(f"<span>{esc(n.upper())}<b>•</b></span>" for n in names)
    return f'<div class="pv-marquee" aria-hidden="true"><div class="track">{items}{items}</div></div>'


def count_up(value, delay=0.0):
    """An integer that counts up from 0 (the real value stays in the text for screen readers and tests)."""
    return (f'<span class="pv-cnt" style="--to:{int(value)};--cd:{delay:.2f}s">'
            f'<span class="pv-sr">{int(value)}</span></span>')


def donut(parts, centre, label, group=None):
    """parts: [(label, count, colour)]; draws each part in turn (stroke-dasharray, pathLength 100).
    group = (title, total, n): the first n parts are listed under one heading, e.g. Clean 7 = Perfect 4 + With tips 3,
    so the legend says the same thing as the stat cards."""
    total = sum(n for _, n, _ in parts)
    segs, start, legend = [], 0.0, []
    for k, (name, n, colour) in enumerate(parts):
        share = 100 * n / total if total else 0
        if share > 0:
            segs.append(f'<circle class="seg" cx="60" cy="60" r="50" pathLength="100" stroke="{colour}" '
                        f'style="--seg:{share:.2f};--sd:{0.15 + 0.25 * k:.2f}s;stroke-dashoffset:{-start:.2f}"/>')
        start += share
        if group and k == 0:
            legend.append(f'<li class="grp">{esc(group[0])}<b>{group[1]}</b></li>')
        sub = ' class="sub"' if group and k < group[2] else ""
        legend.append(f'<li{sub}><i style="background:{colour}"></i>{esc(name)}<b>{n}</b></li>')
    ring = '<circle cx="60" cy="60" r="50" stroke="#0E1116"/>'
    return (f'<div class="pv-donut"><div class="mid"><svg viewBox="0 0 120 120" aria-hidden="true">{ring}{"".join(segs)}'
            f'</svg><div class="c"><b>{centre}</b><small>{esc(label)}</small></div></div><ul>{"".join(legend)}</ul></div>')


def camera_placeholder(exercise, view, hint):
    """16:9 camera area shown while the camera is off: the exercise's start pose (still) inside a whole-body frame
    guide, a floor line where the feet go, and the main placement hint. Inline SVG + CSS only."""
    wide = exercise == "push_up"
    return (f'<div class="pv-camoff" role="img" aria-label="Camera off. {esc(hint)}">'
            f'<div class="pv-guide{" wide" if wide else ""}"><span class="tag">Whole body inside this frame</span>'
            f'{figure(exercise, "static")}</div><div class="pv-floor"></div>'
            f'<div class="pv-camcap"><b>Camera off</b><span>{esc(view)} · {esc(hint)}</span></div></div>')
