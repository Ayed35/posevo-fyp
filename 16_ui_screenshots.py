"""Screenshots of every POSEVO screen with Playwright (design/screens_v3/), plus UI checks:
- offline: every request that does not go to localhost is blocked and listed (fonts must be local);
- no Deploy button / developer menu (client.toolbarMode = "minimal");
- Inter is the font of Streamlit's own widgets;
- prefers-reduced-motion: no running animation;
- no entrance animation is replayed by a rerun of the same page (no blinking);
- no button label is cut off (text wider than the button);
- an exercise card opens the workout when the card itself (not only its button) is clicked.
Needs a running app on a TEST database (never outputs/posevo.db), e.g.
  POSEVO_DB=/tmp/shots.db streamlit run app.py --server.port 8502
and, for the summary screen (it needs a finished set, so it cannot be reached without a camera), a preview
script that calls ui_workout.page_summary with sample numbers on port 8503.
Usage: python 16_ui_screenshots.py <user> <user password> <admin> <admin password>
Dev tool only: pip install playwright && python -m playwright install chromium"""
import sys
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "design" / "screens_v3"
APP, SUMMARY = "http://localhost:8502", "http://localhost:8503"
SETTLE_MS = 2600          # entrance animations are done after ~1.5 s


def offline_guard(page, blocked):
    def handle(route):
        host = urlparse(route.request.url).hostname
        if host in ("localhost", "127.0.0.1"):
            route.continue_()
        else:
            blocked.append(route.request.url)
            route.abort()
    page.route("**/*", handle)


def wait_text(page, text):
    page.get_by_text(text, exact=False).first.wait_for(timeout=30000)
    page.wait_for_timeout(SETTLE_MS)


def shot(page, name):
    OUT.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
    print("saved", name)


def sign_in(page, user, pw):
    page.get_by_label("Username").first.fill(user)
    page.get_by_label("Password").first.fill(pw)
    page.get_by_role("button", name="Sign in").click()


def nav(page, label, text):
    page.get_by_role("button", name=label, exact=True).first.click()
    wait_text(page, text)


def cut_labels(page):
    """Visible buttons whose label is wider than the button (shown with an ellipsis)."""
    return page.evaluate("""() => [...document.querySelectorAll('button')].filter(b => b.offsetParent !== null)
        .filter(b => [...b.querySelectorAll('p, span, div')].some(e => e.scrollWidth > e.clientWidth + 1))
        .map(b => b.innerText.trim())""")


def running_animations(page):
    return page.evaluate("() => document.getAnimations().filter(a => a.playState === 'running').length")


def main(user, user_pw, admin, admin_pw):
    blocked, errors = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1440, "height": 1250}, device_scale_factor=1)
        page = ctx.new_page()
        offline_guard(page, blocked)
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

        page.goto(APP)
        wait_text(page, "while you move")
        shot(page, "01_sign_in")
        normal_running = running_animations(page)
        print("deploy button:", page.locator('[data-testid="stAppDeployButton"]').count(),
              "| main menu visible:", page.locator('[data-testid="stMainMenu"]').is_visible()
              if page.locator('[data-testid="stMainMenu"]').count() else False)
        print("font of a button:", page.evaluate(
            "() => getComputedStyle(document.querySelector('button')).fontFamily"))
        print("fonts loaded:", page.evaluate(
            "async () => { await document.fonts.ready; return [...document.fonts].filter(f => f.status === 'loaded')"
            ".map(f => f.family + ' ' + f.weight) }"))
        # rerun of the same page (wrong password): the hero must not replay its entrance
        hero = page.locator(".pv-hero .w").first
        hero.evaluate("el => el.dataset.mark = '1'")
        sign_in(page, user, "wrong-password-1")
        page.get_by_text("Wrong username or password").wait_for()
        page.wait_for_timeout(400)
        same = page.locator(".pv-hero .w").first.evaluate("el => el.dataset.mark === '1'")
        replay = page.locator(".pv-hero .w").first.evaluate(
            "el => el.getAnimations().some(a => a.playState === 'running')")
        print("rerun keeps the hero element:", same, "| hero entrance replayed:", replay)

        sign_in(page, user, user_pw)
        wait_text(page, "Pick your exercise")
        shot(page, "02_choose_exercise")
        print("cut-off labels (home):", cut_labels(page) or "none")
        page.locator(".st-key-excard-deadlift").hover()
        page.wait_for_timeout(500)
        shot(page, "03_choose_exercise_hover")

        page.locator(".st-key-excard-squat .pv-tag").click(force=True)      # the card, not the button
        wait_text(page, "Set up your camera")
        shot(page, "04_workout_no_camera")
        page.get_by_role("button", name="← Back to exercises").click()
        wait_text(page, "Pick your exercise")

        nav(page, "My progress", "Recent sessions")
        shot(page, "06_my_progress")
        nav(page, "Account", "My data")
        shot(page, "07_account")
        print("cut-off labels (account):", cut_labels(page) or "none")
        page.get_by_role("button", name="Sign out").click()
        wait_text(page, "while you move")

        sign_in(page, admin, admin_pw)
        wait_text(page, "Accounts on this device")
        shot(page, "08_admin_users")
        print("cut-off labels (admin users):", cut_labels(page) or "none")
        page.locator('[class*="st-key-manage-"] button').first.click()
        page.get_by_role("button", name="Reset password").wait_for()
        page.wait_for_timeout(400)
        shot(page, "08b_admin_users_manage")
        page.get_by_role("button", name="Progress").click()
        wait_text(page, "workout numbers only")
        shot(page, "09_admin_user_progress")
        page.get_by_role("button", name="← Back to users").click()
        wait_text(page, "Accounts on this device")
        nav(page, "Settings", "Feedback messages")
        shot(page, "10_admin_exercises_messages")

        page.goto(SUMMARY)
        wait_text(page, "Rep quality")
        shot(page, "05_summary")
        print("summary count-up final values:", page.evaluate(
            "() => [...document.querySelectorAll('.pv-cnt')].map(e => getComputedStyle(e).getPropertyValue('--n'))"))

        # reduced motion: nothing may move
        rm = browser.new_context(viewport={"width": 1440, "height": 1250}, reduced_motion="reduce")
        rp = rm.new_page()
        offline_guard(rp, blocked)
        rp.goto(APP)
        wait_text(rp, "while you move")
        print("running animations on sign-in: normal", normal_running, "| reduced motion", running_animations(rp))
        shot(rp, "01b_sign_in_reduced_motion")
        browser.close()
    print("blocked external requests:", blocked or "none")
    print("console errors:", errors or "none")


if __name__ == "__main__":
    main(*sys.argv[1:5])
