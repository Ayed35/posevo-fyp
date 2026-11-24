"""POSEVO: the Streamlit app. Runs LOCALLY:  streamlit run app.py
This file only routes: it finds the signed-in user, asks db.can_open() whether that user may see the
requested page, and draws it. Screens: ui_account.py (sign in, password, progress, account),
ui_workout.py (choose exercise, setup + body check, live workout, summary), ui_admin.py (admin).
Privacy: camera frames stay in memory on this machine (decision 31); usage statistics are off
(.streamlit/config.toml); accounts and set numbers are in a local SQLite file (decisions 27-29)."""
import streamlit as st

st.set_page_config(page_title="Posevo", page_icon="static/favicon.png", layout="wide",
                   initial_sidebar_state="collapsed")

from db import can_open  # noqa: E402
from ui_account import page_account, page_change_password, page_progress, page_signin  # noqa: E402
from ui_admin import page_admin_progress, page_admin_settings, page_admin_users  # noqa: E402
from ui_common import CSS, current_user, page_fade, store, top_bar  # noqa: E402
from ui_workout import page_home, page_summary, page_workout  # noqa: E402

PAGES = {"home": page_home, "workout": page_workout, "summary": page_summary, "progress": page_progress,
         "account": page_account, "admin_users": page_admin_users, "admin_settings": page_admin_settings,
         "admin_progress": page_admin_progress}
NO_BAR = {"workout"}

st.markdown(CSS, unsafe_allow_html=True)
store()                                   # opens the database and applies the admin's message edits
user = current_user()
page = st.session_state.get("page", "signin")

page_fade("signin" if user is None else "password" if user.must_change else page)
if user is None:
    page_signin()
elif user.must_change:
    page_change_password(user)
elif page not in PAGES or not can_open(user, page):
    st.session_state.page = "admin_users" if user.is_admin else "home"
    top_bar(user, None)
    st.error("You do not have access to that page.")
else:
    if page not in NO_BAR:
        top_bar(user, page)
    PAGES[page](user)
