"""Checks for Lab L5.3: Streamlit HelpDesk Chat App."""

from checks.nb_helper import load_lab_namespace


def test_l5_3_streamlit_app():
    ns = load_lab_namespace("L5_3_streamlit_helpdesk_app.ipynb")
    at = ns.get("at")
    assert at is not None, "at (AppTest) must be initialized and run"
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
    assert len(at.chat_message) >= 2, "Expected at least user + assistant chat messages"
    assert len(str(ns.get("assistant_text", "")).strip()) > 0
