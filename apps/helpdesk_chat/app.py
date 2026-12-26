"""Northwind Retail HelpDesk Chat — Module 5 Streamlit App (LCEL + Memory)."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
COURSE_ROOT = APP_DIR.parent.parent
for p in (APP_DIR, COURSE_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from chain import build_helpdesk_chain
from common.llm import get_provider_info

st.set_page_config(
    page_title="Northwind HelpDesk chat",
    page_icon=":material/support_agent:",
)

if "history_store" not in st.session_state:
    st.session_state.history_store = {}
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
if "messages" not in st.session_state:
    st.session_state.messages = []


def reset_chat() -> None:
    st.session_state.session_id = uuid.uuid4().hex
    st.session_state.messages = []


with st.sidebar:
    st.header("Northwind HelpDesk")
    info = get_provider_info()
    st.caption(f"Provider: `{info['provider']}` | Session: `{st.session_state.session_id[:8]}`")
    st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=reset_chat)
    st.markdown(
        "**Module 5 milestone**\n"
        "- LCEL (`prompt | llm | parser`)\n"
        "- Per-session memory via `RunnableWithMessageHistory`"
    )

st.title("Northwind Retail HelpDesk chat")
st.caption("Ask about orders, returns, or introduce yourself to test multi-turn memory.")

SUGGESTIONS = {
    ":material/person: Introduce yourself": "Hi, my name is Maya and I am checking on order #1042.",
    ":material/history: Test memory": "Do you remember my name and order number?",
    ":material/assignment_return: Return window": "What is Northwind's standard return policy?",
}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask Northwind HelpDesk anything...")

if not st.session_state.messages:
    suggestions_slot = st.empty()
    picked = suggestions_slot.pills(
        "Try asking",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
    )
    if picked and not prompt:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions_slot.empty()

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    chain_with_history = build_helpdesk_chain(st.session_state.history_store)
    with st.chat_message("assistant"):
        reply = chain_with_history.invoke(
            {"input": prompt},
            config={"configurable": {"session_id": st.session_state.session_id}},
        )
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
