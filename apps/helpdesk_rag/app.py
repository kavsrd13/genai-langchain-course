"""Northwind Retail HelpDesk Assistant — Final Agent + RAG Streamlit App (M7)."""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
COURSE_ROOT = APP_DIR.parent.parent
for p in (APP_DIR, COURSE_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common.llm import get_provider_info
from rag_agent import POLICIES_DIR, build_helpdesk_rag_agent

st.set_page_config(
    page_title="Northwind HelpDesk assistant (Agent + RAG)",
    page_icon=":material/smart_toy:",
)


@st.cache_resource
def load_agent():
    return build_helpdesk_rag_agent()


if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex
if "messages" not in st.session_state:
    st.session_state.messages = []


def reset_chat() -> None:
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.messages = []


agent, policy_chunks = load_agent()
policy_files = sorted(p.name for p in POLICIES_DIR.iterdir() if p.suffix.lower() in {".md", ".pdf"})

with st.sidebar:
    st.header("Northwind HelpDesk Pro")
    info = get_provider_info()
    st.caption(f"Provider: `{info['provider']}` | Indexed chunks: `{len(policy_chunks)}`")
    st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=reset_chat)
    with st.expander("Indexed policy documents", on_change="rerun") as exp:
        if exp.open:
            for fname in policy_files:
                st.caption(f"- `{fname}`")

st.title("Northwind HelpDesk assistant")
st.caption("Powered by LangChain `create_agent`, LangGraph `InMemorySaver`, and Chroma policy RAG.")

SUGGESTIONS = {
    ":material/local_shipping: Order #1042 status": "What is the status of order 1042 and when will it arrive?",
    ":material/payments: Damaged item refund": "Calculate the refund for a $120 damaged speaker returned 10 days after delivery.",
    ":material/policy: Warranty coverage": "What does Northwind's hardware warranty policy cover?",
}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if steps := msg.get("steps"):
            sec = msg.get("seconds", 1)
            with st.status(f"Thought for {sec}s", type="compact", state="complete"):
                for step in steps:
                    with st.status(step["label"], type="step", state="complete"):
                        st.markdown(step["detail"])
        st.markdown(msg["content"])

prompt = st.chat_input("Ask about orders, refunds, or Northwind policies...")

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

    t0 = time.perf_counter()
    with st.chat_message("assistant"):
        result = agent.invoke(
            {"messages": [("user", prompt)]},
            config={"configurable": {"thread_id": st.session_state.thread_id}},
        )
        # Extract tool call / observation steps from latest turn
        all_msgs = result["messages"]
        last_human_idx = max(i for i, m in enumerate(all_msgs) if m.type == "human")
        turn_msgs = all_msgs[last_human_idx + 1 :]
        steps = []
        for m in turn_msgs:
            if getattr(m, "tool_calls", None):
                for tc in m.tool_calls:
                    steps.append({"label": f"Called {tc['name']}", "detail": f"Arguments: `{tc['args']}`"})
            elif m.type == "tool":
                steps.append({"label": f"Result from {m.name}", "detail": str(m.content)})

        elapsed = max(1, round(time.perf_counter() - t0))
        if steps:
            with st.status(f"Used {len(steps)} tool step(s) ({elapsed}s)", type="compact", state="complete"):
                for step in steps:
                    with st.status(step["label"], type="step", state="complete"):
                        st.markdown(step["detail"])

        reply = str(all_msgs[-1].content)
        st.markdown(reply)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "steps": steps, "seconds": elapsed}
    )
