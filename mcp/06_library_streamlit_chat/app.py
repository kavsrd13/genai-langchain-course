"""Library Assistant — Streamlit chat app with MCP-powered UI widgets.

Demonstrates MCP Apps concept: instead of plain text, the agent renders
interactive Streamlit widgets (selectbox, form) directly inside the chat.

Run:
    # Terminal 1 — start the MCP server
    python server.py

    # Terminal 2 — start the Streamlit app
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st
import mcp_client
import agent

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="📚 Library Assistant",
    page_icon="📚",
    layout="wide",
)

# ── Intent detection ─────────────────────────────────────────────────────────
LIST_KEYWORDS    = ["list", "show all", "all books", "catalog", "browse", "what books", "display books", "books available", "see books"]
SEARCH_KEYWORDS  = ["search", "find book", "looking for", "books about", "books on"]
BORROW_KEYWORDS  = ["borrow", "take out", "check out", "i want book"]
RETURN_KEYWORDS  = ["return", "give back", "bring back"]
LOANS_KEYWORDS   = ["my loans", "my books", "borrowed by", "loan history", "what did i borrow"]
AVAIL_KEYWORDS   = ["available", "in stock", "copies left", "is book"]
RECOMMEND_KEYWORDS = ["recommend", "suggest books", "suggest a book", "reading plan"]


def detect_intent(msg: str) -> str:
    m = msg.lower()
    if any(k in m for k in RECOMMEND_KEYWORDS): return "recommend_books"
    if any(k in m for k in LIST_KEYWORDS):   return "list_books"
    if any(k in m for k in SEARCH_KEYWORDS): return "search_books"
    if any(k in m for k in BORROW_KEYWORDS): return "borrow_book"
    if any(k in m for k in RETURN_KEYWORDS): return "return_book"
    if any(k in m for k in LOANS_KEYWORDS):  return "member_loans"
    if any(k in m for k in AVAIL_KEYWORDS):  return "check_availability"
    return "chat"


# ── Widget renderers (called both on first display and on every rerun) ────────

def render_book_list_widget(books: list[dict], widget_key: str) -> None:
    """Selectbox widget — user picks a book and sees its details."""
    st.markdown("Here are all the books in our library. **Select one to see details:**")

    options = ["-- Pick a book --"] + [
        f"[{b['book_id']}] {b['title']}  ·  {b['author']}  ·  {b['category']}"
        for b in books
    ]
    selected = st.selectbox("📖 Book catalog", options, key=widget_key, label_visibility="collapsed")

    if selected != "-- Pick a book --":
        book_id = int(selected.split("]")[0].replace("[", "").strip())
        book = next(b for b in books if b["book_id"] == book_id)

        col1, col2, col3 = st.columns(3)
        col1.metric("Category", book["category"])
        col2.metric("Available copies", book["available_copies"])
        col3.metric("Book ID", book["book_id"])

        avail_color = "green" if book["available_copies"] > 0 else "red"
        avail_label = "✅ Available" if book["available_copies"] > 0 else "❌ Unavailable"
        st.markdown(
            f"""<div style="background:#1e2a3a;border:1px solid #2d4a7a;border-radius:10px;padding:1rem;margin-top:0.5rem">
            <b style="font-size:1.1rem">{book['title']}</b><br/>
            <span style="color:#a0aec0">by {book['author']}</span><br/><br/>
            <span style="color:{avail_color}">{avail_label}</span>
            </div>""",
            unsafe_allow_html=True,
        )


def render_search_widget(widget_key: str) -> None:
    """Inline search form rendered inside the chat bubble."""
    st.markdown("What would you like to search for?")
    col1, col2 = st.columns([3, 1])
    kw = col1.text_input("Keyword", key=f"{widget_key}_kw", placeholder="e.g. python, fiction, Gupta", label_visibility="collapsed")
    search_clicked = col2.button("🔍 Search", key=f"{widget_key}_btn")

    if search_clicked and kw.strip():
        with st.spinner("Calling MCP tool `search_books`…"):
            result = mcp_client.search_books(kw.strip())
        st.code(result, language="")


def render_borrow_widget(widget_key: str) -> None:
    """Borrow form rendered inside the chat bubble."""
    st.markdown("Fill in the details to borrow a book:")
    col1, col2, col3 = st.columns([2, 2, 1])
    book_id   = col1.number_input("Book ID",   min_value=1, step=1, key=f"{widget_key}_bid")
    member_id = col2.number_input("Member ID", min_value=1, step=1, key=f"{widget_key}_mid")
    borrow_clicked = col3.button("➕ Borrow", key=f"{widget_key}_btn")

    if borrow_clicked:
        with st.spinner("Calling MCP tool `borrow_book`…"):
            result = mcp_client.borrow_book(int(book_id), int(member_id))
        st.success(result) if "✅" in result else st.error(result)


def render_return_widget(widget_key: str) -> None:
    """Return form rendered inside the chat bubble."""
    st.markdown("Fill in the details to return a book:")
    col1, col2, col3 = st.columns([2, 2, 1])
    book_id   = col1.number_input("Book ID",   min_value=1, step=1, key=f"{widget_key}_bid")
    member_id = col2.number_input("Member ID", min_value=1, step=1, key=f"{widget_key}_mid")
    return_clicked = col3.button("↩️ Return", key=f"{widget_key}_btn")

    if return_clicked:
        with st.spinner("Calling MCP tool `return_book`…"):
            result = mcp_client.return_book(int(book_id), int(member_id))
        st.success(result) if "✅" in result else st.error(result)


def render_loans_widget(widget_key: str) -> None:
    """Member loans lookup rendered inside the chat bubble."""
    st.markdown("Enter your Member ID to see your loans:")
    col1, col2 = st.columns([2, 1])
    member_id = col1.number_input("Member ID", min_value=1, step=1, key=f"{widget_key}_mid")
    lookup_clicked = col2.button("👤 View Loans", key=f"{widget_key}_btn")

    if lookup_clicked:
        with st.spinner("Calling MCP tool `get_member_loans`…"):
            result = mcp_client.get_member_loans(int(member_id))
        st.code(result, language="")


# ── Session state ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "msg_counter" not in st.session_state:
    st.session_state.msg_counter = 0
if "server_ok" not in st.session_state:
    st.session_state.server_ok = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📚 Library Assistant")
    st.markdown("**MCP Apps Demo** — widgets rendered live inside the chat.")

    st.divider()
    st.markdown("### How to run")
    st.code("# Terminal 1\npython server.py", language="bash")
    st.code("# Terminal 2\nstreamlit run app.py", language="bash")

    st.divider()
    st.markdown("### Try asking")
    examples = [
        "List all books",
        "Search for Python books",
        "Recommend me books on Python",
        "Borrow a book",
        "Return a book",
        "Show loans for member 1",
        "Is book 3 available?",
        "What programming books do you have?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True, key=f"ex_{ex}"):
            st.session_state._inject_prompt = ex

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.msg_counter = 0
        st.rerun()

    # Server status
    st.divider()
    if st.button("🔄 Check server", use_container_width=True):
        st.session_state.server_ok = mcp_client.is_server_up()
    if st.session_state.server_ok is True:
        st.success("MCP server online :8013")
    elif st.session_state.server_ok is False:
        st.error("MCP server offline — run server.py first")

# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown("# 📚 Library Assistant")
st.caption("Powered by MCP · Widgets render inline when you ask about books")

st.divider()

# ── Replay all previous messages ─────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        widget = msg.get("widget")
        if widget:
            wtype = widget["type"]
            wkey  = widget["key"]
            if wtype == "book_list":
                render_book_list_widget(widget["books"], wkey)
            elif wtype == "search":
                render_search_widget(wkey)
            elif wtype == "borrow":
                render_borrow_widget(wkey)
            elif wtype == "return":
                render_return_widget(wkey)
            elif wtype == "loans":
                render_loans_widget(wkey)
        else:
            st.markdown(msg["content"])
            if msg.get("mcp_activity"):
                st.caption(" · ".join(msg["mcp_activity"]))


# ── Handle example button injection ──────────────────────────────────────────
injected = st.session_state.pop("_inject_prompt", None)

# ── Chat input ────────────────────────────────────────────────────────────────
prompt = st.chat_input("Ask about books, borrow/return, or just chat…") or injected

if prompt:
    # Add and display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    intent = detect_intent(prompt)
    msg_id = st.session_state.msg_counter
    st.session_state.msg_counter += 1
    wkey = f"w_{msg_id}"

    with st.chat_message("assistant"):

        if intent == "recommend_books":
            with st.spinner("Using the MCP recommendation prompt…"):
                try:
                    reply, activity = agent.recommend_books(prompt)
                    st.markdown(reply)
                    st.caption(" · ".join(activity))
                    st.session_state.messages.append({
                        "role": "assistant", "content": reply, "mcp_activity": activity,
                    })
                except Exception as e:
                    st.error(f"Recommendation failed: {e}")
                    st.session_state.messages.append({
                        "role": "assistant", "content": f"⚠️ Recommendation failed: {e}",
                    })

        elif intent == "list_books":
            with st.spinner("Fetching books from MCP server…"):
                try:
                    books = mcp_client.get_all_books()
                    render_book_list_widget(books, wkey)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": "",
                        "widget": {"type": "book_list", "books": books, "key": wkey},
                    })
                except Exception as e:
                    st.error(f"Could not reach MCP server: {e}\n\nMake sure `python server.py` is running.")
                    st.session_state.messages.append({"role": "assistant", "content": f"⚠️ MCP server error: {e}"})

        elif intent == "search_books":
            render_search_widget(wkey)
            st.session_state.messages.append({
                "role": "assistant",
                "content": "",
                "widget": {"type": "search", "key": wkey},
            })

        elif intent == "borrow_book":
            render_borrow_widget(wkey)
            st.session_state.messages.append({
                "role": "assistant",
                "content": "",
                "widget": {"type": "borrow", "key": wkey},
            })

        elif intent == "return_book":
            render_return_widget(wkey)
            st.session_state.messages.append({
                "role": "assistant",
                "content": "",
                "widget": {"type": "return", "key": wkey},
            })

        elif intent == "member_loans":
            render_loans_widget(wkey)
            st.session_state.messages.append({
                "role": "assistant",
                "content": "",
                "widget": {"type": "loans", "key": wkey},
            })

        elif intent == "check_availability":
            with st.spinner("Calling MCP tool `check_availability`…"):
                try:
                    # Extract a number from the prompt if present
                    import re
                    nums = re.findall(r"\d+", prompt)
                    if nums:
                        result = mcp_client.check_availability(int(nums[0]))
                    else:
                        result = "Please mention a book ID number, e.g. 'Is book 3 available?'"
                    st.markdown(result)
                    st.session_state.messages.append({"role": "assistant", "content": result})
                except Exception as e:
                    st.error(f"MCP error: {e}")
                    st.session_state.messages.append({"role": "assistant", "content": f"⚠️ {e}"})

        else:
            # General chat — call LLM agent
            with st.spinner("Thinking…"):
                try:
                    reply = agent.chat(prompt, st.session_state.messages)
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                except Exception as e:
                    fallback = "I'm your library assistant. Try asking me to **list all books**, **search**, **borrow**, or **return** a book!"
                    st.markdown(fallback)
                    st.session_state.messages.append({"role": "assistant", "content": fallback})
