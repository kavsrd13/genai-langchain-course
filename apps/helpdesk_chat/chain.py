"""LangChain LCEL chain + RunnableWithMessageHistory for the M5 HelpDesk Chat app."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

COURSE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(COURSE_ROOT) not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT))

from common.llm import get_llm

SYSTEM_PROMPT = (
    "You are a helpful, polite Northwind Retail HelpDesk Assistant. "
    "Answer customer questions clearly and concisely. Remember the customer's name "
    "and order details mentioned earlier in this conversation."
)


def build_helpdesk_chain(store: dict[str, InMemoryChatMessageHistory]):
    """Build an LCEL HelpDesk chat runnable with per-session message history."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )
    llm = get_llm(temperature=0.0)
    chain = prompt | llm | StrOutputParser()

    def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    return RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )
