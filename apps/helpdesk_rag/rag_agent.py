"""Policy RAG retriever + LangChain agent for the final M7 HelpDesk Assistant."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver

COURSE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(COURSE_ROOT) not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT))

from common.llm import get_embeddings, get_llm
from common.tools import calculate_refund, get_order_status, search_faq

POLICIES_DIR = COURSE_ROOT / "data" / "policies"


def load_policy_documents(policies_dir: Path = POLICIES_DIR) -> list[Document]:
    """Load all .md and .pdf policy files from ``policies_dir`` with clean filename metadata."""
    docs: list[Document] = []
    for path in sorted(policies_dir.iterdir()):
        if path.suffix.lower() == ".md":
            loaded = TextLoader(str(path), encoding="utf-8").load()
        elif path.suffix.lower() == ".pdf":
            loaded = PyPDFLoader(str(path)).load()
        else:
            continue
        for doc in loaded:
            doc.metadata["source_file"] = path.name
        docs.extend(loaded)
    return docs


def build_policy_retriever(chunk_size: int = 450, chunk_overlap: int = 60, k: int = 3):
    """Split Northwind policies and build an in-memory Chroma retriever."""
    raw_docs = load_policy_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(raw_docs)
    for idx, ch in enumerate(chunks):
        ch.metadata["chunk_id"] = idx
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings("local"),
        collection_name="northwind_policies_app",
    )
    return vectorstore.as_retriever(search_kwargs={"k": k}), chunks


def build_helpdesk_rag_agent():
    """Create the final HelpDesk agent with Order, Refund, FAQ, and Policy RAG tools + memory."""
    retriever, chunks = build_policy_retriever()

    @tool
    def search_policies(query: str) -> str:
        """Search Northwind Retail official policy documents (returns, shipping, warranty, privacy, HR, IT) with citations."""
        docs = retriever.invoke(query)
        if not docs:
            return "No matching policy excerpts found."
        formatted = []
        for d in docs:
            src = d.metadata.get("source_file", "policy")
            cid = d.metadata.get("chunk_id", "?")
            formatted.append(f"[{src} | chunk {cid}] {d.page_content.strip()}")
        return "\n\n".join(formatted)

    system_prompt = (
        "You are the Northwind Retail HelpDesk Assistant. Use tools to check live orders "
        "(get_order_status), compute refunds (calculate_refund), check quick FAQs (search_faq), "
        "or cite official company policy documents (search_policies). Always include the cited "
        "policy filename when answering policy questions, and say 'I don't know' if no tool or "
        "policy supports the answer."
    )
    agent = create_agent(
        model=get_llm(temperature=0.0),
        tools=[get_order_status, calculate_refund, search_faq, search_policies],
        system_prompt=system_prompt,
        checkpointer=InMemorySaver(),
    )
    return agent, chunks
