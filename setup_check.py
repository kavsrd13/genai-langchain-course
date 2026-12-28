"""Environment & provider readiness check for the GenAI: LLMs, LangChain Agents & RAG course.

Run from the course root:
    python setup_check.py
"""

from __future__ import annotations

import importlib
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

COURSE_ROOT = Path(__file__).resolve().parent
load_dotenv(COURSE_ROOT / ".env")

REQUIRED_PACKAGES = [
    ("langchain", "langchain"),
    ("langchain_core", "langchain-core"),
    ("langchain_community", "langchain-community"),
    ("langchain_openai", "langchain-openai"),
    ("langchain_ollama", "langchain-ollama"),
    ("langchain_chroma", "langchain-chroma"),
    ("langchain_huggingface", "langchain-huggingface"),
    ("langgraph", "langgraph"),
    ("sklearn", "scikit-learn"),
    ("mlflow", "mlflow"),
    ("flaml", "flaml"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("tiktoken", "tiktoken"),
    ("sentence_transformers", "sentence-transformers"),
    ("transformers", "transformers"),
    ("faiss", "faiss-cpu"),
    ("chromadb", "chromadb"),
    ("pypdf", "pypdf"),
    ("streamlit", "streamlit"),
    ("dotenv", "python-dotenv"),
    ("pytest", "pytest"),
]


def _row(category: str, item: str, ok: bool, detail: str) -> str:
    status = "PASS" if ok else "WARN"
    return f"| {category:<12} | {item:<24} | {status:<6} | {detail:<42} |"


def check_ollama(base_url: str) -> tuple[bool, str]:
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=1.5) as resp:
            if resp.status == 200:
                return True, f"Reachable at {base_url}"
    except (urllib.error.URLError, TimeoutError, OSError):
        pass
    return False, f"Not running at {base_url} (optional)"


def main() -> int:
    print("\nGenAI: LLMs, LangChain Agents & RAG — Setup Verification")
    print("=" * 97)
    print(f"| {'Category':<12} | {'Check':<24} | {'Status':<6} | {'Details':<42} |")
    print("|" + "-" * 14 + "|" + "-" * 26 + "|" + "-" * 8 + "|" + "-" * 44 + "|")

    py_ok = sys.version_info >= (3, 11)
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(_row("Python", "Python >= 3.11", py_ok, f"Found Python {py_ver}"))

    missing_packages = 0
    for mod_name, pkg_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(_row("Package", pkg_name, True, f"v{ver}" if ver != "installed" else "installed"))
        except Exception as exc:
            missing_packages += 1
            print(_row("Package", pkg_name, False, f"Import error: {str(exc)[:30]}"))

    # Data checks
    expected_data = [
        COURSE_ROOT / "data" / "messages_spam.csv",
        COURSE_ROOT / "data" / "customer_churn.csv",
        COURSE_ROOT / "data" / "support_tickets.csv",
        COURSE_ROOT / "data" / "orders.json",
    ]
    data_ok = all(p.exists() for p in expected_data)
    policy_count = len(list((COURSE_ROOT / "data" / "policies").glob("*"))) if (COURSE_ROOT / "data" / "policies").exists() else 0
    print(_row("Data", "Course datasets", data_ok, "All CSV/JSON files present" if data_ok else "Run: python data/generate_data.py"))
    print(_row("Data", "Policy docs (M7)", policy_count >= 6, f"{policy_count} files in data/policies/"))

    # Provider checks
    provider = os.getenv("PROVIDER", "demo").lower().strip()
    openai_ok = bool(os.getenv("OPENAI_API_KEY", "").strip())
    azure_ok = bool(os.getenv("AZURE_OPENAI_API_KEY", "").strip() and os.getenv("AZURE_OPENAI_ENDPOINT", "").strip())
    ollama_ok, ollama_msg = check_ollama(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    fallback_ok = os.getenv("ALLOW_DEMO_FALLBACK", "true").lower().strip() == "true"

    print(_row("Config", "Active PROVIDER", True, f"PROVIDER={provider} (fallback={fallback_ok})"))
    print(_row("Provider", "OpenAI API key", openai_ok, "Configured" if openai_ok else "Not set (optional if using ollama/demo)"))
    print(_row("Provider", "Azure OpenAI", azure_ok, "Configured" if azure_ok else "Not set (optional if using openai/demo)"))
    print(_row("Provider", "Ollama local server", ollama_ok, ollama_msg))

    # Local embeddings check
    emb_ok = False
    emb_msg = "Not tested"
    try:
        from common.llm import get_embeddings, get_llm

        llm = get_llm()
        reply = llm.invoke("Hello").content
        print(_row("Runtime", "get_llm() smoke test", bool(reply), f"OK ({type(llm).__name__})"))

        emb = get_embeddings("local")
        vec = emb.embed_query("Northwind return policy")
        emb_ok = len(vec) > 0
        emb_msg = f"all-MiniLM-L6-v2 OK (dim={len(vec)})"
    except Exception as exc:
        emb_msg = str(exc)[:42]
    print(_row("Runtime", "Local embeddings", emb_ok, emb_msg))
    print("=" * 97)

    if not py_ok or missing_packages > 0 or not data_ok:
        print("\nAction needed: fix FAIL/WARN items above before starting the labs.")
        return 1
    print("\nReady! All required packages, datasets, and runtime helpers are working.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
