"""Build M7 RAG instructor demos and student starter/solution notebooks."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.nb_utils import BOOTSTRAP_CODE, lab_check_cell, save_notebook


def build_m7_demos() -> list[Path]:
    created: list[Path] = []

    # D7.1 Without RAG vs With RAG
    created.append(save_notebook(
        ROOT / "demos/M7_rag/D7_1_no_rag_vs_rag.ipynb",
        [
            ("markdown", "# Demo D7.1: Without RAG vs With RAG on Company Policy\n\n"
             "Ask a Northwind-specific question (`\"What is Northwind Retail's restocking fee for returns between 31 and 45 days?\"`) "
             "with and without retrieving `data/policies/returns_policy.md`."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from common.llm import get_embeddings, get_llm

llm = get_llm(temperature=0.0)
question = "What is Northwind Retail's restocking fee for returns between 31 and 45 days?"

print("--- 1. Without RAG (LLM alone, with strict context rule) ---")
no_rag_prompt = (
    "Answer ONLY using verified Northwind policy context you were given. "
    "If you were not given any policy context, reply 'I don't know'.\\n"
    f"Context: (none provided)\\nQuestion: {question}"
)
print(llm.invoke(no_rag_prompt).content)

print("\\n--- 2. With RAG (retrieved from returns_policy.md) ---")
docs = TextLoader(str(COURSE_ROOT / "data/policies/returns_policy.md"), encoding="utf-8").load()
chunks = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50).split_documents(docs)
db = FAISS.from_documents(chunks, get_embeddings("local"))
hits = db.similarity_search(question, k=2)
context = "\\n\\n".join(f"[returns_policy.md] {d.page_content}" for d in hits)

rag_prompt = (
    "Answer ONLY using the Context below and cite the source filename. "
    "If missing, say 'I don't know'.\\n\\n"
    f"Context:\\n{context}\\n\\nQuestion: {question}"
)
print("Retrieved snippet:", hits[0].page_content[:180].replace("\\n", " "), "...")
print("RAG Answer:", llm.invoke(rag_prompt).content)'''),
        ],
    ))

    # D7.2 Load PDFs/Markdown & Split with RecursiveCharacterTextSplitter
    created.append(save_notebook(
        ROOT / "demos/M7_rag/D7_2_loaders_and_splitting.ipynb",
        [
            ("markdown", "# Demo D7.2: Loading PDF + Markdown Policy Docs & Chunk Splitting\n\n"
             "Load all 7 Northwind Retail policy documents (`.md` + `.pdf`) from `data/policies/`, split them with "
             "`RecursiveCharacterTextSplitter`, and inspect chunk counts and character lengths."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import pandas as pd
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

policies_dir = COURSE_ROOT / "data" / "policies"
raw_docs = []
for p in sorted(policies_dir.iterdir()):
    if p.suffix.lower() == ".md":
        loaded = TextLoader(str(p), encoding="utf-8").load()
    elif p.suffix.lower() == ".pdf":
        loaded = PyPDFLoader(str(p)).load()
    else:
        continue
    for d in loaded:
        d.metadata["source_file"] = p.name
    raw_docs.extend(loaded)

print(f"Loaded {len(raw_docs)} document pages from {policies_dir}")

splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)
chunks = splitter.split_documents(raw_docs)
print(f"Split into {len(chunks)} chunks (chunk_size=400, overlap=60)")

summary_df = pd.DataFrame([
    {
        "source_file": c.metadata["source_file"],
        "chunk_idx": i,
        "chars": len(c.page_content),
        "preview": c.page_content[:70].replace("\\n", " ") + "...",
    }
    for i, c in enumerate(chunks)
])
print("Average chunk chars:", round(summary_df["chars"].mean(), 1))
summary_df.head(10)'''),
        ],
    ))

    # D7.3 FAISS vs Chroma Comparison
    created.append(save_notebook(
        ROOT / "demos/M7_rag/D7_3_faiss_vs_chroma.ipynb",
        [
            ("markdown", "# Demo D7.3: FAISS vs Chroma Vector Store Comparison\n\n"
             "Build the exact same policy index in both `FAISS` and `Chroma`, compare build time, disk persistence, "
             "and top-2 retrieval results."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import shutil
import tempfile
import time
from pathlib import Path
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from common.llm import get_embeddings

policies_dir = COURSE_ROOT / "data" / "policies"
raw_docs = []
for p in sorted(policies_dir.iterdir()):
    loader = TextLoader(str(p), encoding="utf-8") if p.suffix == ".md" else PyPDFLoader(str(p))
    for d in loader.load():
        d.metadata["source_file"] = p.name
        raw_docs.append(d)

chunks = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=60).split_documents(raw_docs)
emb = get_embeddings("local")
tmp_dir = Path(tempfile.mkdtemp(prefix="nw_vs_"))

# 1. FAISS build + save + query
t0 = time.perf_counter()
faiss_db = FAISS.from_documents(chunks, emb)
faiss_build_s = time.perf_counter() - t0
faiss_dir = tmp_dir / "faiss_index"
faiss_db.save_local(str(faiss_dir))
faiss_reloaded = FAISS.load_local(str(faiss_dir), emb, allow_dangerous_deserialization=True)

t1 = time.perf_counter()
faiss_hits = faiss_reloaded.similarity_search("How many PTO days do employees get?", k=2)
faiss_query_s = time.perf_counter() - t1

# 2. Chroma build + persist + query
t2 = time.perf_counter()
chroma_dir = tmp_dir / "chroma_db"
chroma_db = Chroma.from_documents(
    documents=chunks,
    embedding=emb,
    collection_name="nw_compare",
    persist_directory=str(chroma_dir),
)
chroma_build_s = time.perf_counter() - t2
chroma_reloaded = Chroma(collection_name="nw_compare", embedding_function=emb, persist_directory=str(chroma_dir))

t3 = time.perf_counter()
chroma_hits = chroma_reloaded.similarity_search("How many PTO days do employees get?", k=2)
chroma_query_s = time.perf_counter() - t3

print(f"FAISS : build={faiss_build_s:.3f}s | query={faiss_query_s:.4f}s | top1={faiss_hits[0].metadata['source_file']}")
print(f"Chroma: build={chroma_build_s:.3f}s | query={chroma_query_s:.4f}s | top1={chroma_hits[0].metadata['source_file']}")
shutil.rmtree(tmp_dir, ignore_errors=True)'''),
        ],
    ))

    # D7.4 RAG Chain with Source Citations and "I don't know"
    created.append(save_notebook(
        ROOT / "demos/M7_rag/D7_4_rag_citations.ipynb",
        [
            ("markdown", "# Demo D7.4: RAG Chain with Source Citations & Abstention Rule\n\n"
             "Build a clean LCEL RAG function that cites `[source_file | chunk N]` and strictly replies "
             "`\"I don't know\"` when the policy documents do not contain the answer."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from common.llm import get_embeddings, get_llm

raw_docs = []
for p in sorted((COURSE_ROOT / "data" / "policies").iterdir()):
    loader = TextLoader(str(p), encoding="utf-8") if p.suffix == ".md" else PyPDFLoader(str(p))
    for d in loader.load():
        d.metadata["source_file"] = p.name
        raw_docs.append(d)

chunks = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=60).split_documents(raw_docs)
for i, c in enumerate(chunks):
    c.metadata["chunk_id"] = i

db = Chroma.from_documents(chunks, get_embeddings("local"), collection_name="nw_citations_demo")
retriever = db.as_retriever(search_kwargs={"k": 3})
llm = get_llm(temperature=0.0)

def ask_policies(question: str) -> dict:
    docs = retriever.invoke(question)
    context = "\\n\\n".join(
        f"[{d.metadata['source_file']} | chunk {d.metadata['chunk_id']}] {d.page_content}"
        for d in docs
    )
    prompt = (
        "Answer the user question ONLY using the Context below. Cite the exact [filename] in your answer. "
        "If the answer is not in the Context, reply: I don't know based on the provided context.\\n\\n"
        f"Context:\\n{context}\\n\\nQuestion: {question}"
    )
    answer = llm.invoke(prompt).content.strip()
    citations = [f"{d.metadata['source_file']} (chunk {d.metadata['chunk_id']})" for d in docs]
    return {"question": question, "answer": answer, "citations": citations}

for q in [
    "Does Northwind sell customer personal data to advertisers?",
    "What is the minimum password length in corporate IT security?",
    "What is on the Northwind headquarters cafeteria menu on Fridays?",
]:
    res = ask_policies(q)
    print(f"Q: {res['question']}\\nA: {res['answer']}\\nCitations: {res['citations']}\\n")'''),
        ],
    ))

    # D7.5 Simple RAG Evaluation (10 Q&A pairs + Hit Rate + LLM-as-Judge)
    created.append(save_notebook(
        ROOT / "demos/M7_rag/D7_5_rag_evaluation.ipynb",
        [
            ("markdown", "# Demo D7.5: RAG Evaluation (Retrieval Hit Rate & LLM-as-Judge)\n\n"
             "Evaluate our policy RAG pipeline on 10 Northwind policy Q&A pairs using:\n"
             "1. **Retrieval Hit Rate@3**: did the expected policy document appear in the top-3 retrieved chunks?\n"
             "2. **LLM-as-Judge Groundedness**: does an LLM judge verify the answer is grounded in context?"),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import pandas as pd
from pydantic import BaseModel, Field
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from common.llm import get_embeddings, get_llm

raw_docs = []
for p in sorted((COURSE_ROOT / "data" / "policies").iterdir()):
    loader = TextLoader(str(p), encoding="utf-8") if p.suffix == ".md" else PyPDFLoader(str(p))
    for d in loader.load():
        d.metadata["source_file"] = p.name
        raw_docs.append(d)

chunks = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=60).split_documents(raw_docs)
db = Chroma.from_documents(chunks, get_embeddings("local"), collection_name="nw_eval_demo")
retriever = db.as_retriever(search_kwargs={"k": 3})
llm = get_llm(temperature=0.0)

EVAL_SET = [
    ("How many days is Northwind's standard return window?", "returns_policy.md"),
    ("What is the return shipping fee for change-of-mind returns?", "returns_policy.md"),
    ("When is standard domestic shipping free?", "shipping_policy.md"),
    ("What is the cutoff time for same-day express shipping?", "shipping_policy.md"),
    ("How long is the standard hardware warranty?", "warranty_policy.pdf"),
    ("Does the warranty cover liquid spills?", "warranty_policy.pdf"),
    ("Does Northwind sell customer personal data?", "privacy_policy.pdf"),
    ("How many PTO days do full-time employees receive?", "hr_leave_policy.md"),
    ("What is the minimum corporate password length?", "it_security_policy.pdf"),
    ("How many points per dollar do Gold Tier members earn?", "loyalty_rewards_policy.md"),
]

class JudgeScore(BaseModel):
    score: int = Field(description="Groundedness score 1-5")
    grounded: bool = Field(description="True if supported by retrieved context")
    reason: str = Field(description="Short justification")

judge = llm.with_structured_output(JudgeScore)
rows = []
for q, expected_doc in EVAL_SET:
    hits = retriever.invoke(q)
    sources = [d.metadata["source_file"] for d in hits]
    hit_ok = expected_doc in sources
    ctx = "\\n".join(f"[{d.metadata['source_file']}] {d.page_content}" for d in hits)
    ans = llm.invoke(f"Answer ONLY from Context (or say I don't know).\\nContext:\\n{ctx}\\nQuestion: {q}").content.strip()
    verdict: JudgeScore = judge.invoke(f"Judge groundedness (1-5).\\nContext: {ctx}\\nQuestion: {q}\\nAnswer: {ans}")
    rows.append({
        "question": q[:45] + "...",
        "expected_doc": expected_doc,
        "hit@3": hit_ok,
        "judge_score": verdict.score,
        "grounded": verdict.grounded,
    })

eval_df = pd.DataFrame(rows)
print(f"Retrieval Hit Rate@3: {eval_df['hit@3'].mean():.1%}")
print(f"Mean Judge Groundedness: {eval_df['judge_score'].mean():.2f}/5")
eval_df'''),
            ("markdown", "### Limits of LLM-as-Judge\n"
             "- **Self-preference / family bias:** An LLM often rates answers generated by the same model family higher.\n"
             "- **Verbosity bias:** Longer, well-formatted answers can score higher even when slightly inaccurate.\n"
             "- **Prompt sensitivity:** Small changes to the rubric change scores.\n"
             "- **Best practice:** Always pair LLM-as-judge with deterministic retrieval metrics (`Hit Rate@k`, `MRR`) and periodic human spot-checks."),
        ],
    ))

    return created


def build_m7_labs() -> list[Path]:
    created: list[Path] = []

    # L7.1 Index policy documents in Chroma
    l71_intro = (
        "# Lab L7.1: Indexing Northwind Policy Documents in Chroma\n\n"
        "- **Estimated time:** 25 minutes\n"
        "- **Objective:** Load `.md` and `.pdf` policy docs from `data/policies/`, split them into chunks, "
        "index them in Chroma, and retrieve the top 3 matches for a query.\n\n"
        "### Background\n"
        "A RAG pipeline starts offline by loading, chunking, embedding, and storing documents in a vector database "
        "so user queries retrieve relevant excerpts in milliseconds."
    )
    l71_setup = '''import tempfile
from pathlib import Path
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from common.llm import get_embeddings

POLICIES_DIR = COURSE_ROOT / "data" / "policies"'''

    l71_starter = '''# TODO 1: Load all .md and .pdf files from POLICIES_DIR (add metadata["source_file"] = path.name)
raw_docs = []

# TODO 2: Split raw_docs using RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=60)
chunks = []

# TODO 3: Index chunks in Chroma (with persist_directory) using get_embeddings("local")
chroma_dir = Path(tempfile.mkdtemp(prefix="lab_l71_"))
vectorstore = None

# TODO 4: Run similarity_search for "What is the standard return window?" with k=3
results = []'''

    l71_solution = '''raw_docs = []
for p in sorted(POLICIES_DIR.iterdir()):
    if p.suffix.lower() == ".md":
        loaded = TextLoader(str(p), encoding="utf-8").load()
    elif p.suffix.lower() == ".pdf":
        loaded = PyPDFLoader(str(p)).load()
    else:
        continue
    for d in loaded:
        d.metadata["source_file"] = p.name
    raw_docs.extend(loaded)

splitter = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=60)
chunks = splitter.split_documents(raw_docs)

chroma_dir = Path(tempfile.mkdtemp(prefix="lab_l71_"))
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=get_embeddings("local"),
    collection_name="lab_l7_1_policies",
    persist_directory=str(chroma_dir),
)

results = vectorstore.similarity_search("What is the standard return window?", k=3)
print(f"Indexed {len(chunks)} chunks. Top hit source: {results[0].metadata['source_file']}")
print(results[0].page_content[:200])'''

    l71_expected = (
        "### Expected Output\n"
        "`len(chunks) >= 7`, `vectorstore._collection.count() == len(chunks)`, and `results[0].metadata['source_file']` "
        "is `'returns_policy.md'`.\n\n"
        "### Optional Stretch\n"
        "Reload `Chroma(persist_directory=..., embedding_function=...)` in a fresh variable and verify queries still work."
    )
    for folder, body in [("starter", l71_starter), ("solutions", l71_solution)]:
        rel = f"labs/{folder}/L7_1_chroma_indexing.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l71_intro), ("code", BOOTSTRAP_CODE), ("code", l71_setup),
            ("code", body), ("markdown", l71_expected), ("code", lab_check_cell("L7_1", rel)),
        ]))

    # L7.2 RAG Q&A chain with citations
    l72_intro = (
        "# Lab L7.2: RAG Q&A Chain with Citations & Abstention\n\n"
        "- **Estimated time:** 30 minutes\n"
        "- **Objective:** Write `rag_answer(question)` that retrieves policy chunks, formats citations, "
        "and says `'I don't know'` when evidence is missing.\n\n"
        "### Background\n"
        "Grounded RAG systems combine retrieval with strict prompting so users can verify every claim against "
        "the exact source document."
    )
    l72_setup = '''from apps.helpdesk_rag.rag_agent import build_policy_retriever
from common.llm import get_llm

retriever, _ = build_policy_retriever(chunk_size=450, chunk_overlap=60, k=3)
llm = get_llm(temperature=0.0)'''

    l72_starter = '''# TODO: Implement rag_answer(question) -> dict with keys {"answer": str, "sources": list[str]}
def rag_answer(question: str) -> dict:
    # Hint: retrieve docs = retriever.invoke(question), format Context with [source_file],
    # instruct LLM to cite [filename] or say "I don't know" if absent.
    return {"answer": "", "sources": []}

policy_res = rag_answer("How long is Northwind's hardware warranty?")
unknown_res = rag_answer("What is the Northwind CEO's favorite pizza topping?")
print("Policy answer :", policy_res)
print("Unknown answer:", unknown_res)'''

    l72_solution = '''def rag_answer(question: str) -> dict:
    docs = retriever.invoke(question)
    context = "\\n\\n".join(
        f"[{d.metadata['source_file']}] {d.page_content.strip()}" for d in docs
    )
    prompt = (
        "Answer ONLY using the Context below. Include the source filename citation (e.g. [returns_policy.md]). "
        "If the Context does not contain the answer, reply: I don't know based on the provided context.\\n\\n"
        f"Context:\\n{context}\\n\\nQuestion: {question}"
    )
    answer = llm.invoke(prompt).content.strip()
    sources = sorted({d.metadata["source_file"] for d in docs})
    return {"answer": answer, "sources": sources}

policy_res = rag_answer("How long is Northwind's hardware warranty?")
unknown_res = rag_answer("What is the Northwind CEO's favorite pizza topping?")
print("Policy answer :", policy_res)
print("Unknown answer:", unknown_res)'''

    l72_expected = (
        "### Expected Output\n"
        "`policy_res['answer']` cites `warranty_policy.pdf` (or `warranty`), while `unknown_res['answer']` "
        "contains `'don't know'`.\n\n"
        "### Optional Stretch\n"
        "Return both `sources` and the raw chunk previews for debugging."
    )
    for folder, body in [("starter", l72_starter), ("solutions", l72_solution)]:
        rel = f"labs/{folder}/L7_2_rag_qa_citations.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l72_intro), ("code", BOOTSTRAP_CODE), ("code", l72_setup),
            ("code", body), ("markdown", l72_expected), ("code", lab_check_cell("L7_2", rel)),
        ]))

    # L7.3 Add RAG to the HelpDesk app (agent + search_policies + Streamlit AppTest)
    l73_intro = (
        "# Lab L7.3: Integrating Policy RAG into the HelpDesk Agent & Streamlit App\n\n"
        "- **Estimated time:** 30 minutes\n"
        "- **Objective:** Wire a `search_policies` retriever tool into the HelpDesk agent and verify "
        "`apps/helpdesk_rag/app.py` end-to-end.\n\n"
        "### Background\n"
        "Combining agentic tool use (`get_order_status`, `calculate_refund`) with a policy RAG tool "
        "(`search_policies`) completes the Northwind HelpDesk Assistant architecture."
    )
    l73_setup = '''from streamlit.testing.v1 import AppTest
from apps.helpdesk_rag.rag_agent import build_helpdesk_rag_agent

APP_PATH = COURSE_ROOT / "apps" / "helpdesk_rag" / "app.py"'''

    l73_starter = '''# TODO 1: Build the RAG agent via build_helpdesk_rag_agent() and invoke it on:
# "What is Northwind's privacy policy on selling customer data?"
agent = None
rag_agent_reply = ""

# TODO 2: Verify apps/helpdesk_rag/app.py runs cleanly via AppTest
at = None'''

    l73_solution = '''agent, policy_chunks = build_helpdesk_rag_agent()
res = agent.invoke(
    {"messages": [("user", "What is Northwind's privacy policy on selling customer data?")]},
    config={"configurable": {"thread_id": "lab-l7-3"}},
)
rag_agent_reply = res["messages"][-1].content
print(f"Indexed {len(policy_chunks)} policy chunks.")
print("Agent RAG reply:", rag_agent_reply)

at = AppTest.from_file(str(APP_PATH), default_timeout=45)
at.run()
assert not at.exception, f"Startup exception: {at.exception}"
at.chat_input[0].set_value("What is the status of order 1042?").run()
assert not at.exception, f"Chat exception: {at.exception}"
print("Streamlit AppTest rendered messages:", len(at.chat_message))'''

    l73_expected = (
        "### Expected Output\n"
        "`rag_agent_reply` references `privacy_policy.pdf` / zero data selling, and `AppTest` runs with zero exceptions.\n\n"
        "### Optional Stretch\n"
        "Launch `streamlit run apps/helpdesk_rag/app.py` and test a multi-turn query combining an order ID and a policy question."
    )
    for folder, body in [("starter", l73_starter), ("solutions", l73_solution)]:
        rel = f"labs/{folder}/L7_3_helpdesk_rag_app.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l73_intro), ("code", BOOTSTRAP_CODE), ("code", l73_setup),
            ("code", body), ("markdown", l73_expected), ("code", lab_check_cell("L7_3", rel)),
        ]))

    # L7.4 (stretch) Chunk Size Experiment
    l74_intro = (
        "# Lab L7.4 (Stretch): Comparing Chunk Sizes on Retrieval Hit Rate\n\n"
        "- **Estimated time:** 20 minutes\n"
        "- **Objective:** Test three `chunk_size` values (`200`, `450`, `900`) and compare retrieval hit rate@2.\n\n"
        "### Background\n"
        "Chunking is one of the highest-leverage hyperparameters in RAG: too small loses context, while too large "
        "dilutes embeddings across unrelated sections."
    )
    l74_setup = '''import pandas as pd
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from apps.helpdesk_rag.rag_agent import load_policy_documents
from common.llm import get_embeddings

raw_docs = load_policy_documents()
emb = get_embeddings("local")

BENCHMARK = [
    ("How many days is the return window?", "returns_policy.md"),
    ("When is standard shipping free?", "shipping_policy.md"),
    ("Does warranty cover liquid spills?", "warranty_policy.pdf"),
    ("How long do deletion requests take?", "privacy_policy.pdf"),
    ("How many paid sick days do employees get?", "hr_leave_policy.md"),
    ("What is the corporate minimum password length?", "it_security_policy.pdf"),
]'''

    l74_starter = '''# TODO: For chunk_size in [200, 450, 900], split raw_docs, index in Chroma,
# measure Hit Rate@2 on BENCHMARK, and store results in `chunk_results_df`
chunk_results_df = pd.DataFrame()
chunk_results_df'''

    l74_solution = '''rows = []
for csize in [200, 450, 900]:
    chunks = RecursiveCharacterTextSplitter(chunk_size=csize, chunk_overlap=40).split_documents(raw_docs)
    db = Chroma.from_documents(chunks, emb, collection_name=f"chunk_exp_{csize}")
    hits = 0
    for q, expected_doc in BENCHMARK:
        docs = db.similarity_search(q, k=2)
        if expected_doc in [d.metadata["source_file"] for d in docs]:
            hits += 1
    rows.append({
        "chunk_size": csize,
        "num_chunks": len(chunks),
        "hits": hits,
        "hit_rate_at_2": round(hits / len(BENCHMARK), 3),
    })

chunk_results_df = pd.DataFrame(rows)
chunk_results_df'''

    l74_expected = (
        "### Expected Output\n"
        "`chunk_results_df` has 3 rows (`chunk_size` 200, 450, 900) with `num_chunks`, `hits`, and `hit_rate_at_2`.\n\n"
        "### Optional Stretch\n"
        "Plot `chunk_size` vs `hit_rate_at_2` with `matplotlib`."
    )
    for folder, body in [("starter", l74_starter), ("solutions", l74_solution)]:
        rel = f"labs/{folder}/L7_4_chunk_size_experiment.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l74_intro), ("code", BOOTSTRAP_CODE), ("code", l74_setup),
            ("code", body), ("markdown", l74_expected), ("code", lab_check_cell("L7_4", rel)),
        ]))

    return created


if __name__ == "__main__":
    demos = build_m7_demos()
    labs = build_m7_labs()
    print(f"Created {len(demos)} M7 demos and {len(labs)} M7 lab notebooks.")
