"""Generate static HTML pages for all student labs, solutions, and demos, plus docs/index.html for GitHub Pages."""

from __future__ import annotations

import html
import re
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter

COURSE_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = COURSE_ROOT / "docs"
REPO_URL = "https://github.com/kavsrd13/genai-langchain-course"

TOPBAR_STYLE = """
<style>
  .course-topbar {
    position: sticky; top: 0; z-index: 9999;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding: 10px 20px;
    background: #0f172a; color: #f8fafc;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 14px; border-bottom: 2px solid #2563eb;
  }
  .course-topbar a { color: #93c5fd; text-decoration: none; font-weight: 600; }
  .course-topbar a:hover { text-decoration: underline; color: #ffffff; }
  .course-topbar .nav-links { display: flex; gap: 16px; flex-wrap: wrap; align-items: center; }
  .course-topbar .badge { background: #1e293b; border: 1px solid #334155; padding: 3px 10px; border-radius: 999px; font-size: 12px; color: #e2e8f0; }
</style>
"""


def export_notebook_html(nb_path: Path, out_path: Path, title: str, back_href: str, peer_link: str | None = None, peer_label: str = "") -> None:
    """Convert ``nb_path`` to standalone HTML with a sticky course navigation bar."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = nbformat.read(nb_path, as_version=4)
    exporter = HTMLExporter(template_name="lab")
    exporter.exclude_input_prompt = False
    body, _ = exporter.from_notebook_node(nb)

    rel_github = nb_path.relative_to(COURSE_ROOT).as_posix()
    peer_html = f'<a href="{html.escape(peer_link)}">{html.escape(peer_label)}</a>' if peer_link else ""
    topbar = f"""
{TOPBAR_STYLE}
<div class="course-topbar">
  <div><strong>Northwind GenAI Course</strong> &middot; <span class="badge">{html.escape(title)}</span></div>
  <div class="nav-links">
    <a href="{html.escape(back_href)}">&#8592; Exercise Main Page</a>
    {peer_html}
    <a href="{REPO_URL}/blob/main/{html.escape(rel_github)}" target="_blank" rel="noopener">View .ipynb on GitHub</a>
  </div>
</div>
"""
    # Inject right after <body...>
    body_patched = re.sub(r"(<body[^>]*>)", r"\1\n" + topbar, body, count=1, flags=re.IGNORECASE)
    if body_patched == body:
        body_patched = topbar + body
    out_path.write_text(body_patched, encoding="utf-8")


MODULES = [
    {
        "id": "M1",
        "title": "Module 1: Evolution of AI (1 hr)",
        "summary": "Compare rule-based heuristics, classical scikit-learn models, and LLM prompts on real spam/ham edge cases.",
        "demos": [
            ("D1.1 Spam Detection Three Ways", "demos/M1_evolution_of_ai/D1_1_spam_detection.ipynb"),
        ],
        "labs": [
            ("L1: Rules vs ML vs LLM Comparison", "15 min", "Compare rules, TF-IDF + LogisticRegression, and an LLM on 10 messages.", "L1_spam_comparison.ipynb"),
        ],
    },
    {
        "id": "M2",
        "title": "Module 2: ML Paradigms (1.5 hr)",
        "summary": "Supervised churn classification, unsupervised K-Means segmentation, RL multi-armed bandits, and joblib lifecycle.",
        "demos": [
            ("D2.1 Supervised Churn Classification", "demos/M2_ml_paradigms/D2_1_supervised_churn.ipynb"),
            ("D2.2 Unsupervised K-Means & Elbow Plot", "demos/M2_ml_paradigms/D2_2_unsupervised_kmeans.ipynb"),
            ("D2.3 Reinforcement Learning Multi-Armed Bandit", "demos/M2_ml_paradigms/D2_3_rl_bandit.ipynb"),
            ("D2.4 End-to-End ML Lifecycle (joblib)", "demos/M2_ml_paradigms/D2_4_ml_lifecycle.ipynb"),
        ],
        "labs": [
            ("L2: ML Classifier Lifecycle", "30 min", "Train, evaluate, save with joblib, reload, and predict on 5 new customer rows.", "L2_ml_classifier_lifecycle.ipynb"),
            ("L2.2: Experiment Tracking with MLflow", "25 min", "Track LogisticRegression churn runs, parameters, and metrics in MLflow and inspect them in the MLflow UI.", "L2_2_mlflow_experiment_tracking.ipynb"),
            ("L2.3: AutoML with FLAML & MLflow", "30 min", "Run FLAML AutoML on customer_churn.csv and log best estimator, confusion matrix, trial logs, and model to MLflow.", "L2_3_flaml_automl_churn.ipynb"),
        ],
    },
    {
        "id": "M3",
        "title": "Module 3: GenAI & LLMs (2.5 hr)",
        "summary": "Tokenization (tiktoken + HF), sentence embeddings, DistilBERT attention heatmaps, hosted vs Ollama, and temperature.",
        "demos": [
            ("D3.1 Tokenization (tiktoken & HuggingFace)", "demos/M3_genai_llms/D3_1_tokenization.ipynb"),
            ("D3.2 Embeddings & 2-D PCA Projection", "demos/M3_genai_llms/D3_2_embeddings.ipynb"),
            ("D3.3 Self-Attention Heatmap (DistilBERT)", "demos/M3_genai_llms/D3_3_attention.ipynb"),
            ("D3.4 Hosted vs Open-Source (Ollama)", "demos/M3_genai_llms/D3_4_hosted_vs_opensource.ipynb"),
            ("D3.5 Temperature Effects (0.0 vs 0.7 vs 1.2)", "demos/M3_genai_llms/D3_5_temperature.ipynb"),
        ],
        "labs": [
            ("L3.1: Token Counting & Cost Estimation", "15 min", "Count tokens for 5 prompts and estimate USD cost from pricing config.", "L3_1_token_counting_and_cost.ipynb"),
            ("L3.2: Semantic FAQ Search", "20 min", "Find the top 3 most similar FAQs using local sentence embeddings.", "L3_2_faq_semantic_search.ipynb"),
            ("L3.3: Model Comparison Table", "20 min", "Benchmark two LLM configurations on 5 prompts and record latency.", "L3_3_model_comparison.ipynb"),
        ],
    },
    {
        "id": "M4",
        "title": "Module 4: Prompt Engineering (2.5 hr)",
        "summary": "Zero-shot vs few-shot, persona + context, chain-of-thought math reasoning, Pydantic JSON output, and enterprise use cases.",
        "demos": [
            ("D4.1 Zero-Shot vs Few-Shot Classification", "demos/M4_prompt_engineering/D4_1_zeroshot_vs_fewshot.ipynb"),
            ("D4.2 Persona & Policy Context", "demos/M4_prompt_engineering/D4_2_persona_context.ipynb"),
            ("D4.3 Chain-of-Thought Refund Math", "demos/M4_prompt_engineering/D4_3_chain_of_thought.ipynb"),
            ("D4.4 Structured JSON with Pydantic", "demos/M4_prompt_engineering/D4_4_structured_json.ipynb"),
            ("D4.5 Core GenAI Use Cases", "demos/M4_prompt_engineering/D4_5_use_cases.ipynb"),
        ],
        "labs": [
            ("L4.1: Reusable Prompt Library", "25 min", "Build persona, few-shot, and chain-of-thought ChatPromptTemplate templates.", "L4_1_prompt_library.ipynb"),
            ("L4.2: JSON Ticket Summarisation", "20 min", "Summarise 5 support tickets into a strict Pydantic JSON schema.", "L4_2_ticket_json_summary.ipynb"),
            ("L4.3: Context-Grounded Q&A", "20 min", "Answer strictly from context and reply 'I don't know' when missing.", "L4_3_grounded_qa.ipynb"),
        ],
    },
    {
        "id": "M5",
        "title": "Module 5: LangChain & HelpDesk UI (3 hr)",
        "summary": "ChatPromptTemplate, LCEL chains with output parsers, multi-turn conversation memory, and the Streamlit HelpDesk chat app.",
        "demos": [
            ("D5.1 Model Wrapper & ChatPromptTemplate", "demos/M5_langchain/D5_1_model_and_prompts.ipynb"),
            ("D5.2 LCEL Triage Chain", "demos/M5_langchain/D5_2_lcel_triage.ipynb"),
            ("D5.3 Conversation Memory", "demos/M5_langchain/D5_3_conversation_memory.ipynb"),
            ("D5.4 Streamlit HelpDesk Chat Preview", "demos/M5_langchain/D5_4_streamlit_helpdesk.ipynb"),
        ],
        "labs": [
            ("L5.1: LCEL Ticket Triage Chain", "25 min", "Build prompt | llm.with_structured_output(TicketClassification).", "L5_1_lcel_triage_chain.ipynb"),
            ("L5.2: Multi-Turn Conversation Memory", "20 min", "Add RunnableWithMessageHistory to remember customer name and order.", "L5_2_conversation_memory.ipynb"),
            ("L5.3: Streamlit HelpDesk Chat App", "35 min", "Verify apps/helpdesk_chat/app.py end-to-end with Streamlit AppTest.", "L5_3_streamlit_helpdesk_app.ipynb"),
        ],
    },
    {
        "id": "M6",
        "title": "Module 6: Agents & Multi-Agent LangGraph (2.5 hr)",
        "summary": "Plain LLM vs tool-calling agents, custom @tool schemas, visible intermediate steps, and LangGraph supervisor routing.",
        "demos": [
            ("D6.1 Plain LLM vs Tool-Calling Agent", "demos/M6_agents/D6_1_llm_vs_agent.ipynb"),
            ("D6.2 Custom HelpDesk Tools", "demos/M6_agents/D6_2_custom_tools.ipynb"),
            ("D6.3 Visible Agent Intermediate Steps", "demos/M6_agents/D6_3_agent_steps.ipynb"),
            ("D6.4 LangGraph Multi-Agent Supervisor", "demos/M6_agents/D6_4_multiagent_supervisor.ipynb"),
        ],
        "labs": [
            ("L6.1: Custom @tool Functions", "20 min", "Write two typed, documented @tool functions for orders and refunds.", "L6_1_custom_tools.ipynb"),
            ("L6.2: Build the HelpDesk Agent", "30 min", "Create an agent with create_agent() and 3 Northwind tools.", "L6_2_helpdesk_agent.ipynb"),
            ("L6.3: Agent Edge-Case Stress Test", "15 min", "Test 5 tricky prompts (ambiguous, out-of-scope, multi-step) and log behavior.", "L6_3_agent_edge_cases.ipynb"),
        ],
    },
    {
        "id": "M7",
        "title": "Module 7: RAG & Evaluation (3 hr)",
        "summary": "Document loaders (PDF + MD), RecursiveCharacterTextSplitter, FAISS vs Chroma, citations, LLM-as-judge eval, and final app.",
        "demos": [
            ("D7.1 Without RAG vs With RAG", "demos/M7_rag/D7_1_no_rag_vs_rag.ipynb"),
            ("D7.2 Loaders & Text Splitting", "demos/M7_rag/D7_2_loaders_and_splitting.ipynb"),
            ("D7.3 FAISS vs Chroma Comparison", "demos/M7_rag/D7_3_faiss_vs_chroma.ipynb"),
            ("D7.4 RAG Chain with Source Citations", "demos/M7_rag/D7_4_rag_citations.ipynb"),
            ("D7.5 RAG Evaluation (Hit Rate & Judge)", "demos/M7_rag/D7_5_rag_evaluation.ipynb"),
        ],
        "labs": [
            ("L7.1: Index Policies in Chroma", "25 min", "Load PDF/MD policies, chunk them, persist in Chroma, and query top-3.", "L7_1_chroma_indexing.ipynb"),
            ("L7.2: RAG Q&A with Citations", "30 min", "Build RAG Q&A returning source citations and 'I don't know' abstention.", "L7_2_rag_qa_citations.ipynb"),
            ("L7.3: Final HelpDesk Agent + RAG App", "30 min", "Integrate search_policies tool and verify apps/helpdesk_rag/app.py.", "L7_3_helpdesk_rag_app.ipynb"),
            ("L7.4 (Stretch): Chunk Size Experiment", "20 min", "Benchmark chunk sizes 200, 450, and 900 on retrieval Hit Rate@2.", "L7_4_chunk_size_experiment.ipynb"),
        ],
    },
]


def build_index_html() -> str:
    sections_html = []
    for mod in MODULES:
        lab_cards = []
        for title, duration, desc, filename in mod["labs"]:
            stem = Path(filename).stem
            starter_href = f"labs/starter/{stem}.html"
            solution_href = f"labs/solutions/{stem}.html"
            gh_starter = f"{REPO_URL}/blob/main/labs/starter/{filename}"
            lab_cards.append(f"""
            <article class="card lab-card" data-module="{mod['id']}" data-text="{html.escape((title + ' ' + desc).lower())}">
              <div class="card-top">
                <span class="pill pill-lab">Student Exercise</span>
                <span class="pill pill-time">{html.escape(duration)}</span>
              </div>
              <h3>{html.escape(title)}</h3>
              <p>{html.escape(desc)}</p>
              <div class="card-actions">
                <a class="btn btn-primary" href="{starter_href}">Open Exercise (HTML)</a>
                <a class="btn btn-secondary" href="{solution_href}">Solution (HTML)</a>
                <a class="btn btn-ghost" href="{gh_starter}" target="_blank" rel="noopener">.ipynb</a>
              </div>
            </article>""")

        demo_links = []
        for dtitle, rel_nb in mod["demos"]:
            rel_html = Path(rel_nb).with_suffix(".html").as_posix()
            demo_links.append(
                f'<li><a href="{rel_html}">{html.escape(dtitle)}</a> <span class="muted">(Instructor Demo HTML)</span></li>'
            )

        sections_html.append(f"""
        <section class="module-section" data-module="{mod['id']}">
          <div class="module-header">
            <div>
              <span class="module-tag">{mod['id']}</span>
              <h2>{html.escape(mod['title'])}</h2>
              <p class="module-summary">{html.escape(mod['summary'])}</p>
            </div>
          </div>
          <div class="grid">
            {''.join(lab_cards)}
          </div>
          <details class="demo-drawer">
            <summary>Instructor Demos for {mod['id']} ({len(mod['demos'])} executed notebooks with charts & outputs)</summary>
            <ul class="demo-list">
              {''.join(demo_links)}
            </ul>
          </details>
        </section>""")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GenAI: LLMs, LangChain Agents &amp; RAG — Student Exercises</title>
  <style>
    :root {{
      --bg: #f8fafc; --surface: #ffffff; --ink: #0f172a; --muted: #475569;
      --border: #e2e8f0; --primary: #2563eb; --primary-dark: #1d4ed8; --teal: #0f766e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--ink); line-height: 1.55;
    }}
    header.hero {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0f766e 100%);
      color: #ffffff; padding: 48px 24px 40px;
    }}
    .container {{ max-width: 1120px; margin: 0 auto; padding: 0 20px; }}
    .hero-badge {{
      display: inline-block; background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.25);
      padding: 4px 12px; border-radius: 999px; font-size: 13px; font-weight: 600; margin-bottom: 12px;
    }}
    header.hero h1 {{ margin: 0 0 10px; font-size: clamp(1.8rem, 3.2vw, 2.5rem); }}
    header.hero p {{ margin: 0; max-width: 760px; color: #dbeafe; font-size: 1.05rem; }}
    .hero-links {{ display: flex; flex-wrap: wrap; gap: 12px; margin-top: 22px; }}
    .hero-links a {{
      padding: 9px 16px; border-radius: 8px; text-decoration: none; font-weight: 600; font-size: 14px;
      background: #ffffff; color: #0f172a;
    }}
    .hero-links a.outline {{ background: transparent; color: #ffffff; border: 1px solid rgba(255,255,255,0.45); }}
    .toolbar {{
      display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
      margin: 24px 0 8px; padding: 14px 16px; background: var(--surface);
      border: 1px solid var(--border); border-radius: 12px;
    }}
    .filter-pills {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .filter-btn {{
      border: 1px solid var(--border); background: #f1f5f9; color: var(--ink);
      padding: 6px 12px; border-radius: 999px; font-size: 13px; font-weight: 600; cursor: pointer;
    }}
    .filter-btn.active {{ background: var(--primary); color: #ffffff; border-color: var(--primary); }}
    .search-input {{
      padding: 8px 12px; border: 1px solid var(--border); border-radius: 8px; min-width: 240px; font-size: 14px;
    }}
    .module-section {{ margin: 28px 0; }}
    .module-header {{ margin-bottom: 14px; }}
    .module-tag {{
      display: inline-block; background: #dbeafe; color: #1e40af; font-weight: 700;
      padding: 2px 10px; border-radius: 6px; font-size: 12px; margin-bottom: 6px;
    }}
    .module-header h2 {{ margin: 0 0 4px; font-size: 1.35rem; }}
    .module-summary {{ margin: 0; color: var(--muted); font-size: 0.96rem; }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 16px;
    }}
    .card {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
      padding: 18px; display: flex; flex-direction: column; justify-content: space-between;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .card-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
    .pill {{ font-size: 12px; font-weight: 600; padding: 2px 9px; border-radius: 999px; }}
    .pill-lab {{ background: #ecfeff; color: var(--teal); border: 1px solid #99f6e4; }}
    .pill-time {{ background: #f1f5f9; color: var(--muted); }}
    .card h3 {{ margin: 0 0 8px; font-size: 1.05rem; }}
    .card p {{ margin: 0 0 16px; color: var(--muted); font-size: 0.92rem; }}
    .card-actions {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .btn {{
      text-decoration: none; font-size: 13px; font-weight: 600; padding: 7px 12px;
      border-radius: 7px; display: inline-block;
    }}
    .btn-primary {{ background: var(--primary); color: #ffffff; }}
    .btn-primary:hover {{ background: var(--primary-dark); }}
    .btn-secondary {{ background: #f1f5f9; color: var(--ink); border: 1px solid var(--border); }}
    .btn-ghost {{ color: var(--muted); border: 1px solid var(--border); }}
    .demo-drawer {{
      margin-top: 12px; background: var(--surface); border: 1px solid var(--border);
      border-radius: 10px; padding: 10px 16px;
    }}
    .demo-drawer summary {{ cursor: pointer; font-weight: 600; font-size: 14px; color: var(--ink); }}
    .demo-list {{ margin: 10px 0 4px; padding-left: 20px; }}
    .demo-list li {{ margin: 6px 0; font-size: 14px; }}
    .demo-list a {{ color: var(--primary); text-decoration: none; font-weight: 600; }}
    .demo-list a:hover {{ text-decoration: underline; }}
    .muted {{ color: var(--muted); font-size: 12px; }}
    .quickstart {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
      padding: 20px; margin: 28px 0 44px;
    }}
    pre {{
      background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 13px;
    }}
    footer {{ text-align: center; padding: 24px; color: var(--muted); font-size: 13px; border-top: 1px solid var(--border); }}
  </style>
</head>
<body>
  <header class="hero">
    <div class="container">
      <div class="hero-badge">16-Hour Course &middot; Northwind Retail HelpDesk Assistant</div>
      <h1>GenAI: LLMs, LangChain Agents &amp; RAG</h1>
      <p>Interactive student exercise pages, complete solution notebooks, and executed instructor demos covering classical ML through LangChain LCEL, LangGraph multi-agent supervisors, and Chroma/FAISS RAG.</p>
      <div class="hero-links">
        <a href="{REPO_URL}" target="_blank" rel="noopener">GitHub Repository</a>
        <a class="outline" href="{REPO_URL}/blob/main/deck.pptx" target="_blank" rel="noopener">Course Slides (deck.pptx)</a>
        <a class="outline" href="{REPO_URL}/blob/main/README.md" target="_blank" rel="noopener">Setup Guide (README)</a>
        <a class="outline" href="{REPO_URL}/blob/main/instructor_guide/demo_scripts.md" target="_blank" rel="noopener">Instructor Scripts</a>
      </div>
    </div>
  </header>

  <main class="container">
    <section class="quickstart" style="margin: 24px 0 18px; border-left: 4px solid var(--primary);">
      <div class="card-top" style="margin-bottom: 6px;">
        <span class="pill pill-lab">Step 0 &middot; Start Here (First-Time Setup)</span>
        <span class="pill pill-time">~5 min setup &middot; Works offline</span>
      </div>
      <h2 style="margin: 4px 0 8px;">New Student? Set Up Your Laptop from Scratch</h2>
      <p style="margin: 0 0 12px; color: var(--muted);">Do these 6 steps once before starting Lab L1. You only need <strong>Python 3.11+</strong> and <strong>Git</strong> installed.</p>
      <div class="filter-pills" style="margin-bottom: 10px;">
        <button class="filter-btn active" type="button" onclick="showOsTab('win', this)">Windows (PowerShell)</button>
        <button class="filter-btn" type="button" onclick="showOsTab('unix', this)">macOS / Linux</button>
      </div>
<pre id="setup-win"># 1. Clone the GitHub repository onto your laptop
git clone {REPO_URL}.git
cd genai-langchain-course

# 2. Create and activate a Python 3.11+ virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install all course packages
pip install -r requirements.txt

# 4. Create your local config file (leave PROVIDER=demo for free offline mode, or add your API key)
copy .env.example .env

# 5. Generate synthetic course data and verify everything works
python data\generate_data.py
python setup_check.py

# 6. Open the starter exercises in JupyterLab (or open this folder in VS Code)
jupyter lab labs/starter/</pre>
<pre id="setup-unix" style="display:none;"># 1. Clone the GitHub repository onto your laptop
git clone {REPO_URL}.git
cd genai-langchain-course

# 2. Create and activate a Python 3.11+ virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install all course packages
pip install -r requirements.txt

# 4. Create your local config file (leave PROVIDER=demo for free offline mode, or add your API key)
cp .env.example .env

# 5. Generate synthetic course data and verify everything works
python data/generate_data.py
python setup_check.py

# 6. Open the starter exercises in JupyterLab (or open this folder in VS Code)
jupyter lab labs/starter/</pre>
      <p style="margin: 10px 0 0; font-size: 0.92rem; color: var(--muted);">
        <strong>How every lab works:</strong> Open the notebook in <code>labs/starter/</code>, run cells top-to-bottom (<code>Shift+Enter</code>), complete the <code># TODO</code> cells, <strong>save (<code>Ctrl+S</code> / <code>Cmd+S</code>)</strong>, and run the final <strong>Check your work</strong> cell!
      </p>
    </section>

    <div class="toolbar">
      <div class="filter-pills" id="filters">
        <button class="filter-btn active" data-filter="ALL">All Modules (20 Exercises)</button>
        <button class="filter-btn" data-filter="M1">M1</button>
        <button class="filter-btn" data-filter="M2">M2</button>
        <button class="filter-btn" data-filter="M3">M3</button>
        <button class="filter-btn" data-filter="M4">M4</button>
        <button class="filter-btn" data-filter="M5">M5</button>
        <button class="filter-btn" data-filter="M6">M6</button>
        <button class="filter-btn" data-filter="M7">M7</button>
      </div>
      <input class="search-input" id="searchBox" type="search" placeholder="Search exercises (e.g. RAG, Chroma, agent)..." />
    </div>

    {''.join(sections_html)}

    <section class="quickstart">
      <h2>Verify Your Labs &amp; Launch the HelpDesk Streamlit Apps</h2>
      <p>Once your setup from Step 0 is complete, run the automated lab check suite or launch either HelpDesk Streamlit app:</p>
<pre># Run automated pytest checks against all lab solutions:
pytest checks/ -v

# Launch Module 5 HelpDesk Chat App (LCEL + Conversation Memory):
streamlit run apps/helpdesk_chat/app.py

# Launch Module 7 Final HelpDesk Assistant (Agent + Chroma Policy RAG):
streamlit run apps/helpdesk_rag/app.py</pre>
    </section>
  </main>

  <footer>
    Northwind Retail HelpDesk Courseware &middot; Built with LangChain, LangGraph, Chroma, FAISS, and Streamlit
  </footer>

  <script>
    const buttons = document.querySelectorAll('.filter-btn');
    const sections = document.querySelectorAll('.module-section');
    const cards = document.querySelectorAll('.lab-card');
    const searchBox = document.getElementById('searchBox');
    let activeMod = 'ALL';

    function applyFilters() {{
      const q = searchBox.value.trim().toLowerCase();
      sections.forEach(sec => {{
        const mod = sec.dataset.module;
        const modMatch = (activeMod === 'ALL' || mod === activeMod);
        let visibleCards = 0;
        sec.querySelectorAll('.lab-card').forEach(card => {{
          const textMatch = !q || card.dataset.text.includes(q);
          const show = modMatch && textMatch;
          card.style.display = show ? 'flex' : 'none';
          if (show) visibleCards++;
        }});
        sec.style.display = (modMatch && (visibleCards > 0 || !q)) ? 'block' : 'none';
      }});
    }}

    buttons.forEach(btn => {{
      if (!btn.dataset.filter) return;
      btn.addEventListener('click', () => {{
        document.querySelectorAll('#filters .filter-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        activeMod = btn.dataset.filter;
        applyFilters();
      }});
    }});
    searchBox.addEventListener('input', applyFilters);

    function showOsTab(os, clickedBtn) {{
      document.getElementById('setup-win').style.display = (os === 'win') ? 'block' : 'none';
      document.getElementById('setup-unix').style.display = (os === 'unix') ? 'block' : 'none';
      clickedBtn.parentElement.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      clickedBtn.classList.add('active');
    }}
  </script>
</body>
</html>
"""


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    count = 0
    for mod in MODULES:
        for title, duration, _, filename in mod["labs"]:
            stem = Path(filename).stem
            starter_nb = COURSE_ROOT / "labs" / "starter" / filename
            solution_nb = COURSE_ROOT / "labs" / "solutions" / filename
            starter_out = DOCS_DIR / "labs" / "starter" / f"{stem}.html"
            solution_out = DOCS_DIR / "labs" / "solutions" / f"{stem}.html"

            export_notebook_html(
                starter_nb,
                starter_out,
                title=f"{title} ({duration}) — Student Exercise",
                back_href="../../index.html",
                peer_link=f"../solutions/{stem}.html",
                peer_label="View Solution HTML",
            )
            export_notebook_html(
                solution_nb,
                solution_out,
                title=f"{title} ({duration}) — Solution",
                back_href="../../index.html",
                peer_link=f"../starter/{stem}.html",
                peer_label="View Student Exercise HTML",
            )
            count += 2

        for dtitle, rel_nb in mod["demos"]:
            nb_path = COURSE_ROOT / rel_nb
            out_path = DOCS_DIR / Path(rel_nb).with_suffix(".html")
            export_notebook_html(
                nb_path,
                out_path,
                title=f"{dtitle} — Instructor Demo",
                back_href="../../index.html",
            )
            count += 1

    (DOCS_DIR / "index.html").write_text(build_index_html(), encoding="utf-8")
    print(f"Built docs/index.html and {count} HTML pages in {DOCS_DIR}")


if __name__ == "__main__":
    main()
