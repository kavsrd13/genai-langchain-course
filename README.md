# GenAI: LLMs, LangChain Agents & RAG

Complete instructor demos, student starter/solution labs, automated `pytest` checks, and progressive **Northwind Retail HelpDesk Assistant** Streamlit applications.

- **Course Portal & Rendered Student Exercises (GitHub Pages):** `https://kavsrd13.github.io/genai-langchain-course/`
- **Python Version:** 3.11+
- **Supported Providers:** Azure OpenAI (`azure_openai`), OpenAI (`openai`), Local Ollama (`ollama`), and zero-key offline Demo mode (`demo`)
- **Local Embeddings Fallback:** `sentence-transformers/all-MiniLM-L6-v2` (works 100% offline with no API key)

---

## 1. Quick Setup (Under 10 Minutes)

```bash
# 1. Clone the repository
git clone https://github.com/kavsrd13/genai-langchain-course.git
cd genai-langchain-course

# 2. Create and activate a Python 3.11+ virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env

# 5. Generate synthetic datasets & policy PDFs/Markdown (fixed seed = 42)
python data/generate_data.py

# 6. Verify environment, packages, and provider connectivity
python setup_check.py
```

---

## 2. Switching Model Providers (`.env`)

All notebooks and Streamlit apps call `get_llm()` and `get_embeddings()` in `common/llm.py`. Edit `.env` to switch providers without changing any notebook code:

| `PROVIDER` | Required `.env` Variables | Notes |
|---|---|---|
| `openai` | `OPENAI_API_KEY`, `OPENAI_MODEL=gpt-4o-mini` | Fast, low-cost hosted default |
| `azure_openai` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION` | Enterprise Azure OpenAI deployment |
| `ollama` | `OLLAMA_BASE_URL=http://localhost:11434`, `OLLAMA_MODEL=llama3.2`, `OLLAMA_ALT_MODEL=mistral` | 100% free local open-source LLMs |
| `demo` | None (`ALLOW_DEMO_FALLBACK=true`) | Deterministic offline fallback supporting LCEL, tools, structured output & RAG |

### Running Local Models with Ollama
```bash
# Install Ollama from https://ollama.com, then pull the course models:
ollama pull llama3.2
ollama pull mistral
ollama pull nomic-embed-text

# Start the local server (if not already running as a background service):
ollama serve
```
Then set `PROVIDER=ollama` in `.env` and re-run `python setup_check.py`.

---

## 3. Running Order & Pacing (16 Hours)

| Module | Topic | Instructor Demos | Student Labs | Approx. Token Cost (`gpt-4o-mini`) |
|---|---|---|---|---|
| **M1** (1.0h) | Evolution of AI | `D1_1_spam_detection` | `L1_spam_comparison` | ~\$0.001 (0 with `ollama`/`demo`) |
| **M2** (1.5h) | ML Paradigms | `D2_1` – `D2_4` | `L2_ml_classifier_lifecycle`, `L2_2_mlflow_experiment_tracking`, `L2_3_flaml_automl_churn` | \$0.000 (classical ML / RL / AutoML) |
| **M3** (2.5h) | GenAI & LLMs | `D3_1` – `D3_5` | `L3_1` – `L3_3` | ~\$0.004 |
| **M4** (2.5h) | Prompt Engineering | `D4_1` – `D4_5` | `L4_1` – `L4_3` | ~\$0.006 |
| **M5** (3.0h) | LangChain & UI | `D5_1` – `D5_4` + `apps/helpdesk_chat` | `L5_1` – `L5_3` | ~\$0.005 |
| **M6** (2.5h) | Agents & LangGraph | `D6_1` – `D6_4` | `L6_1` – `L6_3` | ~\$0.010 |
| **M7** (3.0h) | RAG & Evaluation | `D7_1` – `D7_5` + `apps/helpdesk_rag` | `L7_1` – `L7_4` | ~\$0.012 |
| **Total** | **16 Hours** | **28 Demo Notebooks** | **20 Labs (Starter + Solution)** | **< \$0.05 per student** |

### Launching the Streamlit Apps
```bash
# Module 5 HelpDesk Chat App (LCEL + RunnableWithMessageHistory)
streamlit run apps/helpdesk_chat/app.py

# Module 7 Final HelpDesk Assistant (create_agent + InMemorySaver + Chroma Policy RAG)
streamlit run apps/helpdesk_rag/app.py
```

### Running Lab Checks
Students can run the **"Check your work"** cell at the bottom of any lab notebook, or run the full automated check suite against `labs/solutions/`:
```bash
pytest checks/ -v
```

---

## 4. Repository Structure

```text
genai-langchain-course/
├── common/                 # get_llm(), get_embeddings(), shared tools, token/timing utils
├── data/                   # generate_data.py, CSVs, orders.json, data/policies/ (PDF + MD)
├── demos/                  # 28 completed instructor notebooks + cached_outputs/
├── labs/
│   ├── starter/            # 18 student starter notebooks with TODOs & hints
│   └── solutions/          # 18 complete solution notebooks
├── apps/
│   ├── helpdesk_chat/      # M5 Streamlit app
│   └── helpdesk_rag/       # M7 final agent + RAG Streamlit app
├── checks/                 # 18 pytest files validating student solutions
├── instructor_guide/       # demo_scripts.md and answer_keys.md
└── docs/                   # Static HTML course portal & rendered lab/demo pages (GitHub Pages)
```

---

## 5. Troubleshooting

| Issue | Likely Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'common'` | Running a script from a subfolder without `COURSE_ROOT` on `sys.path` | Run commands from `genai-langchain-course/` root, or execute the notebook's first bootstrap cell |
| `ConnectionError` when `PROVIDER=ollama` | Ollama daemon is not running or model not pulled | Run `ollama serve` and `ollama pull llama3.2` (or set `ALLOW_DEMO_FALLBACK=true` in `.env`) |
| `AuthenticationError` / invalid API key | Missing or expired OpenAI/Azure key in `.env` | Verify `OPENAI_API_KEY` or `AZURE_OPENAI_*` in `.env`, or switch `PROVIDER=demo` for offline testing |
| Slow first run of M3/M7 notebooks | HuggingFace downloading `all-MiniLM-L6-v2` (~90 MB) or `distilbert-base-uncased` (~260 MB) | Run `python setup_check.py` once before class to warm up the local cache |
| Windows `huggingface_hub` symlink warning | Windows Developer Mode disabled | Harmless warning; silenced automatically by `common/llm.py` (`HF_HUB_DISABLE_SYMLINKS_WARNING=1`) |
| `Chroma` SQLite lock or stale collection | Re-running indexing on an old temp directory | Delete the temp folder or use a fresh `collection_name` / in-memory Chroma instance |
| Streamlit `Port 8501 is already in use` | Previous Streamlit server still running | Run `streamlit run apps/helpdesk_rag/app.py --server.port 8502` |
