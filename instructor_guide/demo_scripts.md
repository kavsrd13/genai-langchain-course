# Instructor Demo Scripts (Modules M1–M7)

Use this guide during live instruction. If live API/Ollama connectivity fails in class, switch `PROVIDER=demo` in `.env` or open the pre-generated transcript in each module's `cached_outputs/` directory.

---

## Module 1: Evolution of AI (1 hr)

### D1.1 — Spam Detection Three Ways (`demos/M1_evolution_of_ai/D1_1_spam_detection.ipynb`)
- **Goal:** Contrast heuristic rules, classical TF-IDF + Logistic Regression, and zero-shot LLM prompting on spam/ham classification and edge cases.
- **Duration:** 20 minutes.
- **Run Order:** Cell 1 (bootstrap) -> Cell 2 (load `messages_spam.csv`) -> Cell 3 (keyword rules) -> Cell 4 (TF-IDF + LogisticRegression) -> Cell 5 (LLM on 4 tricky messages).
- **Talking Points:**
  - Rules fail when legitimate emails contain trigger words (`"feel free"`, `"special offer"`).
  - Classical ML works well on in-distribution text but needs labeled examples and struggles with novel phrasing.
  - LLMs understand intent zero-shot, at higher latency and per-token cost.
- **Expected Output:** Rules ~88–95% overall accuracy but misclassifies `"feel free to check our special offer slides"` as `spam`; LLM gets all 4 tricky edge cases right.
- **Likely Questions:** *Q: Why not always use an LLM for spam?* A: Filtering millions of emails/hour with an LLM costs far too much and adds latency; production systems cascade cheap rules/ML first and send only ambiguous items to larger models.
- **If It Fails:** Set `PROVIDER=demo` or show `demos/M1_evolution_of_ai/cached_outputs/D1_1_spam_detection.txt`.

---

## Module 2: ML Paradigms (1.5 hr)

### D2.1 — Supervised Churn (`demos/M2_ml_paradigms/D2_1_supervised_churn.ipynb`)
- **Goal:** Train `LogisticRegression` on `customer_churn.csv`, evaluate accuracy/precision/recall, and plot a confusion matrix.
- **Duration:** 20 minutes.
- **Run Order:** Cell 1 -> Cell 2 (train/test split, scaling, metrics) -> Cell 3 (confusion matrix plot).
- **Talking Points:** Explain why we scale numerical features and never evaluate on training data; contrast precision (avoiding false alarms) vs recall (catching actual churners).
- **Expected Output:** Accuracy ~0.83–0.88 and a 2x2 blue confusion matrix.
- **Likely Questions:** *Q: Why `stratify=y`?* A: Preserves the churn ratio across train and test splits.
- **If It Fails:** Verify `python data/generate_data.py` was run; fallback to `cached_outputs/D2_1_supervised_churn.txt`.

### D2.2 — Unsupervised K-Means (`demos/M2_ml_paradigms/D2_2_unsupervised_kmeans.ipynb`)
- **Goal:** Segment customers without labels using an elbow curve and 2-D cluster scatter plot.
- **Duration:** 20 minutes.
- **Run Order:** Cell 1 -> Cell 2 (elbow plot `k=1..8`) -> Cell 3 (`k=3` scatter plot + cluster means).
- **Talking Points:** K-Means minimizes within-cluster distance; scaling is mandatory so `monthly_spend` (\$100s) doesn't drown out `support_tickets` (0–10).
- **Expected Output:** Elbow curve bending near `k=3` and 3 distinct colored customer segments.
- **Likely Questions:** *Q: How do you name clusters?* A: Inspect the cluster centroids (`groupby('cluster').mean()`) and map them to business personas (e.g., Loyal High-Spenders, At-Risk Frequent Complainers).
- **If It Fails:** Show `cached_outputs/D2_2_unsupervised_kmeans.txt`.

### D2.3 — Reinforcement Learning Bandit (`demos/M2_ml_paradigms/D2_3_rl_bandit.ipynb`)
- **Goal:** Illustrate exploration vs exploitation with an epsilon-greedy multi-armed bandit.
- **Duration:** 15 minutes.
- **Run Order:** Cell 1 -> Cell 2 (simulate 500 steps for `epsilon = 0.0, 0.1, 0.3` and plot).
- **Talking Points:** RL learns from delayed reward signals rather than static labeled datasets; `epsilon=0.0` gets stuck on a suboptimal arm if its first draw wins/loses, while `0.1` converges near optimal `0.70`.
- **Expected Output:** Line plot comparing cumulative average reward curves approaching `0.70`.
- **Likely Questions:** *Q: Where is RL used in GenAI?* A: RLHF (Reinforcement Learning from Human Feedback) and tool-use routing optimization.
- **If It Fails:** Show `cached_outputs/D2_3_rl_bandit.txt`.

### D2.4 — ML Lifecycle (`demos/M2_ml_paradigms/D2_4_ml_lifecycle.ipynb`)
- **Goal:** Demonstrate `Pipeline` -> `joblib.dump` -> `joblib.load` -> inference on unseen customers.
- **Duration:** 15 minutes.
- **Run Order:** Cell 1 -> Cell 2 (fit & save pipeline) -> Cell 3 (reload & predict probabilities).
- **Talking Points:** Putting `StandardScaler` inside `Pipeline` guarantees test/production rows get scaled with training mean/variance.
- **Expected Output:** Two scored customer rows with `churn_prob` and `predicted_churn`.
- **Likely Questions:** *Q: Why `joblib` instead of `pickle`?* A: `joblib` handles large NumPy arrays more efficiently.
- **If It Fails:** Check temp folder write permissions; fallback to `cached_outputs/D2_4_ml_lifecycle.txt`.

---

## Module 3: GenAI & LLMs (2.5 hr)

### D3.1 — Tokenization (`demos/M3_genai_llms/D3_1_tokenization.ipynb`)
- **Goal:** Show how `tiktoken` (BPE) and Hugging Face (`distilbert-base-uncased`) split text into subword tokens.
- **Duration:** 15 minutes.
- **Run Order:** Cell 1 -> Cell 2 (`tiktoken`) -> Cell 3 (`AutoTokenizer`).
- **Talking Points:** Tokens are neither characters nor whole words; numbers and punctuation split differently across tokenizers, affecting context limits and API billing.
- **Expected Output:** Token counts (~18–22) and token lists printed side by side.
- **Likely Questions:** *Q: Rough rule of thumb for English?* A: ~4 characters or ~0.75 words per token.
- **If It Fails:** Run `python setup_check.py` or show `cached_outputs/D3_1_tokenization.txt`.

### D3.2 — Embeddings & 2-D Projection (`demos/M3_genai_llms/D3_2_embeddings.ipynb`)
- **Goal:** Compute local sentence embeddings (`all-MiniLM-L6-v2`), cosine similarity matrix, and PCA 2-D plot.
- **Duration:** 25 minutes.
- **Run Order:** Cell 1 -> Cell 2 (similarity matrix) -> Cell 3 (PCA scatter plot).
- **Talking Points:** Sentences about returns cluster together, shipping sentences cluster together, and IT/HR topics sit far apart—this geometry powers RAG!
- **Expected Output:** 6x6 similarity DataFrame + labeled 2-D PCA scatter plot.
- **Likely Questions:** *Q: Why PCA instead of using 2-D directly?* A: 384 dimensions capture nuance; PCA is only for human visualization.
- **If It Fails:** Verify `sentence-transformers` cache; fallback to `cached_outputs/D3_2_embeddings.txt`.

### D3.3 — Attention Heatmap (`demos/M3_genai_llms/D3_3_attention.ipynb`)
- **Goal:** Visualize self-attention weights in DistilBERT for `"The customer returned the speaker because it was damaged."`
- **Duration:** 20 minutes.
- **Run Order:** Cell 1 -> Cell 2 (forward pass with `output_attentions=True` + `imshow` heatmap).
- **Talking Points:** Self-attention lets `"it"` attend back to `"speaker"` and `"damaged"`, resolving coreference across the sentence.
- **Expected Output:** Token-by-token heatmap plot.
- **Likely Questions:** *Q: Why `attn_implementation="eager"`?* A: PyTorch's fused SDPA kernel doesn't materialize the attention weight tensor needed for plotting.
- **If It Fails:** Show `cached_outputs/D3_3_attention.txt`.

### D3.4 — Hosted vs Open-Source (`demos/M3_genai_llms/D3_4_hosted_vs_opensource.ipynb`)
- **Goal:** Send one prompt to hosted (`openai`) and local Ollama (`llama3.2`, `mistral`) models and compare latency & output.
- **Duration:** 20 minutes.
- **Run Order:** Cell 1 -> Cell 2 (loop over configs and display DataFrame).
- **Talking Points:** Trade-offs: hosted models offer frontier reasoning and zero local hardware load; local Ollama offers data privacy and \$0 per-token cost.
- **Expected Output:** 3-row table with `Config`, `Impl`, `Latency (s)`, `Response`.
- **Likely Questions:** *Q: Can we switch models in our app without rewriting code?* A: Yes—via `.env` and `common/llm.py`.
- **If It Fails:** Ensure `ALLOW_DEMO_FALLBACK=true` in `.env` or open `cached_outputs/D3_4_hosted_vs_opensource.txt`.

### D3.5 — Temperature (`demos/M3_genai_llms/D3_5_temperature.ipynb`)
- **Goal:** Compare 3 runs each at `temperature = 0.0`, `0.7`, and `1.2`.
- **Duration:** 15 minutes.
- **Run Order:** Cell 1 -> Cell 2 (9 calls in a DataFrame).
- **Talking Points:** Use `temperature=0` for classification, extraction, tools, and RAG; raise to `0.7` only for creative brainstorming.
- **Expected Output:** 9-row table showing identical runs at `0.0` and varied outputs at `0.7` / `1.2`.
- **Likely Questions:** *Q: Is `temperature=0` 100% deterministic on hosted APIs?* A: Nearly deterministic, though GPU floating-point batching can occasionally cause minor variations.
- **If It Fails:** Show `cached_outputs/D3_5_temperature.txt`.

---

## Module 4: Prompt Engineering (2.5 hr)

### D4.1 — Zero-Shot vs Few-Shot (`demos/M4_prompt_engineering/D4_1_zeroshot_vs_fewshot.ipynb`)
- **Goal:** Show how 3 labeled examples stabilize ticket classification format and accuracy.
- **Duration:** 20 minutes.
- **Run Order:** Cell 1 -> Cell 2 (run 5 tickets from `support_tickets.csv`).
- **Expected Output:** 5-row comparison DataFrame (`expected`, `zero_shot`, `few_shot`).
- **If It Fails:** Switch to `PROVIDER=demo` or `cached_outputs/D4_1_zeroshot_vs_fewshot.txt`.

### D4.2 — Persona & Context (`demos/M4_prompt_engineering/D4_2_persona_context.ipynb`)
- **Goal:** Contrast generic reply vs Northwind Specialist persona grounded in policy rules.
- **Duration:** 15 minutes.
- **Expected Output:** Persona reply quotes exact 30-day window and \$8.00 shipping fee.
- **If It Fails:** Use `cached_outputs/D4_2_persona_context.txt`.

### D4.3 — Chain-of-Thought (`demos/M4_prompt_engineering/D4_3_chain_of_thought.ipynb`)
- **Goal:** Solve a multi-step promo discount + fee waiver refund calculation step by step.
- **Duration:** 20 minutes.
- **Expected Output:** Step 1–3 breakdown concluding `\$102.00` refund.
- **If It Fails:** Use `cached_outputs/D4_3_chain_of_thought.txt`.

### D4.4 — Structured JSON with Pydantic (`demos/M4_prompt_engineering/D4_4_structured_json.ipynb`)
- **Goal:** Use `llm.with_structured_output(TicketTriage)` to guarantee valid JSON fields.
- **Duration:** 20 minutes.
- **Expected Output:** Validated `TicketTriage` instance and pretty-printed JSON.
- **If It Fails:** Use `cached_outputs/D4_4_structured_json.txt`.

### D4.5 — Core Enterprise Use Cases (`demos/M4_prompt_engineering/D4_5_use_cases.ipynb`)
- **Goal:** Show email generation, ticket thread summarization, and context-only Q&A.
- **Duration:** 20 minutes.
- **Expected Output:** Three clearly separated sections printed cleanly.
- **If It Fails:** Use `cached_outputs/D4_5_use_cases.txt`.

---

## Module 5: LangChain & HelpDesk UI (3 hr)

### D5.1 — Model Wrapper & ChatPromptTemplate (`demos/M5_langchain/D5_1_model_and_prompts.ipynb`)
- **Goal:** Separate prompt templates from application logic with `ChatPromptTemplate`.
- **Duration:** 20 minutes.
- **Expected Output:** 2 formatted messages + polite Northwind response.
- **If It Fails:** Use `cached_outputs/D5_1_model_and_prompts.txt`.

### D5.2 — LCEL Triage Chain (`demos/M5_langchain/D5_2_lcel_triage.ipynb`)
- **Goal:** Compose `prompt | llm | StrOutputParser()` and `prompt | llm.with_structured_output(...)`.
- **Duration:** 25 minutes.
- **Expected Output:** Plain string reply + structured `TriageDecision` dict.
- **If It Fails:** Use `cached_outputs/D5_2_lcel_triage.txt`.

### D5.3 — Conversation Memory (`demos/M5_langchain/D5_3_conversation_memory.ipynb`)
- **Goal:** Demonstrate `RunnableWithMessageHistory` + `InMemoryChatMessageHistory` across turns.
- **Duration:** 25 minutes.
- **Talking Points:** Point out why `ConversationBufferMemory` is legacy and how `session_id` isolates concurrent users.
- **Expected Output:** Turn 2 recalls `Maya` and order `#1042`; 4 messages stored.
- **If It Fails:** Use `cached_outputs/D5_3_conversation_memory.txt`.

### D5.4 — Streamlit HelpDesk Chat (`demos/M5_langchain/D5_4_streamlit_helpdesk.ipynb`)
- **Goal:** Launch `streamlit run apps/helpdesk_chat/app.py` live and verify with `AppTest`.
- **Duration:** 25 minutes.
- **Expected Output:** Interactive chat UI in browser (or `AppTest` pass in notebook).
- **If It Fails:** Run with `--server.port 8502` or show `cached_outputs/D5_4_streamlit_helpdesk.txt`.

---

## Module 6: Agents & Multi-Agent LangGraph (2.5 hr)

### D6.1 — Plain LLM vs Agent (`demos/M6_agents/D6_1_llm_vs_agent.ipynb`)
- **Goal:** Show a plain LLM cannot access `orders.json`, while `create_agent` calls `get_order_status("1042")`.
- **Duration:** 20 minutes.
- **Expected Output:** Agent reports `In Transit`, `Northwind Express`, ETA `2026-12-28`.
- **If It Fails:** Use `cached_outputs/D6_1_llm_vs_agent.txt`.

### D6.2 — Custom Tools (`demos/M6_agents/D6_2_custom_tools.ipynb`)
- **Goal:** Inspect `@tool` schemas and test `get_order_status`, `calculate_refund`, and `search_faq`.
- **Duration:** 20 minutes.
- **Expected Output:** Tool argument schemas + 4 direct tool invocation outputs.
- **If It Fails:** Use `cached_outputs/D6_2_custom_tools.txt`.

### D6.3 — Agent Intermediate Steps (`demos/M6_agents/D6_3_agent_steps.ipynb`)
- **Goal:** Print the full message trace (`Human -> AIMessage(tool_calls) -> ToolMessage -> Final AIMessage`).
- **Duration:** 20 minutes.
- **Expected Output:** Visible multi-tool trace for order 1042 + refund calculation.
- **If It Fails:** Use `cached_outputs/D6_3_agent_steps.txt`.

### D6.4 — LangGraph Multi-Agent Supervisor (`demos/M6_agents/D6_4_multiagent_supervisor.ipynb`)
- **Goal:** Route requests via a `StateGraph` supervisor to `orders` and `billing` specialist agents, then compare LangGraph vs CrewAI vs AutoGen/Microsoft Agent Framework.
- **Duration:** 30 minutes.
- **Expected Output:** Supervisor routes order query to `[Orders Agent]` and refund query to `[Billing Agent]`.
- **If It Fails:** Use `cached_outputs/D6_4_multiagent_supervisor.txt`.

---

## Module 7: RAG & Evaluation (3 hr)

### D7.1 — Without RAG vs With RAG (`demos/M7_rag/D7_1_no_rag_vs_rag.ipynb`)
- **Goal:** Show why private company rules (`31-45 days = 15% store credit restocking fee`) require RAG.
- **Duration:** 20 minutes.
- **Expected Output:** Without RAG replies `"I don't know"`; With RAG retrieves `returns_policy.md` and answers accurately.
- **If It Fails:** Use `cached_outputs/D7_1_no_rag_vs_rag.txt`.

### D7.2 — Loaders & Splitting (`demos/M7_rag/D7_2_loaders_and_splitting.ipynb`)
- **Goal:** Load `.md` + `.pdf` policies and inspect `RecursiveCharacterTextSplitter` chunk statistics.
- **Duration:** 20 minutes.
- **Expected Output:** 7 source docs split into ~18–25 chunks with chunk size table.
- **If It Fails:** Re-run `python data/generate_data.py`; fallback to `cached_outputs/D7_2_loaders_and_splitting.txt`.

### D7.3 — FAISS vs Chroma (`demos/M7_rag/D7_3_faiss_vs_chroma.ipynb`)
- **Goal:** Compare build speed, persistence, and retrieval between FAISS and Chroma on identical chunks.
- **Duration:** 20 minutes.
- **Expected Output:** Both return `hr_leave_policy.md` as top-1 hit for PTO question.
- **If It Fails:** Use `cached_outputs/D7_3_faiss_vs_chroma.txt`.

### D7.4 — RAG with Source Citations (`demos/M7_rag/D7_4_rag_citations.ipynb`)
- **Goal:** Ground answers with `[filename | chunk N]` citations and `"I don't know"` abstention.
- **Duration:** 25 minutes.
- **Expected Output:** Privacy & IT security questions include citations; cafeteria menu question returns `"I don't know"`.
- **If It Fails:** Use `cached_outputs/D7_4_rag_citations.txt`.

### D7.5 — RAG Evaluation (`demos/M7_rag/D7_5_rag_evaluation.ipynb`)
- **Goal:** Measure Retrieval `Hit Rate@3` across 10 policy questions and run an LLM-as-judge groundedness check, discussing judge biases.
- **Duration:** 25 minutes.
- **Expected Output:** 10-row evaluation DataFrame with `Hit Rate@3` (expected >= 90%) and judge scores.
- **If It Fails:** Use `cached_outputs/D7_5_rag_evaluation.txt`.
