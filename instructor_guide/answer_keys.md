# Student Lab Answer Keys & Discussion Points

All solution notebooks live in `labs/solutions/` and are automatically verified by `pytest checks/ -v`.

---

## Module 1 — `L1_spam_comparison.ipynb` (15 min)
- **Key Solution:** `rule_predict` checks `SPAM_WORDS`; `TfidfVectorizer` + `LogisticRegression` trains on `train_df`; `llm_predict` prompts `get_llm(temperature=0.0)` and normalizes to `"spam"` / `"ham"`.
- **Discussion:** Point out false positives from keyword rules on benign sentences containing `"free"` or `"offer"`. Ask students when rules beat LLMs (throughput, zero cost, deterministic compliance).

## Module 2 — `L2_ml_classifier_lifecycle.ipynb` (30 min)
- **Key Solution:** `Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))])`, evaluate accuracy/precision/recall, `joblib.dump`, `joblib.load`, and `.predict(new_rows)`.
- **Discussion:** Why must `StandardScaler` live inside `Pipeline`? Saving a bare classifier without its scaler causes silent prediction errors in production.

### `L2_2_mlflow_experiment_tracking.ipynb` (25 min)
- **Key Solution:** `mlflow.set_tracking_uri(...)`, `mlflow.set_experiment("MLflow Churn Quickstart")`, `mlflow.sklearn.autolog(log_models=True)`, train `LogisticRegression` inside `mlflow.start_run()`, log `test_accuracy`, `test_precision`, `test_recall`, `test_f1`, and query back with `mlflow.search_runs()`.
- **Discussion:** Contrast autologged training metrics vs explicit held-out test metrics; show students the live MLflow UI (`http://127.0.0.1:5000`).

### `L2_3_flaml_automl_churn.ipynb` (30 min)
- **Key Solution:** Run `flaml.AutoML().fit(...)` with `task="classification"`, `metric="f1"`, `time_budget=15`, `eval_method="holdout"`, `mlflow_logging=False`, then log `best_estimator`, test metrics (`test_f1`, `test_roc_auc`), `best_config.json`, `test_confusion_matrix.json`, `flaml_trials.log`, and the FLAML model (`mlflow.sklearn.log_model`).
- **Discussion:** Why disable FLAML's internal `mlflow_logging` (`mlflow_logging=False`) when managing your own parent MLflow run? Prevents nested run/URI conflicts and lets you log held-out test metrics cleanly.

## Module 3
- **`L3_1_token_counting_and_cost.ipynb` (15 min):** Uses `count_tokens()` and `estimate_cost()` with `MODEL_PRICING_PER_1M`. Highlight how system prompts repeated on every turn dominate scale costs.
- **`L3_2_faq_semantic_search.ipynb` (20 min):** Embeds 8 FAQs with `all-MiniLM-L6-v2` and ranks via `cosine_similarity`. Note that `"cracked"` + `"postage"` matches `"damaged"` + `"return shipping"` even with zero exact keyword overlap.
- **`L3_3_model_comparison.ipynb` (20 min):** Benchmarks two `get_llm()` configs on 5 prompts and records wall-clock latency. Discuss quality vs latency vs cost trade-offs.

## Module 4
- **`L4_1_prompt_library.ipynb` (25 min):** Builds `persona_template`, `few_shot_template`, and `cot_template` with `ChatPromptTemplate`.
- **`L4_2_ticket_json_summary.ipynb` (20 min):** Uses `llm.with_structured_output(TicketSummary)` across 5 tickets from `support_tickets.csv`.
- **`L4_3_grounded_qa.ipynb` (20 min):** System/user instructions force `"I don't know"` when context lacks the CEO's birthday. Discuss why abstention is safer than guessing in customer support.

## Module 5
- **`L5_1_lcel_triage_chain.ipynb` (25 min):** `prompt | get_llm().with_structured_output(TicketClassification)`.
- **`L5_2_conversation_memory.ipynb` (20 min):** `RunnableWithMessageHistory` + `InMemoryChatMessageHistory` + `MessagesPlaceholder("history")` recalls `"Priya"` and `"#1044"` on turn 2.
- **`L5_3_streamlit_helpdesk_app.ipynb` (35 min):** Verifies `apps/helpdesk_chat/app.py` with Streamlit's `AppTest` (zero exceptions, >= 2 rendered chat messages).

## Module 6
- **`L6_1_custom_tools.ipynb` (20 min):** `@tool`-decorated `lookup_order(order_id: str) -> str` and `compute_refund_estimate(amount: float, days_since_delivery: int) -> str`.
- **`L6_2_helpdesk_agent.ipynb` (30 min):** Uses `langchain.agents.create_agent` with `[get_order_status, calculate_refund, search_faq]`.
- **`L6_3_agent_edge_cases.ipynb` (15 min):** Probes missing order IDs, unknown order `#9999`, multi-step queries, out-of-scope coding requests, and 40-day late returns. Discuss defensive system prompts and tool error handling.

## Module 7
- **`L7_1_chroma_indexing.ipynb` (25 min):** Loads `.md` + `.pdf` policies, splits with `RecursiveCharacterTextSplitter(450, 60)`, persists in Chroma, and queries top 3 chunks.
- **`L7_2_rag_qa_citations.ipynb` (30 min):** Formats `[source_file]` tags into context, cites source filenames, and abstains on pizza topping question.
- **`L7_3_helpdesk_rag_app.ipynb` (30 min):** Integrates `search_policies` retriever tool into `build_helpdesk_rag_agent()` and verifies `apps/helpdesk_rag/app.py` via `AppTest`.
- **`L7_4_chunk_size_experiment.ipynb` (20 min, Stretch):** Compares `chunk_size` 200 vs 450 vs 900 on `hit_rate_at_2`. Discuss why very tiny chunks lose context and very huge chunks blur topic vectors.
