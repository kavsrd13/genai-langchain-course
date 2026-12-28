"""Build M1-M3 instructor demos and student starter/solution notebooks."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.nb_utils import BOOTSTRAP_CODE, lab_check_cell, save_notebook


def build_m1_m3_demos() -> list[Path]:
    created: list[Path] = []

    # D1.1 Spam Detection Three Ways
    created.append(save_notebook(
        ROOT / "demos/M1_evolution_of_ai/D1_1_spam_detection.ipynb",
        [
            ("markdown", "# Demo D1.1: Spam Detection Three Ways (Rules vs ML vs LLM)\n\n"
             "Compare three generations of AI on `data/messages_spam.csv`:\n"
             "1. **Keyword rules** (1980s–1990s heuristic programming)\n"
             "2. **Classical Machine Learning** (`TfidfVectorizer` + `LogisticRegression`)\n"
             "3. **Generative AI / LLM prompt** (`get_llm()`)\n\n"
             "We also inspect edge cases where each approach fails."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from common.llm import get_llm

df = pd.read_csv(COURSE_ROOT / "data" / "messages_spam.csv")
print(f"Loaded {len(df)} messages:", df["label"].value_counts().to_dict())
df.head()'''),
            ("code", '''# 1. Keyword Rules approach
SPAM_KEYWORDS = ["free", "win", "winner", "prize", "claim", "urgent", "offer", "click here"]

def rule_classifier(text: str) -> str:
    lower = text.lower()
    return "spam" if any(kw in lower for kw in SPAM_KEYWORDS) else "ham"

df["rule_pred"] = df["text"].apply(rule_classifier)
print(f"Rule-based accuracy: {accuracy_score(df['label'], df['rule_pred']):.2%}")'''),
            ("code", '''# 2. Classical ML approach (TF-IDF + Logistic Regression)
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.3, random_state=42, stratify=df["label"]
)
vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

clf = LogisticRegression(random_state=42, max_iter=500)
clf.fit(X_train_vec, y_train)
ml_preds = clf.predict(X_test_vec)
print(f"Classical ML test accuracy: {accuracy_score(y_test, ml_preds):.2%}")'''),
            ("code", '''# 3. LLM Prompt approach on tricky edge cases where Rules and ML can struggle
llm = get_llm(temperature=0.0)

tricky_cases = [
    ("Hi team, feel free to check our special offer slides before tomorrow's sync.", "ham"),
    ("We noticed suspicious activity on your tax refund. Submit SSN to release funds.", "spam"),
    ("Northwind Retail: We offer a 30-day return window on all electronics.", "ham"),
    ("Your crypto wallet requires urgent KYC synchronization to avoid permanent freeze.", "spam"),
]

rows = []
for msg, expected in tricky_cases:
    r_pred = rule_classifier(msg)
    m_pred = clf.predict(vectorizer.transform([msg]))[0]
    prompt = (
        "Classify the following message as SPAM or HAM. Reply with one word only (SPAM or HAM).\\n\\n"
        f"Message: {msg}"
    )
    l_pred = llm.invoke(prompt).content.strip().lower()
    l_pred = "spam" if "spam" in l_pred else "ham"
    rows.append({"message": msg[:55] + "...", "expected": expected, "rules": r_pred, "ml": m_pred, "llm": l_pred})

pd.DataFrame(rows)'''),
            ("markdown", "### Key Takeaway\n"
             "- **Rules** trigger false positives on legitimate messages containing `'free'` or `'offer'`.\n"
             "- **Classical ML** needs labeled training data and can miss rare vocabulary.\n"
             "- **LLMs** understand intent and context zero-shot, at higher latency and per-token cost."),
        ],
    ))

    # D2.1 Supervised Learning: Logistic Regression on customer_churn.csv
    created.append(save_notebook(
        ROOT / "demos/M2_ml_paradigms/D2_1_supervised_churn.ipynb",
        [
            ("markdown", "# Demo D2.1: Supervised Learning — Customer Churn Classification\n\n"
             "Train a `LogisticRegression` classifier on `data/customer_churn.csv`, report accuracy, "
             "precision, and recall, and plot a confusion matrix."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(COURSE_ROOT / "data" / "customer_churn.csv")
features = ["tenure_months", "monthly_spend", "support_tickets", "days_since_last_order", "loyalty_member"]
X = df[features]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = LogisticRegression(random_state=42)
model.fit(X_train_s, y_train)
preds = model.predict(X_test_s)

print(f"Accuracy : {accuracy_score(y_test, preds):.3f}")
print(f"Precision: {precision_score(y_test, preds):.3f}")
print(f"Recall   : {recall_score(y_test, preds):.3f}")'''),
            ("code", '''cm = confusion_matrix(y_test, preds)
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=["Retained (0)", "Churned (1)"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Northwind Customer Churn — Confusion Matrix")
plt.tight_layout()
plt.show()'''),
        ],
    ))

    # D2.2 Unsupervised Learning: K-Means + Elbow + Cluster Plot
    created.append(save_notebook(
        ROOT / "demos/M2_ml_paradigms/D2_2_unsupervised_kmeans.ipynb",
        [
            ("markdown", "# Demo D2.2: Unsupervised Learning — K-Means Customer Segmentation\n\n"
             "Find natural Northwind customer segments without labels using K-Means clustering, "
             "an elbow curve, and a 2-D cluster visualization."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(COURSE_ROOT / "data" / "customer_churn.csv")
features = ["tenure_months", "monthly_spend", "support_tickets", "days_since_last_order"]
X_scaled = StandardScaler().fit_transform(df[features])

inertias = []
k_values = range(1, 9)
for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(list(k_values), inertias, marker="o")
ax.set_xlabel("Number of clusters (k)")
ax.set_ylabel("Inertia (SSE)")
ax.set_title("Elbow Method for Optimal k")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()'''),
            ("code", '''kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)

fig, ax = plt.subplots(figsize=(7, 5))
scatter = ax.scatter(df["tenure_months"], df["monthly_spend"], c=df["cluster"], cmap="viridis", alpha=0.75)
ax.set_xlabel("Tenure (months)")
ax.set_ylabel("Monthly Spend ($)")
ax.set_title("Customer Segments (k=3)")
plt.colorbar(scatter, ax=ax, label="Cluster")
plt.tight_layout()
plt.show()

df.groupby("cluster")[features].mean().round(1)'''),
        ],
    ))

    # D2.3 Reinforcement Learning: Epsilon-Greedy Multi-Armed Bandit
    created.append(save_notebook(
        ROOT / "demos/M2_ml_paradigms/D2_3_rl_bandit.ipynb",
        [
            ("markdown", "# Demo D2.3: Reinforcement Learning — Epsilon-Greedy Multi-Armed Bandit\n\n"
             "Simulate choosing between 3 HelpDesk banner variants with unknown click-through probabilities "
             "and compare exploration rates `epsilon = 0.0, 0.1, 0.3`."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import matplotlib.pyplot as plt
import numpy as np

TRUE_PROBS = [0.20, 0.45, 0.70]  # Variant C is best, unknown to the agent
N_STEPS = 500

def run_bandit(epsilon: float, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q_est = np.zeros(len(TRUE_PROBS))
    counts = np.zeros(len(TRUE_PROBS))
    rewards = np.zeros(N_STEPS)

    for step in range(N_STEPS):
        if rng.random() < epsilon:
            arm = int(rng.integers(0, len(TRUE_PROBS)))
        else:
            arm = int(np.argmax(q_est))
        reward = 1.0 if rng.random() < TRUE_PROBS[arm] else 0.0
        counts[arm] += 1
        q_est[arm] += (reward - q_est[arm]) / counts[arm]
        rewards[step] = reward
    return np.cumsum(rewards) / np.arange(1, N_STEPS + 1)

fig, ax = plt.subplots(figsize=(7, 4))
for eps in [0.0, 0.1, 0.3]:
    avg_rewards = run_bandit(eps)
    ax.plot(avg_rewards, label=f"epsilon = {eps}")
ax.axhline(max(TRUE_PROBS), linestyle="--", color="gray", label="Optimal (0.70)")
ax.set_xlabel("Step")
ax.set_ylabel("Cumulative Average Reward")
ax.set_title("Multi-Armed Bandit: Exploration vs Exploitation")
ax.legend()
plt.tight_layout()
plt.show()'''),
        ],
    ))

    # D2.4 ML Lifecycle: Train -> Evaluate -> Save (joblib) -> Load -> Predict
    created.append(save_notebook(
        ROOT / "demos/M2_ml_paradigms/D2_4_ml_lifecycle.ipynb",
        [
            ("markdown", "# Demo D2.4: End-to-End ML Lifecycle (Train, Save, Load, Predict)\n\n"
             "Package preprocessing and Logistic Regression in a `scikit-learn` `Pipeline`, save it with "
             "`joblib`, reload it from disk, and score unseen Northwind customers."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import tempfile
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(COURSE_ROOT / "data" / "customer_churn.csv")
features = ["tenure_months", "monthly_spend", "support_tickets", "days_since_last_order", "loyalty_member"]
X_train, X_test, y_train, y_test = train_test_split(df[features], df["churned"], test_size=0.2, random_state=42)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(random_state=42)),
])
pipeline.fit(X_train, y_train)
print(f"Test accuracy before saving: {accuracy_score(y_test, pipeline.predict(X_test)):.3f}")

artifact_path = Path(tempfile.gettempdir()) / "northwind_churn_pipeline.joblib"
joblib.dump(pipeline, artifact_path)
print(f"Saved model artifact to {artifact_path}")'''),
            ("code", '''loaded_pipeline = joblib.load(artifact_path)

new_customers = pd.DataFrame([
    {"tenure_months": 3, "monthly_spend": 45.0, "support_tickets": 5, "days_since_last_order": 85, "loyalty_member": 0},
    {"tenure_months": 42, "monthly_spend": 180.0, "support_tickets": 0, "days_since_last_order": 7, "loyalty_member": 1},
])
new_customers["churn_prob"] = loaded_pipeline.predict_proba(new_customers)[:, 1].round(3)
new_customers["predicted_churn"] = loaded_pipeline.predict(new_customers[features])
new_customers'''),
        ],
    ))

    # D3.1 Tokenization (tiktoken + Hugging Face tokenizer)
    created.append(save_notebook(
        ROOT / "demos/M3_genai_llms/D3_1_tokenization.ipynb",
        [
            ("markdown", "# Demo D3.1: Tokenization with tiktoken & Hugging Face\n\n"
             "Compare subword tokenization between OpenAI's BPE tokenizer (`tiktoken`) and "
             "Hugging Face's `distilbert-base-uncased` WordPiece tokenizer."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import tiktoken
from transformers import AutoTokenizer

sample_text = "Northwind Retail's order #1042 ships via Northwind Express — refund processing takes 3-5 days!"

enc = tiktoken.get_encoding("cl100k_base")
bpe_ids = enc.encode(sample_text)
bpe_pieces = [enc.decode_single_token_bytes(tid).decode("utf-8", errors="replace") for tid in bpe_ids]

print(f"tiktoken (cl100k_base) count: {len(bpe_ids)}")
print("Tokens:", bpe_pieces[:20])'''),
            ("code", '''hf_tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
hf_tokens = hf_tok.tokenize(sample_text)
print(f"HuggingFace (distilbert-base-uncased) count: {len(hf_tokens)}")
print("Tokens:", hf_tokens[:20])'''),
        ],
    ))

    # D3.2 Embeddings + Cosine Similarity + 2D Projection
    created.append(save_notebook(
        ROOT / "demos/M3_genai_llms/D3_2_embeddings.ipynb",
        [
            ("markdown", "# Demo D3.2: Text Embeddings, Cosine Similarity & 2-D Projection\n\n"
             "Embed 6 sentences locally with `all-MiniLM-L6-v2`, compute pairwise cosine similarity, "
             "and project the 384-D vectors into 2-D using PCA."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from common.llm import get_embeddings

sentences = [
    "How do I return a damaged speaker for a refund?",
    "What is Northwind's 30-day return and refund policy?",
    "When will my shipped package arrive?",
    "How can I track my delivery status?",
    "Resetting my corporate VPN password with MFA.",
    "Employee paid time off and parental leave rules.",
]

emb = get_embeddings("local")
vectors = np.array(emb.embed_documents(sentences))
sim_matrix = cosine_similarity(vectors)
pd.DataFrame(sim_matrix.round(2), index=[f"S{i+1}" for i in range(6)], columns=[f"S{i+1}" for i in range(6)])'''),
            ("code", '''coords = PCA(n_components=2, random_state=42).fit_transform(vectors)
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(coords[:, 0], coords[:, 1], s=90, color="#2563eb")
for idx, txt in enumerate(sentences):
    ax.annotate(f"S{idx+1}: {txt[:28]}...", (coords[idx, 0] + 0.01, coords[idx, 1] + 0.01), fontsize=8)
ax.set_title("2-D PCA Projection of Sentence Embeddings")
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
ax.grid(alpha=0.25)
plt.tight_layout()
plt.show()'''),
        ],
    ))

    # D3.3 Attention Heatmap from DistilBERT
    created.append(save_notebook(
        ROOT / "demos/M3_genai_llms/D3_3_attention.ipynb",
        [
            ("markdown", "# Demo D3.3: Visualizing Self-Attention Weights (DistilBERT)\n\n"
             "Inspect Layer 1, Head 1 self-attention weights from `distilbert-base-uncased` on a "
             "Northwind customer sentence."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import matplotlib.pyplot as plt
import torch
from transformers import AutoModel, AutoTokenizer

sentence = "The customer returned the speaker because it was damaged."
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained("distilbert-base-uncased", attn_implementation="eager")

inputs = tokenizer(sentence, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs, output_attentions=True)

# Layer 0, batch 0, head 0
attn = outputs.attentions[0][0, 0].numpy()
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(attn, cmap="YlGnBu")
ax.set_xticks(range(len(tokens)))
ax.set_yticks(range(len(tokens)))
ax.set_xticklabels(tokens, rotation=45, ha="right")
ax.set_yticklabels(tokens)
ax.set_title("DistilBERT Self-Attention Heatmap (Layer 1, Head 1)")
plt.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.show()'''),
        ],
    ))

    # D3.4 Hosted vs Open-Source (Ollama)
    created.append(save_notebook(
        ROOT / "demos/M3_genai_llms/D3_4_hosted_vs_opensource.ipynb",
        [
            ("markdown", "# Demo D3.4: Hosted LLM vs Open-Source (Ollama)\n\n"
             "Send the exact same HelpDesk prompt to a hosted provider (`openai`) and a local open-source "
             "model (`ollama`), comparing answer style and latency."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import time
import pandas as pd
from common.llm import get_llm

prompt = "In two sentences, explain why clear return policies increase customer trust in e-commerce."

configs = [
    ("Hosted (openai / demo fallback)", "openai", None),
    ("Open-Source (ollama llama3.2 / demo fallback)", "ollama", "llama3.2"),
    ("Open-Source (ollama mistral / demo fallback)", "ollama", "mistral"),
]

results = []
for label, provider, model_name in configs:
    llm = get_llm(provider=provider, model=model_name, temperature=0.0)
    t0 = time.perf_counter()
    reply = llm.invoke(prompt).content.strip()
    elapsed = round(time.perf_counter() - t0, 3)
    results.append({
        "Config": label,
        "Impl": type(llm).__name__,
        "Latency (s)": elapsed,
        "Response": reply[:140] + ("..." if len(reply) > 140 else ""),
    })

pd.DataFrame(results)'''),
        ],
    ))

    # D3.5 Temperature Effects (0, 0.7, 1.2)
    created.append(save_notebook(
        ROOT / "demos/M3_genai_llms/D3_5_temperature.ipynb",
        [
            ("markdown", "# Demo D3.5: Temperature Effects (0.0 vs 0.7 vs 1.2)\n\n"
             "Run the same tagline prompt three times at `temperature = 0.0`, `0.7`, and `1.2` to observe "
             "deterministic vs creative sampling."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import pandas as pd
from common.llm import get_llm

prompt = "Write a short 1-line tagline for Northwind Retail."
rows = []

for temp in [0.0, 0.7, 1.2]:
    llm = get_llm(temperature=temp)
    for run in range(1, 4):
        answer = llm.invoke(prompt).content.strip()
        rows.append({"temperature": temp, "run": run, "output": answer})

pd.DataFrame(rows)'''),
        ],
    ))

    return created


def build_m1_m3_labs() -> list[Path]:
    created: list[Path] = []

    # L1: Compare rules vs ML vs LLM on 10 messages
    l1_intro = (
        "# Lab L1: Comparing Rules, ML, and LLMs on Spam Messages\n\n"
        "- **Estimated time:** 15 minutes\n"
        "- **Objective:** Compare keyword rules, a scikit-learn classifier, and an LLM prompt on 10 held-out messages.\n\n"
        "### Background\n"
        "Not every NLP task needs a frontier LLM. Rule-based filters are instant and free, classical ML learns "
        "patterns from labeled examples, and LLMs generalize zero-shot across tricky phrasing. In this lab you "
        "will benchmark all three on 10 messages from `data/messages_spam.csv`.\n\n"
        "### Steps\n"
        "1. Run the setup cells to split `data/messages_spam.csv` into `train_df` and `test_df` (10 messages).\n"
        "2. Implement `rule_predict(text)` using `SPAM_WORDS`.\n"
        "3. Fit `TfidfVectorizer` + `LogisticRegression` on `train_df` (`X_train = vectorizer.fit_transform(train_df[\"text\"])` and `clf.fit(X_train, train_df[\"label\"])`).\n"
        "4. Implement `llm_predict(text, model)` using `get_llm()`.\n"
        "5. Build `results_df` with predictions from all three methods, save (`Ctrl+S`), and run the check cell."
    )
    l1_setup = '''import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from common.llm import get_llm

df = pd.read_csv(COURSE_ROOT / "data" / "messages_spam.csv")
train_df = df.iloc[:-10].copy()
test_df = df.iloc[-10:].copy()
print(f"Train rows: {len(train_df)}, Eval rows: {len(test_df)}")'''

    l1_starter_todo = '''# TODO 1: Implement rule_predict(text) returning "spam" or "ham"
SPAM_WORDS = ["free", "win", "prize", "claim", "urgent", "offer"]

def rule_predict(text: str) -> str:
    # Hint: check if any keyword in SPAM_WORDS appears in text.lower()
    return "ham"

# Step 2: Fit a TF-IDF + LogisticRegression model on train_df
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(train_df["text"])
clf = LogisticRegression(random_state=42)
clf.fit(X_train, train_df["label"])

# TODO 3: Implement llm_predict(text, llm) returning "spam" or "ham"
llm = get_llm(temperature=0.0)
def llm_predict(text: str, model=llm) -> str:
    # Hint: call model.invoke(...) and normalize output to "spam" or "ham"
    return "ham"

# TODO 4: Build results_df with columns: text, true_label, rule_pred, ml_pred, llm_pred
results_df = pd.DataFrame({
    "text": test_df["text"],
    "true_label": test_df["label"],
    "rule_pred": [rule_predict(t) for t in test_df["text"]],
    "ml_pred": ["ham"] * len(test_df),  # Replace with clf.predict(vectorizer.transform(test_df["text"]))
    "llm_pred": [llm_predict(t) for t in test_df["text"]],
})
results_df'''

    l1_solution = '''SPAM_WORDS = ["free", "win", "prize", "claim", "urgent", "offer", "click here"]

def rule_predict(text: str) -> str:
    lower = text.lower()
    return "spam" if any(w in lower for w in SPAM_WORDS) else "ham"

vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
X_train = vectorizer.fit_transform(train_df["text"])
clf = LogisticRegression(random_state=42, max_iter=500)
clf.fit(X_train, train_df["label"])

llm = get_llm(temperature=0.0)
def llm_predict(text: str, model=llm) -> str:
    resp = model.invoke(f"Classify as SPAM or HAM (one word): {text}").content.strip().lower()
    return "spam" if "spam" in resp else "ham"

ml_preds = list(clf.predict(vectorizer.transform(test_df["text"])))
results_df = pd.DataFrame({
    "text": test_df["text"].values,
    "true_label": test_df["label"].values,
    "rule_pred": [rule_predict(t) for t in test_df["text"]],
    "ml_pred": ml_preds,
    "llm_pred": [llm_predict(t) for t in test_df["text"]],
})
for col in ["rule_pred", "ml_pred", "llm_pred"]:
    acc = (results_df[col] == results_df["true_label"]).mean()
    print(f"{col} accuracy: {acc:.0%}")
results_df'''

    l1_expected = (
        "### Expected Output\n"
        "`results_df` has 10 rows and columns `['text', 'true_label', 'rule_pred', 'ml_pred', 'llm_pred']`, "
        "with each prediction in `{'spam', 'ham'}`.\n\n"
        "### Optional Stretch\n"
        "Add two custom tricky messages of your own and check which method gets them right."
    )

    for folder, body in [("starter", l1_starter_todo), ("solutions", l1_solution)]:
        rel = f"labs/{folder}/L1_spam_comparison.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l1_intro),
            ("code", BOOTSTRAP_CODE),
            ("code", l1_setup),
            ("code", body),
            ("markdown", l1_expected),
            ("code", lab_check_cell("L1", rel)),
        ]))

    # L2: Train, evaluate, save and reload a classifier; predict on 5 new rows
    l2_intro = (
        "# Lab L2: Supervised ML Lifecycle — Churn Classifier\n\n"
        "- **Estimated time:** 30 minutes\n"
        "- **Objective:** Train a churn classifier, evaluate accuracy/precision/recall, save it with `joblib`, "
        "reload it, and predict on 5 new customer rows.\n\n"
        "### Background\n"
        "Production ML models must be packaged with their preprocessing steps, persisted to disk, and reloaded "
        "cleanly for inference. Wrapping `StandardScaler` and `LogisticRegression` in a `Pipeline` prevents training/serving skew."
    )
    l2_setup = '''import tempfile
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(COURSE_ROOT / "data" / "customer_churn.csv")
FEATURES = ["tenure_months", "monthly_spend", "support_tickets", "days_since_last_order", "loyalty_member"]'''

    l2_starter = '''# TODO 1: Split df[FEATURES] and df["churned"] into train/test sets (random_state=42)
# TODO 2: Build and fit a Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
# TODO 3: Compute metrics dict {"accuracy": ..., "precision": ..., "recall": ...}
# TODO 4: Save with joblib to model_path, reload into reloaded_model, and predict on new_rows (5 rows)

model_path = Path(tempfile.gettempdir()) / "lab_l2_churn.joblib"
metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0}
new_rows = df[FEATURES].head(5).copy()
predictions = [0] * 5'''

    l2_solution = '''X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df["churned"], test_size=0.25, random_state=42, stratify=df["churned"]
)
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(random_state=42)),
])
pipeline.fit(X_train, y_train)
test_preds = pipeline.predict(X_test)

metrics = {
    "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
    "precision": round(float(precision_score(y_test, test_preds)), 4),
    "recall": round(float(recall_score(y_test, test_preds)), 4),
}
print("Metrics:", metrics)

model_path = Path(tempfile.gettempdir()) / "lab_l2_churn.joblib"
joblib.dump(pipeline, model_path)
reloaded_model = joblib.load(model_path)

new_rows = pd.DataFrame([
    {"tenure_months": 2, "monthly_spend": 40.0, "support_tickets": 6, "days_since_last_order": 95, "loyalty_member": 0},
    {"tenure_months": 48, "monthly_spend": 210.0, "support_tickets": 0, "days_since_last_order": 5, "loyalty_member": 1},
    {"tenure_months": 12, "monthly_spend": 95.0, "support_tickets": 2, "days_since_last_order": 40, "loyalty_member": 0},
    {"tenure_months": 24, "monthly_spend": 130.0, "support_tickets": 1, "days_since_last_order": 15, "loyalty_member": 1},
    {"tenure_months": 5, "monthly_spend": 55.0, "support_tickets": 4, "days_since_last_order": 70, "loyalty_member": 0},
])
predictions = reloaded_model.predict(new_rows).tolist()
new_rows["predicted_churn"] = predictions
new_rows'''

    l2_expected = (
        "### Expected Output\n"
        "`metrics` contains `accuracy`, `precision`, `recall` (> 0.70), `model_path` exists on disk, "
        "and `predictions` is a list of 5 binary integers (`0` or `1`).\n\n"
        "### Optional Stretch\n"
        "Swap `LogisticRegression` for `RandomForestClassifier` and compare accuracy."
    )
    for folder, body in [("starter", l2_starter), ("solutions", l2_solution)]:
        rel = f"labs/{folder}/L2_ml_classifier_lifecycle.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l2_intro),
            ("code", BOOTSTRAP_CODE),
            ("code", l2_setup),
            ("code", body),
            ("markdown", l2_expected),
            ("code", lab_check_cell("L2", rel)),
        ]))

    # L3.1: Count tokens for 5 prompts and estimate cost
    l31_intro = (
        "# Lab L3.1: Token Counting & Cost Estimation\n\n"
        "- **Estimated time:** 15 minutes\n"
        "- **Objective:** Count tokens for 5 prompts and estimate USD cost using `MODEL_PRICING_PER_1M` in `common/utils.py`.\n\n"
        "### Background\n"
        "LLM APIs bill per token, not per word. Knowing how prompt length translates to token counts and dollar cost "
        "is essential before deploying customer-facing assistants at scale."
    )
    l31_setup = '''import pandas as pd
from common.utils import MODEL_PRICING_PER_1M, count_tokens, estimate_cost

PROMPTS = [
    "Where is order #1042?",
    "Summarize Northwind Retail's 30-day return policy in three bullet points.",
    "Draft a polite apology email to a customer whose wireless speaker arrived damaged and offer a free replacement.",
    "Classify this support ticket into Billing, Shipping, or Account and suggest the next support step.",
    "Compare Standard Shipping ($6.99, free over $50) vs Express Shipping ($14.99) for a $45 order.",
]
print("Available pricing models:", list(MODEL_PRICING_PER_1M.keys()))'''

    l31_starter = '''# TODO: Implement analyze_prompts(prompts, model="gpt-4o-mini", assumed_output_tokens=120)
# Return a DataFrame with columns: ["prompt", "input_tokens", "output_tokens", "estimated_cost_usd"]
def analyze_prompts(prompts: list[str], model: str = "gpt-4o-mini", assumed_output_tokens: int = 120) -> pd.DataFrame:
    # Hint: use count_tokens(p, model) and estimate_cost(in_toks, assumed_output_tokens, model)
    return pd.DataFrame()

cost_df = analyze_prompts(PROMPTS)
cost_df'''

    l31_solution = '''def analyze_prompts(prompts: list[str], model: str = "gpt-4o-mini", assumed_output_tokens: int = 120) -> pd.DataFrame:
    rows = []
    for p in prompts:
        in_tokens = count_tokens(p, model=model)
        cost = estimate_cost(in_tokens, assumed_output_tokens, model=model)
        rows.append({
            "prompt": p,
            "input_tokens": in_tokens,
            "output_tokens": assumed_output_tokens,
            "estimated_cost_usd": cost,
        })
    return pd.DataFrame(rows)

cost_df = analyze_prompts(PROMPTS, model="gpt-4o-mini")
print(f"Total estimated cost for 5 calls: ${cost_df['estimated_cost_usd'].sum():.6f}")
cost_df'''

    l31_expected = (
        "### Expected Output\n"
        "`cost_df` has 5 rows and columns `['prompt', 'input_tokens', 'output_tokens', 'estimated_cost_usd']`.\n\n"
        "### Optional Stretch\n"
        "Multiply the total cost by 100,000 monthly tickets and compare `gpt-4o-mini` vs `gpt-4o`."
    )
    for folder, body in [("starter", l31_starter), ("solutions", l31_solution)]:
        rel = f"labs/{folder}/L3_1_token_counting_and_cost.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l31_intro),
            ("code", BOOTSTRAP_CODE),
            ("code", l31_setup),
            ("code", body),
            ("markdown", l31_expected),
            ("code", lab_check_cell("L3_1", rel)),
        ]))

    # L3.2: Find 3 most similar FAQ questions using embeddings
    l32_intro = (
        "# Lab L3.2: Semantic FAQ Search with Embeddings\n\n"
        "- **Estimated time:** 20 minutes\n"
        "- **Objective:** Find the top 3 most similar FAQ questions to a user query using cosine similarity.\n\n"
        "### Background\n"
        "Keyword search fails when customers phrase questions differently from your FAQ. Sentence embeddings "
        "map semantically similar sentences close together in vector space."
    )
    l32_setup = '''import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from common.llm import get_embeddings

FAQS = [
    "How many days do I have to return an unopened item?",
    "Is return shipping free for damaged products?",
    "How long does standard domestic shipping take?",
    "What is covered by the 1-year hardware warranty?",
    "How do I reset my Northwind account password?",
    "Do you sell customer personal data to advertisers?",
    "How do I earn and redeem Northwind Loyalty points?",
    "Can I get express 1-2 day delivery on my order?",
]
embeddings = get_embeddings("local")'''

    l32_starter = '''# TODO: Implement find_top_faqs(query, faqs=FAQS, top_k=3)
# Return a list of (faq_question, similarity_score) sorted highest-first.
def find_top_faqs(query: str, faqs: list[str] = FAQS, top_k: int = 3) -> list[tuple[str, float]]:
    # Hint: use embeddings.embed_documents(faqs) and embeddings.embed_query(query), then cosine_similarity
    return []

top_matches = find_top_faqs("My speaker arrived cracked, can I send it back without paying postage?")
top_matches'''

    l32_solution = '''def find_top_faqs(query: str, faqs: list[str] = FAQS, top_k: int = 3) -> list[tuple[str, float]]:
    doc_vecs = np.array(embeddings.embed_documents(faqs))
    q_vec = np.array(embeddings.embed_query(query)).reshape(1, -1)
    scores = cosine_similarity(q_vec, doc_vecs)[0]
    ranked_idx = np.argsort(scores)[::-1][:top_k]
    return [(faqs[i], round(float(scores[i]), 4)) for i in ranked_idx]

top_matches = find_top_faqs("My speaker arrived cracked, can I send it back without paying postage?")
for q, s in top_matches:
    print(f"[{s:.4f}] {q}")'''

    l32_expected = (
        "### Expected Output\n"
        "`top_matches` returns 3 `(question, score)` tuples, with damaged-return/return FAQs ranked at the top.\n\n"
        "### Optional Stretch\n"
        "Precompute `doc_vecs` once outside the function so repeated queries run in milliseconds."
    )
    for folder, body in [("starter", l32_starter), ("solutions", l32_solution)]:
        rel = f"labs/{folder}/L3_2_faq_semantic_search.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l32_intro),
            ("code", BOOTSTRAP_CODE),
            ("code", l32_setup),
            ("code", body),
            ("markdown", l32_expected),
            ("code", lab_check_cell("L3_2", rel)),
        ]))

    # L3.3: Compare two models on 5 prompts
    l33_intro = (
        "# Lab L3.3: Comparing Two LLM Configurations\n\n"
        "- **Estimated time:** 20 minutes\n"
        "- **Objective:** Run 5 HelpDesk prompts against two model configurations and record responses and latency.\n\n"
        "### Background\n"
        "Choosing between hosted APIs and local models—or between temperature settings—requires structured side-by-side testing."
    )
    l33_setup = '''import time
import pandas as pd
from common.llm import get_llm

TEST_PROMPTS = [
    "Summarize Northwind's 30-day return rule in one sentence.",
    "Write a friendly greeting for a HelpDesk chatbot.",
    "Write a short 1-line tagline for Northwind Retail.",
    "Explain what an embedding vector is to a non-technical manager.",
    "Classify this message: 'I was charged twice for order 1042!'",
]'''

    l33_starter = '''# TODO: Instantiate two models using get_llm(...) and implement compare_models(prompts, llm_a, llm_b)
# Return a DataFrame with columns: ["prompt", "model_a_output", "model_a_latency_s", "model_b_output", "model_b_latency_s"]
llm_a = get_llm(temperature=0.0)
llm_b = get_llm(provider="ollama", temperature=0.7)

def compare_models(prompts: list[str], model_a, model_b) -> pd.DataFrame:
    return pd.DataFrame()

comparison_df = compare_models(TEST_PROMPTS, llm_a, llm_b)
comparison_df'''

    l33_solution = '''llm_a = get_llm(temperature=0.0)
llm_b = get_llm(provider="ollama", temperature=0.7)

def compare_models(prompts: list[str], model_a, model_b) -> pd.DataFrame:
    rows = []
    for p in prompts:
        t0 = time.perf_counter()
        out_a = model_a.invoke(p).content.strip()
        lat_a = round(time.perf_counter() - t0, 4)

        t1 = time.perf_counter()
        out_b = model_b.invoke(p).content.strip()
        lat_b = round(time.perf_counter() - t1, 4)

        rows.append({
            "prompt": p,
            "model_a_output": out_a,
            "model_a_latency_s": lat_a,
            "model_b_output": out_b,
            "model_b_latency_s": lat_b,
        })
    return pd.DataFrame(rows)

comparison_df = compare_models(TEST_PROMPTS, llm_a, llm_b)
comparison_df'''

    l33_expected = (
        "### Expected Output\n"
        "`comparison_df` contains 5 rows with non-empty outputs and measured latencies for both models.\n\n"
        "### Optional Stretch\n"
        "Add a `token_count` column using `count_tokens()`."
    )
    for folder, body in [("starter", l33_starter), ("solutions", l33_solution)]:
        rel = f"labs/{folder}/L3_3_model_comparison.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l33_intro),
            ("code", BOOTSTRAP_CODE),
            ("code", l33_setup),
            ("code", body),
            ("markdown", l33_expected),
            ("code", lab_check_cell("L3_3", rel)),
        ]))

    return created


if __name__ == "__main__":
    demos = build_m1_m3_demos()
    labs = build_m1_m3_labs()
    print(f"Created {len(demos)} M1-M3 demos and {len(labs)} M1-M3 lab notebooks.")
