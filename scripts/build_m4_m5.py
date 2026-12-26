"""Build M4-M5 instructor demos and student starter/solution notebooks."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.nb_utils import BOOTSTRAP_CODE, lab_check_cell, save_notebook


def build_m4_m5_demos() -> list[Path]:
    created: list[Path] = []

    # D4.1 Zero-shot vs Few-shot ticket classification
    created.append(save_notebook(
        ROOT / "demos/M4_prompt_engineering/D4_1_zeroshot_vs_fewshot.ipynb",
        [
            ("markdown", "# Demo D4.1: Zero-Shot vs Few-Shot Ticket Classification\n\n"
             "Compare zero-shot prompting against few-shot prompting on Northwind Retail support tickets "
             "from `data/support_tickets.csv`."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import pandas as pd
from common.llm import get_llm

tickets = pd.read_csv(COURSE_ROOT / "data" / "support_tickets.csv").head(5)
llm = get_llm(temperature=0.0)

def classify_zero_shot(text: str) -> str:
    prompt = (
        "Classify this support ticket into one category (Billing, Shipping, Returns & Warranty, Account, General) "
        "and priority (Low, Medium, High).\\n\\nTicket: " + text
    )
    return llm.invoke(prompt).content.strip()

def classify_few_shot(text: str) -> str:
    prompt = (
        "Classify the support ticket using these examples:\\n"
        "Example 1: 'Charged twice for order #1031' -> Category: Billing | Priority: High\\n"
        "Example 2: 'Where is order #1033? Tracking paused' -> Category: Shipping | Priority: Medium\\n"
        "Example 3: 'Speaker arrived cracked' -> Category: Returns & Warranty | Priority: High\\n\\n"
        f"Now classify:\\nTicket: {text}"
    )
    return llm.invoke(prompt).content.strip()

rows = []
for _, row in tickets.iterrows():
    txt = f"{row['subject']} - {row['body']}"
    rows.append({
        "ticket_id": row["ticket_id"],
        "expected": f"{row['category']} | {row['priority']}",
        "zero_shot": classify_zero_shot(txt),
        "few_shot": classify_few_shot(txt),
    })

pd.DataFrame(rows)'''),
        ],
    ))

    # D4.2 Persona and Context
    created.append(save_notebook(
        ROOT / "demos/M4_prompt_engineering/D4_2_persona_context.ipynb",
        [
            ("markdown", "# Demo D4.2: Persona & Context Injection\n\n"
             "Show how giving the LLM an explicit Northwind Support Specialist persona and verified policy "
             "context produces tailored, accurate replies."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from langchain_core.messages import HumanMessage, SystemMessage
from common.llm import get_llm

llm = get_llm(temperature=0.0)
question = "Can I return a speaker I bought 10 days ago?"

generic_reply = llm.invoke(question).content
print("--- Generic Prompt ---\\n", generic_reply)

persona_messages = [
    SystemMessage(content=(
        "You are a Senior Northwind Retail HelpDesk Specialist. Be warm, concise, and quote exact numbers.\\n"
        "Context: Northwind Retail accepts returns within 30 days of delivery. Damaged items get free return "
        "shipping; change-of-mind returns have an $8.00 return shipping fee unless the customer is Gold Tier."
    )),
    HumanMessage(content=question),
]
persona_reply = llm.invoke(persona_messages).content
print("\\n--- Persona + Context Prompt ---\\n", persona_reply)'''),
        ],
    ))

    # D4.3 Chain-of-Thought on multi-step pricing/refund question
    created.append(save_notebook(
        ROOT / "demos/M4_prompt_engineering/D4_3_chain_of_thought.ipynb",
        [
            ("markdown", "# Demo D4.3: Chain-of-Thought Reasoning on Multi-Step Refunds\n\n"
             "Use step-by-step prompting to compute a refund involving a promo discount, return window check, "
             "and damaged-item shipping fee waiver."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from common.llm import get_llm

llm = get_llm(temperature=0.0)

cot_prompt = """You are a Northwind Retail billing specialist. Solve this refund calculation step by step.

Customer case:
- Item list price: $120.00
- Customer used a 15% promo code at checkout.
- Delivered 12 days ago (return window is 30 days).
- Item arrived damaged, so the $8.00 return shipping fee is waived.

Calculate the exact refund amount step by step and state the Final Answer clearly."""

print(llm.invoke(cot_prompt).content)'''),
        ],
    ))

    # D4.4 Structured JSON output validated with Pydantic
    created.append(save_notebook(
        ROOT / "demos/M4_prompt_engineering/D4_4_structured_json.ipynb",
        [
            ("markdown", "# Demo D4.4: Structured JSON Output Validated with Pydantic\n\n"
             "Force LLM responses into a strict Pydantic schema (`TicketTriage`) so downstream code "
             "can store and route tickets reliably."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''import json
from pydantic import BaseModel, Field
from common.llm import get_llm

class TicketTriage(BaseModel):
    category: str = Field(description="Billing, Shipping, Returns & Warranty, Account, or General")
    priority: str = Field(description="Low, Medium, or High")
    summary: str = Field(description="One-sentence summary of the customer issue")
    recommended_action: str = Field(description="Concrete next step for the support agent")

llm = get_llm(temperature=0.0)
structured_llm = llm.with_structured_output(TicketTriage)

ticket_text = "I was charged twice for order #1042 on my Visa card. Please refund the duplicate charge!"
result: TicketTriage = structured_llm.invoke(ticket_text)
print("Validated Pydantic object:", repr(result))
print("\\nAs formatted JSON:")
print(json.dumps(result.model_dump(), indent=2))'''),
        ],
    ))

    # D4.5 Use Cases: Content Generation, Summarisation, Context Q&A
    created.append(save_notebook(
        ROOT / "demos/M4_prompt_engineering/D4_5_use_cases.ipynb",
        [
            ("markdown", "# Demo D4.5: Core GenAI Use Cases (Generation, Summarisation, Q&A)\n\n"
             "Demonstrate three high-ROI HelpDesk patterns: drafting an email, summarizing a long ticket thread, "
             "and answering strictly from provided context."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from common.llm import get_llm
from common.utils import print_header

llm = get_llm(temperature=0.0)

print_header("1. Content Generation (Customer Apology Email)")
gen_prompt = "Draft a polite 3-sentence apology email to Maya for delayed order #1042 arriving Dec 28."
print(llm.invoke(gen_prompt).content)

print_header("2. Summarisation of a Ticket Thread")
thread = (
    "Customer (Mon 9am): My speaker order #1042 hasn't moved since Friday.\\n"
    "Agent (Mon 11am): Checking with Northwind Express carrier now.\\n"
    "Agent (Tue 8am): Carrier confirmed snowstorm delay; new ETA is Dec 28.\\n"
    "Customer (Tue 9am): Thanks, please email tracking link and waive shipping if late."
)
print(llm.invoke(f"Summarize this support thread in 2 sentences:\\n{thread}").content)

print_header("3. Context-Grounded Q&A")
qa_prompt = (
    "Answer ONLY using the context below. If the answer is not in context, reply 'I don't know'.\\n\\n"
    "Context: [shipping_policy.md] Standard shipping takes 3-5 business days and is free over $50.\\n"
    "Question: When is standard shipping free?"
)
print(llm.invoke(qa_prompt).content)'''),
        ],
    ))

    # D5.1 Model Wrapper + ChatPromptTemplate
    created.append(save_notebook(
        ROOT / "demos/M5_langchain/D5_1_model_and_prompts.ipynb",
        [
            ("markdown", "# Demo D5.1: LangChain Model Wrapper & ChatPromptTemplate\n\n"
             "Build reusable parameterized prompts with `ChatPromptTemplate` and invoke `get_llm()`."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from langchain_core.prompts import ChatPromptTemplate
from common.llm import get_llm

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role} for Northwind Retail. Respond in {style} tone."),
    ("human", "Customer {customer_name} asks: {question}"),
])

llm = get_llm(temperature=0.0)
messages = prompt.format_messages(
    role="Senior Support Specialist",
    style="friendly and concise",
    customer_name="Maya",
    question="What is your standard return window?",
)
print("Formatted messages:", len(messages))
print("Response:", llm.invoke(messages).content)'''),
        ],
    ))

    # D5.2 LCEL Chain with Output Parser
    created.append(save_notebook(
        ROOT / "demos/M5_langchain/D5_2_lcel_triage.ipynb",
        [
            ("markdown", "# Demo D5.2: LCEL Chain with Output Parsers\n\n"
             "Compose `prompt | model | parser` using LangChain Expression Language (LCEL) for both "
             "string output and structured Pydantic ticket triage."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from common.llm import get_llm

llm = get_llm(temperature=0.0)

# 1. Text LCEL chain
text_prompt = ChatPromptTemplate.from_template(
    "Reply politely in one sentence to this Northwind customer inquiry: {inquiry}"
)
text_chain = text_prompt | llm | StrOutputParser()
print("StrOutputParser output:", text_chain.invoke({"inquiry": "My headphones arrived damaged."}))

# 2. Structured LCEL triage chain
class TriageDecision(BaseModel):
    category: str = Field(description="Billing, Shipping, Returns & Warranty, Account, or General")
    priority: str = Field(description="Low, Medium, or High")
    next_action: str = Field(description="Action for the support team")

triage_prompt = ChatPromptTemplate.from_messages([
    ("system", "Triage incoming Northwind Retail support tickets into structured fields."),
    ("human", "{ticket_text}"),
])
triage_chain = triage_prompt | llm.with_structured_output(TriageDecision)
decision = triage_chain.invoke({"ticket_text": "Charged twice for order #1042, need urgent refund."})
print("Structured LCEL output:", decision.model_dump())'''),
        ],
    ))

    # D5.3 Conversation Memory via RunnableWithMessageHistory
    created.append(save_notebook(
        ROOT / "demos/M5_langchain/D5_3_conversation_memory.ipynb",
        [
            ("markdown", "# Demo D5.3: Multi-Turn Conversation Memory (RunnableWithMessageHistory)\n\n"
             "Use the modern `RunnableWithMessageHistory` + `InMemoryChatMessageHistory` pattern "
             "(replacing deprecated `ConversationBufferMemory`) so the assistant remembers customer details."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from common.llm import get_llm

store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are Northwind HelpDesk. Remember the customer's name and order ID across turns."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

chain = prompt | get_llm(temperature=0.0) | StrOutputParser()
chat = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

cfg = {"configurable": {"session_id": "maya-session-1"}}
print("Turn 1:", chat.invoke({"input": "Hi, my name is Maya and my order is #1042."}, config=cfg))
print("Turn 2:", chat.invoke({"input": "Do you remember my name and order number?"}, config=cfg))
print("Stored messages in history:", len(store["maya-session-1"].messages))'''),
        ],
    ))

    # D5.4 Streamlit HelpDesk Chat App Preview
    created.append(save_notebook(
        ROOT / "demos/M5_langchain/D5_4_streamlit_helpdesk.ipynb",
        [
            ("markdown", "# Demo D5.4: Streamlit HelpDesk Chat App (M5 Milestone)\n\n"
             "Inspect and smoke-test `apps/helpdesk_chat/app.py`, which wraps our LCEL chain and "
             "`RunnableWithMessageHistory` inside a modern Streamlit chat UI.\n\n"
             "Launch live in class with:\n"
             "```bash\n"
             "streamlit run apps/helpdesk_chat/app.py\n"
             "```"),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from streamlit.testing.v1 import AppTest

app_path = COURSE_ROOT / "apps" / "helpdesk_chat" / "app.py"
print("Testing Streamlit app:", app_path)

at = AppTest.from_file(str(app_path), default_timeout=30)
at.run()
assert not at.exception, f"App raised exception: {at.exception}"

at.chat_input[0].set_value("Hi, my name is Maya and I need help with order #1042.").run()
assert not at.exception
print("Assistant reply:", at.chat_message[-1].markdown[0].value)'''),
        ],
    ))

    return created


def build_m4_m5_labs() -> list[Path]:
    created: list[Path] = []

    # L4.1 Prompt Library
    l41_intro = (
        "# Lab L4.1: Building a Reusable Prompt Library\n\n"
        "- **Estimated time:** 25 minutes\n"
        "- **Objective:** Create `persona_template`, `few_shot_template`, and `cot_template` using `ChatPromptTemplate`.\n\n"
        "### Background\n"
        "Well-structured prompt templates make team experiments repeatable and easy to version-control. "
        "In this lab you will build three Northwind Retail prompt templates and run each with `get_llm()`."
    )
    l41_setup = '''from langchain_core.prompts import ChatPromptTemplate
from common.llm import get_llm

llm = get_llm(temperature=0.0)'''

    l41_starter = '''# TODO 1: Build persona_template with variables {role} and {question}
persona_template = ChatPromptTemplate.from_template("TODO: {role} {question}")

# TODO 2: Build few_shot_template with 2+ labeled examples and variable {ticket}
few_shot_template = ChatPromptTemplate.from_template("TODO: {ticket}")

# TODO 3: Build cot_template asking the model to reason step by step on {problem}
cot_template = ChatPromptTemplate.from_template("TODO: {problem}")

# TODO 4: Run all three templates and store text outputs in outputs dict
outputs = {
    "persona": "",
    "few_shot": "",
    "cot": "",
}
outputs'''

    l41_solution = '''persona_template = ChatPromptTemplate.from_messages([
    ("system", "You are a {role} at Northwind Retail. Be helpful, accurate, and concise."),
    ("human", "{question}"),
])

few_shot_template = ChatPromptTemplate.from_template(
    "Classify the ticket into Billing, Shipping, or Returns & Warranty.\\n"
    "Example 1: 'Charged twice on card' -> Billing\\n"
    "Example 2: 'Package stuck in transit' -> Shipping\\n"
    "Example 3: 'Headphones cracked on arrival' -> Returns & Warranty\\n\\n"
    "Ticket: {ticket}\\nCategory:"
)

cot_template = ChatPromptTemplate.from_template(
    "Solve the Northwind Retail refund calculation step by step.\\nProblem: {problem}"
)

outputs = {
    "persona": (persona_template | llm).invoke({
        "role": "Senior Support Specialist",
        "question": "How long is the return window?",
    }).content.strip(),
    "few_shot": (few_shot_template | llm).invoke({
        "ticket": "I was billed twice for order #1042.",
    }).content.strip(),
    "cot": (cot_template | llm).invoke({
        "problem": "Item price $120 with 15% discount, returned damaged within 12 days.",
    }).content.strip(),
}
for k, v in outputs.items():
    print(f"--- {k} ---\\n{v}\\n")'''

    l41_expected = (
        "### Expected Output\n"
        "`persona_template`, `few_shot_template`, and `cot_template` are `ChatPromptTemplate` objects, and "
        "`outputs` contains three non-empty string responses.\n\n"
        "### Optional Stretch\n"
        "Convert your templates to YAML or JSON files and load them dynamically."
    )
    for folder, body in [("starter", l41_starter), ("solutions", l41_solution)]:
        rel = f"labs/{folder}/L4_1_prompt_library.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l41_intro), ("code", BOOTSTRAP_CODE), ("code", l41_setup),
            ("code", body), ("markdown", l41_expected), ("code", lab_check_cell("L4_1", rel)),
        ]))

    # L4.2 Summarise 5 support tickets into a fixed JSON format
    l42_intro = (
        "# Lab L4.2: Structured JSON Ticket Summarisation\n\n"
        "- **Estimated time:** 20 minutes\n"
        "- **Objective:** Summarise 5 support tickets from `data/support_tickets.csv` into a fixed Pydantic JSON schema.\n\n"
        "### Background\n"
        "HelpDesk dashboards need predictable JSON fields—not free-form paragraphs. Combining `with_structured_output()` "
        "with Pydantic guarantees every summary matches the expected schema."
    )
    l42_setup = '''import json
import pandas as pd
from pydantic import BaseModel, Field
from common.llm import get_llm

tickets = pd.read_csv(COURSE_ROOT / "data" / "support_tickets.csv").head(5)
llm = get_llm(temperature=0.0)'''

    l42_starter = '''class TicketSummary(BaseModel):
    category: str = Field(description="Ticket category")
    priority: str = Field(description="Low, Medium, or High")
    summary: str = Field(description="Concise 1-sentence summary")
    recommended_action: str = Field(description="Next action for support")

# TODO: Use llm.with_structured_output(TicketSummary) to summarise all 5 rows in `tickets`
# Store dicts (with ticket_id included) in `summaries: list[dict]`
summaries: list[dict] = []
print(json.dumps(summaries, indent=2))'''

    l42_solution = '''class TicketSummary(BaseModel):
    category: str = Field(description="Ticket category")
    priority: str = Field(description="Low, Medium, or High")
    summary: str = Field(description="Concise 1-sentence summary")
    recommended_action: str = Field(description="Next action for support")

structured_llm = llm.with_structured_output(TicketSummary)
summaries: list[dict] = []

for _, row in tickets.iterrows():
    prompt = f"Subject: {row['subject']}\\nBody: {row['body']}"
    parsed: TicketSummary = structured_llm.invoke(prompt)
    record = {"ticket_id": row["ticket_id"], **parsed.model_dump()}
    summaries.append(record)

print(json.dumps(summaries[:2], indent=2))'''

    l42_expected = (
        "### Expected Output\n"
        "`summaries` is a list of 5 dicts, each containing `ticket_id`, `category`, `priority`, `summary`, and `recommended_action`.\n\n"
        "### Optional Stretch\n"
        "Save `summaries` to a `.json` file and validate round-trip loading with `TicketSummary.model_validate`."
    )
    for folder, body in [("starter", l42_starter), ("solutions", l42_solution)]:
        rel = f"labs/{folder}/L4_2_ticket_json_summary.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l42_intro), ("code", BOOTSTRAP_CODE), ("code", l42_setup),
            ("code", body), ("markdown", l42_expected), ("code", lab_check_cell("L4_2", rel)),
        ]))

    # L4.3 Context-based Q&A with "I don't know"
    l43_intro = (
        "# Lab L4.3: Context-Grounded Q&A with Abstention\n\n"
        "- **Estimated time:** 20 minutes\n"
        "- **Objective:** Write `answer_from_context(question, context)` that answers strictly from `context` and replies "
        "`\"I don't know\"` when the answer is missing.\n\n"
        "### Background\n"
        "Preventing hallucinations starts in the prompt. Teaching the model to abstain (`I don't know`) when evidence "
        "is absent is a core building block of trustworthy RAG systems."
    )
    l43_setup = '''from common.llm import get_llm

POLICY_CONTEXT = (
    "[returns_policy.md] Northwind Retail accepts returns within 30 calendar days of delivery. "
    "Damaged items qualify for free return shipping; change-of-mind returns deduct an $8.00 return shipping fee."
)
llm = get_llm(temperature=0.0)'''

    l43_starter = '''# TODO: Implement answer_from_context(question, context)
def answer_from_context(question: str, context: str) -> str:
    # Hint: instruct the LLM to answer ONLY from context and say "I don't know" if not found
    return ""

ans_in_context = answer_from_context("How many days do I have to return an item?", POLICY_CONTEXT)
ans_out_of_context = answer_from_context("What is the Northwind CEO's birthday?", POLICY_CONTEXT)
print("In context:", ans_in_context)
print("Out of context:", ans_out_of_context)'''

    l43_solution = '''def answer_from_context(question: str, context: str) -> str:
    prompt = (
        "Answer the question ONLY using the Context below. "
        "If the answer is not explicitly in the Context, reply exactly: I don't know.\\n\\n"
        f"Context: {context}\\n"
        f"Question: {question}\\n"
        "Answer:"
    )
    return llm.invoke(prompt).content.strip()

ans_in_context = answer_from_context("How many days do I have to return an item?", POLICY_CONTEXT)
ans_out_of_context = answer_from_context("What is the Northwind CEO's birthday?", POLICY_CONTEXT)
print("In context:", ans_in_context)
print("Out of context:", ans_out_of_context)'''

    l43_expected = (
        "### Expected Output\n"
        "`ans_in_context` mentions 30 days/return policy, while `ans_out_of_context` contains `don't know` / `do not know`.\n\n"
        "### Optional Stretch\n"
        "Ask a partially related question (e.g., warranty duration) not in `POLICY_CONTEXT` and verify abstention."
    )
    for folder, body in [("starter", l43_starter), ("solutions", l43_solution)]:
        rel = f"labs/{folder}/L4_3_grounded_qa.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l43_intro), ("code", BOOTSTRAP_CODE), ("code", l43_setup),
            ("code", body), ("markdown", l43_expected), ("code", lab_check_cell("L4_3", rel)),
        ]))

    # L5.1 Ticket classification LCEL chain with output parser
    l51_intro = (
        "# Lab L5.1: LCEL Ticket Classification Chain\n\n"
        "- **Estimated time:** 25 minutes\n"
        "- **Objective:** Build an LCEL chain (`prompt | structured_llm`) that classifies support tickets into a Pydantic model.\n\n"
        "### Background\n"
        "LangChain Expression Language (LCEL) connects prompts, models, and parsers with the `|` pipe operator, "
        "giving every chain `.invoke()`, `.batch()`, and `.stream()` out of the box."
    )
    l51_setup = '''from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from common.llm import get_llm

class TicketClassification(BaseModel):
    category: str = Field(description="Billing, Shipping, Returns & Warranty, Account, or General")
    priority: str = Field(description="Low, Medium, or High")
    reason: str = Field(description="Short rationale")'''

    l51_starter = '''# TODO: Build `triage_chain = prompt | get_llm().with_structured_output(TicketClassification)`
prompt = ChatPromptTemplate.from_template("Classify: {ticket}")
triage_chain = None

# TODO: Invoke triage_chain on a sample ticket and store result in `sample_result`
sample_result = None'''

    l51_solution = '''prompt = ChatPromptTemplate.from_messages([
    ("system", "You triage Northwind Retail customer support tickets."),
    ("human", "Ticket: {ticket}"),
])
triage_chain = prompt | get_llm(temperature=0.0).with_structured_output(TicketClassification)

sample_result = triage_chain.invoke({
    "ticket": "I was charged twice for order #1042 and need an immediate refund!"
})
print(sample_result.model_dump())'''

    l51_expected = (
        "### Expected Output\n"
        "`sample_result` is a `TicketClassification` instance with non-empty `category`, `priority`, and `reason`.\n\n"
        "### Optional Stretch\n"
        "Use `triage_chain.batch([...])` on 5 rows from `data/support_tickets.csv`."
    )
    for folder, body in [("starter", l51_starter), ("solutions", l51_solution)]:
        rel = f"labs/{folder}/L5_1_lcel_triage_chain.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l51_intro), ("code", BOOTSTRAP_CODE), ("code", l51_setup),
            ("code", body), ("markdown", l51_expected), ("code", lab_check_cell("L5_1", rel)),
        ]))

    # L5.2 Add conversation memory
    l52_intro = (
        "# Lab L5.2: Adding Conversation Memory with RunnableWithMessageHistory\n\n"
        "- **Estimated time:** 20 minutes\n"
        "- **Objective:** Wrap an LCEL HelpDesk chain with `RunnableWithMessageHistory` so it remembers customer details across turns.\n\n"
        "### Background\n"
        "Stateless LLM calls forget everything between messages. `RunnableWithMessageHistory` injects prior messages "
        "into `MessagesPlaceholder` automatically keyed by `session_id`."
    )
    l52_setup = '''from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from common.llm import get_llm'''

    l52_starter = '''history_store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    # TODO: Return or initialize InMemoryChatMessageHistory for session_id
    pass

# TODO: Build prompt with MessagesPlaceholder("history"), wrap chain in RunnableWithMessageHistory
chat_chain = None
turn1_reply = ""
turn2_reply = ""'''

    l52_solution = '''history_store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in history_store:
        history_store[session_id] = InMemoryChatMessageHistory()
    return history_store[session_id]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are Northwind HelpDesk. Remember customer names and order numbers."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])
base_chain = prompt | get_llm(temperature=0.0) | StrOutputParser()
chat_chain = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

cfg = {"configurable": {"session_id": "student-lab-1"}}
turn1_reply = chat_chain.invoke({"input": "Hi, my name is Priya and my order is #1044."}, config=cfg)
turn2_reply = chat_chain.invoke({"input": "What is my name and order ID?"}, config=cfg)
print("Turn 1:", turn1_reply)
print("Turn 2:", turn2_reply)'''

    l52_expected = (
        "### Expected Output\n"
        "`turn2_reply` recalls `Priya` and `1044`, and `history_store['student-lab-1'].messages` has 4 messages (2 human + 2 AI).\n\n"
        "### Optional Stretch\n"
        "Start a second `session_id` and confirm conversations stay isolated."
    )
    for folder, body in [("starter", l52_starter), ("solutions", l52_solution)]:
        rel = f"labs/{folder}/L5_2_conversation_memory.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l52_intro), ("code", BOOTSTRAP_CODE), ("code", l52_setup),
            ("code", body), ("markdown", l52_expected), ("code", lab_check_cell("L5_2", rel)),
        ]))

    # L5.3 Build/verify the Streamlit HelpDesk chat app
    l53_intro = (
        "# Lab L5.3: Streamlit HelpDesk Chat App\n\n"
        "- **Estimated time:** 35 minutes\n"
        "- **Objective:** Inspect, test, and run `apps/helpdesk_chat/app.py` with Streamlit's headless `AppTest`.\n\n"
        "### Background\n"
        "Streamlit lets you turn any LangChain runnable into an interactive chat UI in under 80 lines of Python. "
        "`st.testing.v1.AppTest` lets you write automated pytest checks for your UI without launching a browser."
    )
    l53_setup = '''from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = COURSE_ROOT / "apps" / "helpdesk_chat" / "app.py"
print("App path exists:", APP_PATH.exists())'''

    l53_starter = '''# TODO: Use AppTest.from_file(str(APP_PATH)) to launch the app, send a chat prompt,
# and verify there are no exceptions and at least 2 chat messages rendered.
at = None
assistant_text = ""'''

    l53_solution = '''at = AppTest.from_file(str(APP_PATH), default_timeout=30)
at.run()
assert not at.exception, f"Startup exception: {at.exception}"

at.chat_input[0].set_value("Hi, my name is Liam and my order is #1043.").run()
assert not at.exception, f"Chat exception: {at.exception}"
assert len(at.chat_message) >= 2

assistant_text = at.chat_message[-1].markdown[0].value
print("Rendered chat messages:", len(at.chat_message))
print("Assistant reply:", assistant_text)'''

    l53_expected = (
        "### Expected Output\n"
        "`AppTest` runs with zero exceptions, `len(at.chat_message) >= 2`, and `assistant_text` is non-empty.\n\n"
        "### Optional Stretch\n"
        "Run `streamlit run apps/helpdesk_chat/app.py` in your terminal and test multi-turn memory in the browser."
    )
    for folder, body in [("starter", l53_starter), ("solutions", l53_solution)]:
        rel = f"labs/{folder}/L5_3_streamlit_helpdesk_app.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l53_intro), ("code", BOOTSTRAP_CODE), ("code", l53_setup),
            ("code", body), ("markdown", l53_expected), ("code", lab_check_cell("L5_3", rel)),
        ]))

    return created


if __name__ == "__main__":
    demos = build_m4_m5_demos()
    labs = build_m4_m5_labs()
    print(f"Created {len(demos)} M4-M5 demos and {len(labs)} M4-M5 lab notebooks.")
