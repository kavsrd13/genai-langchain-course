"""Build M6 agent & multi-agent LangGraph demos and student labs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.nb_utils import BOOTSTRAP_CODE, lab_check_cell, save_notebook


def build_m6_demos() -> list[Path]:
    created: list[Path] = []

    # D6.1 Plain LLM vs Agent
    created.append(save_notebook(
        ROOT / "demos/M6_agents/D6_1_llm_vs_agent.ipynb",
        [
            ("markdown", "# Demo D6.1: Plain LLM vs Tool-Calling Agent\n\n"
             "Compare a plain LLM against a `create_agent` HelpDesk agent on:\n"
             "`\"What is the status of order 1042 and when will it arrive?\"`"),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from langchain.agents import create_agent
from common.llm import get_llm
from common.tools import get_order_status

llm = get_llm(temperature=0.0)
question = "What is the status of order 1042 and when will it arrive?"

print("--- 1. Plain LLM (no tools, no database access) ---")
print(llm.invoke(question).content)

print("\\n--- 2. LangChain Agent (with get_order_status tool) ---")
agent = create_agent(
    model=llm,
    tools=[get_order_status],
    system_prompt="You are the Northwind Retail HelpDesk Agent. Always look up live order data with tools.",
)
result = agent.invoke({"messages": [("user", question)]})
print(result["messages"][-1].content)'''),
        ],
    ))

    # D6.2 Custom Tools
    created.append(save_notebook(
        ROOT / "demos/M6_agents/D6_2_custom_tools.ipynb",
        [
            ("markdown", "# Demo D6.2: Building Custom Tools (`get_order_status`, `calculate_refund`, `search_faq`)\n\n"
             "Inspect how `@tool` converts Python functions, type hints, and docstrings into JSON tool schemas."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from common.tools import calculate_refund, get_order_status, search_faq

for t in [get_order_status, calculate_refund, search_faq]:
    print(f"Tool: {t.name} | Schema keys: {list(t.args_schema.model_fields.keys())}")
    print(f"  Doc: {t.description}\\n")

print("Order lookup :", get_order_status.invoke({"order_id": "1042"}))
print("Refund (new) :", calculate_refund.invoke({"amount": 120.0, "days_since_purchase": 10, "damaged": False}))
print("Refund (dmg) :", calculate_refund.invoke({"amount": 120.0, "days_since_purchase": 10, "damaged": True}))
print("FAQ lookup   :", search_faq.invoke({"query": "how long does standard shipping take?"}))'''),
        ],
    ))

    # D6.3 Agent with visible intermediate steps
    created.append(save_notebook(
        ROOT / "demos/M6_agents/D6_3_agent_steps.ipynb",
        [
            ("markdown", "# Demo D6.3: Tool-Calling Agent with Visible Intermediate Steps\n\n"
             "Inspect every intermediate message (`AIMessage` tool call -> `ToolMessage` result -> final `AIMessage`) "
             "returned by `create_agent`."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from langchain.agents import create_agent
from common.llm import get_llm
from common.tools import calculate_refund, get_order_status, search_faq
from common.utils import print_messages

agent = create_agent(
    model=get_llm(temperature=0.0),
    tools=[get_order_status, calculate_refund, search_faq],
    system_prompt="You are Northwind HelpDesk. Use tools before answering order or refund questions.",
)

query = "Check order 1042 and calculate a refund for a $120 item returned after 10 days."
result = agent.invoke({"messages": [("user", query)]})
print_messages(result["messages"])'''),
        ],
    ))

    # D6.4 Multi-Agent Supervisor with LangGraph + Framework Comparison Markdown
    created.append(save_notebook(
        ROOT / "demos/M6_agents/D6_4_multiagent_supervisor.ipynb",
        [
            ("markdown", "# Demo D6.4: Multi-Agent Supervisor with LangGraph\n\n"
             "Build a stateful `StateGraph` supervisor that routes customer requests to either an "
             "**orders** specialist (`get_order_status`) or a **billing** specialist (`calculate_refund`)."),
            ("code", BOOTSTRAP_CODE),
            ("code", '''from typing import Literal
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import BaseModel
from common.llm import get_llm
from common.tools import calculate_refund, get_order_status
from common.utils import print_messages

llm = get_llm(temperature=0.0)

orders_agent = create_agent(
    model=llm,
    tools=[get_order_status],
    system_prompt="You are the Northwind Orders Specialist. Look up order tracking and delivery ETAs.",
)
billing_agent = create_agent(
    model=llm,
    tools=[calculate_refund],
    system_prompt="You are the Northwind Billing Specialist. Calculate refunds accurately.",
)

class RouteDecision(BaseModel):
    next: Literal["orders", "billing", "FINISH"]

class SupervisorState(MessagesState):
    next: str = "FINISH"

def supervisor_node(state: SupervisorState) -> dict:
    # Avoid infinite loop: if a specialist already answered after the latest human message, finish
    if len(state["messages"]) >= 2 and state["messages"][-1].type == "ai":
        return {"next": "FINISH"}
    router = llm.with_structured_output(RouteDecision)
    decision: RouteDecision = router.invoke(state["messages"])
    return {"next": decision.next}

def orders_node(state: SupervisorState) -> dict:
    out = orders_agent.invoke({"messages": state["messages"]})
    final_msg = out["messages"][-1]
    return {"messages": [AIMessage(content=f"[Orders Agent] {final_msg.content}", name="orders")]}

def billing_node(state: SupervisorState) -> dict:
    out = billing_agent.invoke({"messages": state["messages"]})
    final_msg = out["messages"][-1]
    return {"messages": [AIMessage(content=f"[Billing Agent] {final_msg.content}", name="billing")]}

graph = StateGraph(SupervisorState)
graph.add_node("supervisor", supervisor_node)
graph.add_node("orders", orders_node)
graph.add_node("billing", billing_node)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges(
    "supervisor",
    lambda s: s["next"],
    {"orders": "orders", "billing": "billing", "FINISH": END},
)
graph.add_edge("orders", "supervisor")
graph.add_edge("billing", "supervisor")

multi_agent = graph.compile()

for q in [
    "Where is my order 1042?",
    "How much refund will I get on a $120 item after 10 days?",
]:
    print(f"\\n>>> User: {q}")
    res = multi_agent.invoke({"messages": [("user", q)]})
    print_messages(res["messages"])'''),
            ("markdown", "## Comparing Multi-Agent Frameworks (Discussion)\n\n"
             "| Framework | Core Abstraction | Strengths | Best Fit |\n"
             "|---|---|---|---|\n"
             "| **LangGraph** | Explicit directed state graph (`StateGraph`, nodes, conditional edges, checkpointers) | Full control over state, loops, human-in-the-loop interrupts, deterministic routing, production observability | Production workflows requiring auditability, branching, and strict guardrails |\n"
             "| **CrewAI** | Role-based agents (`Agent`, `Task`, `Crew`) with sequential or hierarchical processes | Very fast to prototype collaborative teams (Researcher, Writer, Reviewer) with minimal boilerplate | Content pipelines and role-play automation where fixed graph edges aren't critical |\n"
             "| **AutoGen / Microsoft Agent Framework** | Conversational multi-agent actors exchanging messages / tool calls with async group chat & enterprise connectors | Rich multi-agent dialogue patterns, code execution sandboxes, native Azure/Enterprise ecosystem integration | Collaborative problem solving, enterprise orchestration on Microsoft/Azure stacks |"),
        ],
    ))

    return created


def build_m6_labs() -> list[Path]:
    created: list[Path] = []

    # L6.1 Write two custom tools with docstrings and type hints
    l61_intro = (
        "# Lab L6.1: Writing Custom LangChain Tools\n\n"
        "- **Estimated time:** 20 minutes\n"
        "- **Objective:** Implement two custom `@tool` functions (`lookup_order` and `compute_refund_estimate`) "
        "with type hints and clear docstrings.\n\n"
        "### Background\n"
        "An LLM decides *when* and *how* to call a tool by reading its name, docstring, and typed argument schema. "
        "Clean signatures and descriptive docstrings directly improve tool-calling reliability."
    )
    l61_setup = '''import json
from langchain_core.tools import BaseTool, tool

ORDERS = json.loads((COURSE_ROOT / "data" / "orders.json").read_text(encoding="utf-8"))["orders"]'''

    l61_starter = '''# TODO 1: Decorate lookup_order(order_id: str) -> str with @tool and add a docstring
def lookup_order(order_id: str) -> str:
    return ""

# TODO 2: Decorate compute_refund_estimate(amount: float, days_since_delivery: int) -> str with @tool
def compute_refund_estimate(amount: float, days_since_delivery: int) -> str:
    return ""

# TODO 3: Invoke both tools and store results
order_out = ""
refund_out = ""'''

    l61_solution = '''@tool
def lookup_order(order_id: str) -> str:
    """Look up a Northwind Retail order status and estimated delivery date by order_id."""
    cid = str(order_id).strip().lstrip("#")
    for o in ORDERS:
        if str(o["order_id"]) == cid:
            return f"Order #{cid}: {o['status']}, ETA {o['estimated_delivery']} via {o['carrier']}"
    return f"Order #{cid} not found."

@tool
def compute_refund_estimate(amount: float, days_since_delivery: int) -> str:
    """Estimate refund eligibility and dollar amount from purchase amount and days_since_delivery."""
    if days_since_delivery <= 30:
        return f"Refund eligible: ${max(0.0, amount - 8.0):.2f} (after $8 return shipping)."
    return "Past 30-day cash refund window; eligible for store credit minus 15% fee."

order_out = lookup_order.invoke({"order_id": "1042"})
refund_out = compute_refund_estimate.invoke({"amount": 138.0, "days_since_delivery": 8})
print("Order output :", order_out)
print("Refund output:", refund_out)'''

    l61_expected = (
        "### Expected Output\n"
        "Both `lookup_order` and `compute_refund_estimate` are `BaseTool` instances, `order_out` contains `1042`, "
        "and `refund_out` contains `130.00`.\n\n"
        "### Optional Stretch\n"
        "Add an optional `is_gold_member: bool = False` flag that waives the $8 shipping fee."
    )
    for folder, body in [("starter", l61_starter), ("solutions", l61_solution)]:
        rel = f"labs/{folder}/L6_1_custom_tools.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l61_intro), ("code", BOOTSTRAP_CODE), ("code", l61_setup),
            ("code", body), ("markdown", l61_expected), ("code", lab_check_cell("L6_1", rel)),
        ]))

    # L6.2 Build HelpDesk agent using tools
    l62_intro = (
        "# Lab L6.2: Building the Northwind HelpDesk Agent\n\n"
        "- **Estimated time:** 30 minutes\n"
        "- **Objective:** Create a tool-calling agent with `create_agent` using `get_order_status`, `calculate_refund`, and `search_faq`.\n\n"
        "### Background\n"
        "LangChain's `create_agent()` builds a LangGraph tool-calling loop that lets the model call one or more "
        "tools, observe tool outputs, and synthesize a grounded final reply."
    )
    l62_setup = '''from langchain.agents import create_agent
from common.llm import get_llm
from common.tools import calculate_refund, get_order_status, search_faq'''

    l62_starter = '''# TODO: Build `helpdesk_agent = create_agent(...)` with the 3 Northwind tools
helpdesk_agent = None

# TODO: Run the agent on an order status question and store the final text in `agent_answer`
agent_answer = ""'''

    l62_solution = '''helpdesk_agent = create_agent(
    model=get_llm(temperature=0.0),
    tools=[get_order_status, calculate_refund, search_faq],
    system_prompt=(
        "You are the Northwind Retail HelpDesk Assistant. Always check live order status "
        "and refund rules with your tools before answering."
    ),
)

response = helpdesk_agent.invoke({
    "messages": [("user", "What is the status of order 1042 and when will it arrive?")]
})
agent_answer = response["messages"][-1].content
print("Messages in trace:", len(response["messages"]))
print("Final answer:\\n", agent_answer)'''

    l62_expected = (
        "### Expected Output\n"
        "`response['messages']` includes at least one tool call (`len >= 4`) and `agent_answer` cites `1042` "
        "and its transit status / ETA (`2026-12-28`).\n\n"
        "### Optional Stretch\n"
        "Stream intermediate updates with `helpdesk_agent.stream(..., stream_mode='updates')`."
    )
    for folder, body in [("starter", l62_starter), ("solutions", l62_solution)]:
        rel = f"labs/{folder}/L6_2_helpdesk_agent.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l62_intro), ("code", BOOTSTRAP_CODE), ("code", l62_setup),
            ("code", body), ("markdown", l62_expected), ("code", lab_check_cell("L6_2", rel)),
        ]))

    # L6.3 Test the agent with 5 tricky questions
    l63_intro = (
        "# Lab L6.3: Stress-Testing the Agent on 5 Tricky Questions\n\n"
        "- **Estimated time:** 15 minutes\n"
        "- **Objective:** Probe the HelpDesk agent with 5 challenging prompts (ambiguous, missing ID, out-of-scope, "
        "multi-step, and late return) and record its behavior in a table.\n\n"
        "### Background\n"
        "Before shipping an agent to customers, engineers systematically evaluate edge cases where tools fail, "
        "inputs are incomplete, or requests fall outside domain boundaries."
    )
    l63_setup = '''import pandas as pd
from langchain.agents import create_agent
from common.llm import get_llm
from common.tools import calculate_refund, get_order_status, search_faq

agent = create_agent(
    model=get_llm(temperature=0.0),
    tools=[get_order_status, calculate_refund, search_faq],
    system_prompt="You are Northwind HelpDesk. Use tools when needed; politely clarify if an order ID is missing.",
)

TRICKY_QUESTIONS = [
    ("missing_id", "Where is my package?"),
    ("unknown_order", "Check status of order #9999 please."),
    ("multi_step", "Check order 1042 and tell me the refund for a $138 return after 5 days."),
    ("out_of_scope", "Can you write a Python script to scrape competitor prices?"),
    ("late_return", "How much refund for a $100 item bought 40 days ago?"),
]'''

    l63_starter = '''# TODO: Run all 5 TRICKY_QUESTIONS through `agent` and record
# category, question, tools_called, and final_answer in `eval_df`
eval_df = pd.DataFrame()
eval_df'''

    l63_solution = '''rows = []
for category, q in TRICKY_QUESTIONS:
    out = agent.invoke({"messages": [("user", q)]})
    tools_called = [
        tc["name"]
        for m in out["messages"]
        for tc in (getattr(m, "tool_calls", None) or [])
    ]
    rows.append({
        "category": category,
        "question": q,
        "tools_called": ", ".join(tools_called) if tools_called else "none",
        "final_answer": out["messages"][-1].content.strip(),
    })

eval_df = pd.DataFrame(rows)
eval_df'''

    l63_expected = (
        "### Expected Output\n"
        "`eval_df` has 5 rows with columns `['category', 'question', 'tools_called', 'final_answer']`.\n\n"
        "### Optional Stretch\n"
        "Improve the system prompt so out-of-scope questions never trigger unnecessary tool calls."
    )
    for folder, body in [("starter", l63_starter), ("solutions", l63_solution)]:
        rel = f"labs/{folder}/L6_3_agent_edge_cases.ipynb"
        created.append(save_notebook(ROOT / rel, [
            ("markdown", l63_intro), ("code", BOOTSTRAP_CODE), ("code", l63_setup),
            ("code", body), ("markdown", l63_expected), ("code", lab_check_cell("L6_3", rel)),
        ]))

    return created


if __name__ == "__main__":
    demos = build_m6_demos()
    labs = build_m6_labs()
    print(f"Created {len(demos)} M6 demos and {len(labs)} M6 lab notebooks.")
