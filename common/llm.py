"""Unified LLM and Embeddings factory supporting Azure OpenAI, OpenAI, Ollama, and offline Demo mode.

All notebooks and apps load model instances through ``get_llm()`` and ``get_embeddings()``
so switching providers only requires updating ``.env``.
"""

from __future__ import annotations

import json
import os
import random
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

# Load .env from the course root if present
_COURSE_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_COURSE_ROOT / ".env")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ProviderName = Literal["azure_openai", "openai", "ollama", "demo"]


def _ollama_is_reachable(base_url: str, timeout: float = 1.5) -> bool:
    """Return True if a local Ollama server responds at ``base_url``."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _extract_order_id(text: str) -> str | None:
    match = re.search(r"\b(10\d{2})\b", text)
    return match.group(1) if match else None


class NorthwindDemoChatModel(BaseChatModel):
    """Deterministic, zero-key LangChain chat model for offline demos and automated tests.

    Supports ``.invoke()``, ``.stream()``, ``.bind_tools()``, and ``.with_structured_output()``
    using realistic Northwind Retail responses so every course notebook runs end-to-end
    even without paid API keys or a running Ollama daemon.
    """

    model_name: str = "northwind-demo-llm"
    temperature: float = 0.0
    bound_tools: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "northwind-demo-chat"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name, "temperature": self.temperature}

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | BaseTool | Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
        """Attach tool schemas so ``create_agent`` can trigger tool calls in demo mode."""
        tool_specs: list[dict[str, Any]] = []
        for tool in tools:
            name = getattr(tool, "name", None) or getattr(tool, "__name__", str(tool))
            desc = getattr(tool, "description", None) or getattr(tool, "__doc__", "") or ""
            tool_specs.append({"name": str(name), "description": str(desc)})
        return NorthwindDemoChatModel(
            model_name=self.model_name,
            temperature=self.temperature,
            bound_tools=tool_specs,
        )

    def with_structured_output(
        self,
        schema: type[BaseModel] | dict[str, Any],
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        """Return a Runnable that parses/synthesizes valid instances of ``schema``."""

        def _invoke_structured(prompt_value: Any) -> Any:
            if hasattr(prompt_value, "to_messages"):
                messages = prompt_value.to_messages()
            elif isinstance(prompt_value, list):
                messages = prompt_value
            else:
                messages = [AIMessage(content=str(prompt_value))]
            raw_text = "\n".join(str(m.content) for m in messages)
            payload = self._build_structured_dict(raw_text, schema)
            if isinstance(schema, type) and issubclass(schema, BaseModel):
                return schema.model_validate(payload)
            return payload

        return RunnableLambda(_invoke_structured)

    def _build_structured_dict(
        self,
        text: str,
        schema: type[BaseModel] | dict[str, Any],
    ) -> dict[str, Any]:
        """Construct a schema-valid dict tailored to Northwind course prompts."""
        lower = text.lower()
        fields = (
            list(schema.model_fields.keys())
            if isinstance(schema, type) and issubclass(schema, BaseModel)
            else list(schema.get("properties", {}).keys())
        )

        # Multi-agent supervisor routing schema (e.g., {"next": "orders"|"billing"|"FINISH"})
        if "next" in fields and len(fields) <= 2:
            if any(k in lower for k in ["refund", "charge", "invoice", "billing", "payment", "credit"]):
                choice = "billing"
            elif any(k in lower for k in ["order", "ship", "track", "delivery", "arrive", "status"]):
                choice = "orders"
            else:
                choice = "FINISH"
            out: dict[str, Any] = {"next": choice}
            if "reason" in fields:
                out["reason"] = f"Routed based on customer request topic ({choice})."
            return out

        # Groundedness / LLM-as-judge evaluation schema
        if "grounded" in fields or "score" in fields:
            return {
                "score": 5 if "i don't know" not in lower else 4,
                "grounded": True,
                "reason": "The answer directly matches the retrieved Northwind policy context.",
            }

        # Ticket classification / triage / summary schemas
        category = "General"
        priority = "Medium"
        sentiment = "Neutral"
        action = "Review request and reply using standard Northwind Retail SLA."

        if any(w in lower for w in ["refund", "charged twice", "double charge", "invoice", "billing", "overcharged"]):
            category = "Billing"
            priority = "High"
            sentiment = "Frustrated"
            action = "Verify transaction ledger and issue refund if duplicate charge confirmed."
        elif any(w in lower for w in ["damaged", "broken", "defective", "warranty", "cracked"]):
            category = "Returns & Warranty"
            priority = "High"
            sentiment = "Negative"
            action = "Initiate prepaid return label and schedule replacement shipment."
        elif any(w in lower for w in ["shipping", "delivery", "late", "tracking", "order", "arrived"]):
            category = "Shipping"
            priority = "Medium"
            sentiment = "Concerned"
            action = "Look up carrier tracking status and share updated ETA with customer."
        elif any(w in lower for w in ["password", "login", "account", "locked", "access"]):
            category = "Account"
            priority = "Medium"
            sentiment = "Neutral"
            action = "Send account recovery link and verify 2FA status."

        summary = (
            f"Customer contacted Northwind support regarding {category.lower()} "
            f"(priority: {priority.lower()})."
        )
        mapping: dict[str, Any] = {
            "category": category,
            "priority": priority,
            "sentiment": sentiment,
            "summary": summary,
            "recommended_action": action,
            "next_action": action,
            "order_id": _extract_order_id(text) or "N/A",
            "requires_human": priority == "High",
            "confidence": 0.92,
            "reason": f"Classified as {category} based on ticket keywords and urgency.",
        }
        return {k: mapping.get(k, f"Sample {k}") for k in fields}

    def _maybe_tool_call(self, messages: list[BaseMessage]) -> AIMessage | None:
        """If tools are bound and no tool result exists after the latest human message, call a tool."""
        if not self.bound_tools:
            return None

        # Find index of last HumanMessage
        last_human_idx = -1
        for idx, msg in enumerate(messages):
            if msg.type == "human":
                last_human_idx = idx

        trailing = messages[last_human_idx + 1 :] if last_human_idx >= 0 else messages
        called_names = {
            tc["name"]
            for m in trailing
            if isinstance(m, AIMessage) and getattr(m, "tool_calls", None)
            for tc in m.tool_calls
        }
        tool_names = {t["name"] for t in self.bound_tools}

        last_human_text = (
            str(messages[last_human_idx].content) if last_human_idx >= 0 else str(messages[-1].content)
        )
        lower = last_human_text.lower()
        order_id = _extract_order_id(last_human_text) or "1042"

        # Multi-step support: check if another tool still makes sense
        if (
            "get_order_status" in tool_names
            and "get_order_status" not in called_names
            and any(k in lower for k in ["order", "status", "arrive", "track", "where is", "104"])
        ):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_order_status",
                        "args": {"order_id": order_id},
                        "id": f"call_{uuid4().hex[:8]}",
                        "type": "tool_call",
                    }
                ],
            )

        if (
            "calculate_refund" in tool_names
            and "calculate_refund" not in called_names
            and any(k in lower for k in ["refund", "return amount", "money back", "how much"])
        ):
            amt_match = re.search(r"\$?(\d+(?:\.\d+)?)", lower)
            amount = float(amt_match.group(1)) if amt_match and float(amt_match.group(1)) < 1000 else 120.0
            days_match = re.search(r"(\d+)\s*day", lower)
            days = int(days_match.group(1)) if days_match else 10
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate_refund",
                        "args": {"amount": amount, "days_since_purchase": days},
                        "id": f"call_{uuid4().hex[:8]}",
                        "type": "tool_call",
                    }
                ],
            )

        if (
            "search_policies" in tool_names
            and "search_policies" not in called_names
            and any(k in lower for k in ["policy", "return", "warranty", "shipping", "privacy", "leave", "security"])
        ):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_policies",
                        "args": {"query": last_human_text},
                        "id": f"call_{uuid4().hex[:8]}",
                        "type": "tool_call",
                    }
                ],
            )

        if (
            "search_faq" in tool_names
            and "search_faq" not in called_names
            and any(k in lower for k in ["faq", "hours", "contact", "support", "warranty", "policy", "return"])
        ):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_faq",
                        "args": {"query": last_human_text},
                        "id": f"call_{uuid4().hex[:8]}",
                        "type": "tool_call",
                    }
                ],
            )

        # Fallback for custom student tools (e.g. L6.1/L6.2)
        for spec in self.bound_tools:
            tname = spec["name"]
            if tname not in called_names and any(word in lower for word in tname.split("_")):
                args: dict[str, Any] = {}
                if "order" in tname:
                    args = {"order_id": order_id}
                elif "refund" in tname:
                    args = {"amount": 80.0, "days_since_purchase": 7}
                else:
                    args = {"query": last_human_text}
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": tname,
                            "args": args,
                            "id": f"call_{uuid4().hex[:8]}",
                            "type": "tool_call",
                        }
                    ],
                )
        return None

    def _synthesize_response(self, messages: list[BaseMessage]) -> str:
        """Generate a realistic, context-aware response for the given conversation."""
        full_text = "\n".join(f"{m.type}: {m.content}" for m in messages)
        lower_full = full_text.lower()
        last_human = ""
        for m in reversed(messages):
            if m.type == "human":
                last_human = str(m.content)
                break
        lower_q = last_human.lower()

        # Check if tool messages already ran
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if tool_msgs:
            latest_tools = "\n".join(f"- {m.name}: {m.content}" for m in tool_msgs[-3:])
            return (
                f"Based on our Northwind Retail systems:\n{latest_tools}\n\n"
                "Let me know if you need any additional help with your order or policy question!"
            )

        # Spam detection (M1)
        if "spam" in lower_full and ("ham" in lower_full or "classify" in lower_full):
            spam_signals = ["win", "free", "prize", "urgent", "click here", "claim", "congratulations", "offer", "$1000", "lottery"]
            is_spam = any(sig in lower_q for sig in spam_signals)
            return "SPAM" if is_spam else "HAM"

        # Groundedness / Judge prompt (D7.5)
        if "judge" in lower_full or "groundedness" in lower_full or "score from 1 to 5" in lower_full:
            return "Score: 5/5. Grounded: Yes. Every claim in the answer is supported by the retrieved Northwind policy excerpts."

        # RAG Q&A with explicit "I don't know" rule (D4.5, D7.1, D7.4, L4.3, L7.2)
        if "context:" in lower_full and ("don't know" in lower_full or "do not know" in lower_full):
            # Focus on the actual Question line if both Context and Question are in the same message
            q_match = re.search(r"question:\s*(.+)", lower_q, re.IGNORECASE)
            question_part = q_match.group(1).strip() if q_match else lower_q
            if any(
                k in question_part
                for k in ["mars", "ceo", "birthday", "bitcoin", "quantum", "stock price", "cafeteria", "weather", "moon", "president"]
            ):
                return "I don't know based on the provided context."
            # Extract cited source filenames if present in context
            sources = re.findall(r"\[([^\]]+\.(?:md|pdf))\]", full_text)
            cite_str = f" (Source: {sources[0]})" if sources else " (Source: company_policy)"
            if "return" in question_part or "refund" in question_part:
                return f"Northwind Retail accepts returns within 30 days of delivery in original condition with proof of purchase.{cite_str}"
            if "shipping" in question_part or "delivery" in question_part or "arrive" in question_part:
                return f"Standard shipping takes 3-5 business days and is free on orders over $50; express shipping takes 1-2 business days.{cite_str}"
            if "warranty" in question_part or "spill" in question_part or "hardware" in question_part:
                return f"All Northwind electronics include a 1-year limited manufacturer warranty covering hardware defects.{cite_str}"
            if "privacy" in question_part or "data" in question_part or "encrypt" in question_part or "sell" in question_part:
                return f"Customer personal data is encrypted at rest and never sold to third parties; deletion requests are fulfilled within 30 days.{cite_str}"
            if "leave" in question_part or "pto" in question_part or "vacation" in question_part or "parental" in question_part or "sick" in question_part:
                return f"Full-time Northwind employees receive 20 days of paid time off per year plus 10 public holidays and 12 weeks of paid parental leave.{cite_str}"
            if "password" in question_part or "security" in question_part or "mfa" in question_part:
                return f"IT Security requires 14+ character passwords and multi-factor authentication (MFA) on all corporate accounts.{cite_str}"
            if "loyalty" in question_part or "points" in question_part or "gold" in question_part:
                return f"Northwind Gold Tier members earn 2 points per $1 spent and receive free return shipping.{cite_str}"
            return "I don't know based on the provided context."

        # JSON output requests (D4.4, L4.2)
        if "json" in lower_full and any(k in lower_full for k in ["category", "priority", "summary"]):
            payload = self._build_structured_dict(last_human or full_text, {"properties": {"category": {}, "priority": {}, "summary": {}, "recommended_action": {}}})
            return json.dumps(payload, indent=2)

        # Chain-of-thought math / refund reasoning (D4.3)
        if "step by step" in lower_full or ("refund" in lower_q and ("$" in lower_q or "item" in lower_q)):
            return (
                "Step 1: Identify the original item price ($120.00) and confirm purchase is within the 30-day return window (12 days < 30 days).\n"
                "Step 2: Apply the 15% promotional discount that was originally paid: $120.00 * (1 - 0.15) = $102.00 net paid.\n"
                "Step 3: Because the item arrived damaged, waive the $8.00 return shipping fee.\n"
                "Final Answer: Issue a full refund of $102.00 to the original payment method."
            )

        # Conversation memory recall (D5.3, L5.2)
        if any(k in lower_q for k in ["my name", "who am i", "my order", "remember"]):
            name_match = re.search(r"(?:my name is|i am|i'm)\s+([A-Z][a-z]+)", full_text, re.IGNORECASE)
            order_match = _extract_order_id(full_text)
            name = name_match.group(1) if name_match else "Alex"
            order = order_match or "1042"
            return f"Of course! Your name is {name}, and we are checking on your order #{order}."

        # Ticket classification (D4.1, L5.1)
        if any(k in lower_full for k in ["classify", "category", "triage"]):
            data = self._build_structured_dict(last_human, {"properties": {"category": {}, "priority": {}}})
            return f"Category: {data['category']} | Priority: {data['priority']}"

        # Summarisation (D4.5)
        if "summarize" in lower_full or "summarise" in lower_full:
            return (
                "Summary: The customer reported an issue with their recent Northwind Retail order, "
                "confirmed their order number, and requested an expedited resolution or refund."
            )

        # Hosted vs open-source / Temperature demos (D3.4, D3.5)
        base_reply = (
            "Hello from Northwind Retail HelpDesk! I can help you check order statuses, "
            "calculate refunds, and explain our shipping, warranty, and return policies."
        )
        if "haiku" in lower_q or "tagline" in lower_q or "slogan" in lower_q:
            variants = [
                "Northwind Retail: Built to last, delivered with care.",
                "Smart gear, smooth shipping, zero-stress returns.",
                "Shop confidently with Northwind's 30-day promise.",
                "Quality products backed by friendly human support.",
            ]
            if self.temperature >= 0.5:
                return random.choice(variants)
            return variants[0]

        if self.temperature >= 0.5:
            openers = [
                "Happy to help! ",
                "Great question — ",
                "Here is a quick overview: ",
            ]
            return random.choice(openers) + base_reply
        return base_reply

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tool_msg = self._maybe_tool_call(messages)
        if tool_msg is not None:
            return ChatResult(generations=[ChatGeneration(message=tool_msg)])
        reply = self._synthesize_response(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        result = self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        msg = result.generations[0].message
        text = str(msg.content)
        if not text:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_calls=getattr(msg, "tool_calls", [])))
            return
        for word in text.split(" "):
            yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))


def get_provider_info() -> dict[str, str]:
    """Return the active provider configuration resolved from environment variables."""
    load_dotenv(_COURSE_ROOT / ".env", override=False)
    provider = os.getenv("PROVIDER", "demo").lower().strip()
    emb_provider = os.getenv("EMBEDDINGS_PROVIDER", "local").lower().strip()
    return {
        "provider": provider,
        "embeddings_provider": emb_provider,
        "allow_demo_fallback": os.getenv("ALLOW_DEMO_FALLBACK", "true").lower().strip(),
    }


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    **kwargs: Any,
) -> BaseChatModel:
    """Return a configured LangChain ``BaseChatModel`` for the active provider.

    Args:
        provider: Override ``PROVIDER`` in ``.env`` (``azure_openai``, ``openai``, ``ollama``, ``demo``).
        model: Optional model/deployment name override.
        temperature: Sampling temperature (default ``0.0`` for deterministic outputs).
        **kwargs: Extra keyword arguments forwarded to the underlying chat model class.
    """
    load_dotenv(_COURSE_ROOT / ".env", override=False)
    active = (provider or os.getenv("PROVIDER", "demo")).lower().strip()
    allow_fallback = os.getenv("ALLOW_DEMO_FALLBACK", "true").lower().strip() == "true"

    if active == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if api_key:
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=temperature,
                api_key=api_key,
                **kwargs,
            )
        if not allow_fallback:
            raise ValueError("PROVIDER=openai requires OPENAI_API_KEY in .env")

    elif active == "azure_openai":
        api_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
        if api_key and endpoint:
            from langchain_openai import AzureChatOpenAI

            return AzureChatOpenAI(
                azure_deployment=model or os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
                azure_endpoint=endpoint,
                api_key=api_key,
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
                temperature=temperature,
                **kwargs,
            )
        if not allow_fallback:
            raise ValueError("PROVIDER=azure_openai requires AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT in .env")

    elif active == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
        if _ollama_is_reachable(base_url):
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=model or os.getenv("OLLAMA_MODEL", "llama3.2"),
                base_url=base_url,
                temperature=temperature,
                **kwargs,
            )
        if not allow_fallback:
            raise ConnectionError(f"Ollama server is not reachable at {base_url}")

    elif active != "demo" and not allow_fallback:
        raise ValueError(f"Unsupported PROVIDER='{active}'. Choose azure_openai, openai, ollama, or demo.")

    return NorthwindDemoChatModel(
        model_name=model or f"northwind-demo ({active})",
        temperature=temperature,
    )


def get_embeddings(
    provider: str | None = None,
    model: str | None = None,
) -> Embeddings:
    """Return a LangChain ``Embeddings`` instance, defaulting to local ``all-MiniLM-L6-v2``.

    Using ``EMBEDDINGS_PROVIDER=local`` lets all RAG demos and labs run offline without any API key.
    """
    load_dotenv(_COURSE_ROOT / ".env", override=False)
    active = (provider or os.getenv("EMBEDDINGS_PROVIDER") or os.getenv("PROVIDER", "local")).lower().strip()

    if active == "openai" and os.getenv("OPENAI_API_KEY", "").strip():
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        )

    if active == "azure_openai" and os.getenv("AZURE_OPENAI_API_KEY", "").strip() and os.getenv("AZURE_OPENAI_ENDPOINT", "").strip():
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(
            azure_deployment=model or os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", "").strip(),
            api_key=os.getenv("AZURE_OPENAI_API_KEY", "").strip(),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )

    if active == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
        if _ollama_is_reachable(base_url):
            from langchain_ollama import OllamaEmbeddings

            return OllamaEmbeddings(
                model=model or os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
                base_url=base_url,
            )

    from langchain_huggingface import HuggingFaceEmbeddings

    local_model = model or os.getenv("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(model_name=local_model)
