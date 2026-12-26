"""Shared Northwind Retail HelpDesk tools for M6 agents and M7 RAG apps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

COURSE_ROOT = Path(__file__).resolve().parent.parent
ORDERS_PATH = COURSE_ROOT / "data" / "orders.json"

NORTHWIND_FAQS: list[dict[str, str]] = [
    {
        "topic": "returns",
        "q": "What is Northwind Retail's return window?",
        "a": "Unused items in original packaging can be returned within 30 days of delivery. Damaged items get free return shipping; change-of-mind returns have an $8.00 fee unless Gold Tier.",
    },
    {
        "topic": "shipping",
        "q": "How long does shipping take and when is it free?",
        "a": "Standard shipping takes 3-5 business days ($6.99, free on orders $50+). Express takes 1-2 business days ($14.99).",
    },
    {
        "topic": "warranty",
        "q": "What does the hardware warranty cover?",
        "a": "All Northwind electronics include a 1-year limited warranty for hardware defects; accidental spills/drops are excluded unless covered by Care+.",
    },
    {
        "topic": "support",
        "q": "What are HelpDesk support hours?",
        "a": "Northwind HelpDesk is available 24/7 via chat and 8 AM - 8 PM EST by phone.",
    },
]


def _load_orders() -> list[dict[str, Any]]:
    data = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
    return list(data.get("orders", []))


@tool
def get_order_status(order_id: str) -> str:
    """Look up the live status, carrier, tracking number, and ETA for a Northwind order ID."""
    clean_id = str(order_id).strip().lstrip("#")
    for order in _load_orders():
        if str(order["order_id"]) == clean_id:
            items = ", ".join(f"{it['name']} (x{it['qty']})" for it in order["items"])
            return (
                f"Order #{clean_id} for {order['customer_name']}: "
                f"Status={order['status']}, Carrier={order['carrier']}, "
                f"Tracking={order['tracking_number']}, Estimated Delivery={order['estimated_delivery']}, "
                f"Items=[{items}], Total=${order['total_amount']:.2f}."
            )
    return f"Order #{clean_id} was not found in Northwind orders database."


@tool
def calculate_refund(amount: float, days_since_purchase: int, damaged: bool = False) -> str:
    """Calculate the eligible Northwind refund amount given item price, days since delivery, and damage status."""
    if days_since_purchase <= 30:
        fee = 0.0 if damaged else 8.0
        refund = max(0.0, round(amount - fee, 2))
        reason = "damaged item (return shipping waived)" if damaged else "standard 30-day return ($8.00 return shipping deducted)"
        return f"Eligible for card refund of ${refund:.2f} ({reason})."
    if days_since_purchase <= 45:
        restock = round(amount * 0.15, 2)
        credit = max(0.0, round(amount - restock, 2))
        return f"Past 30-day card window ({days_since_purchase} days): eligible for ${credit:.2f} Northwind Store Credit (15% restocking fee)."
    return f"Not eligible for standard return ({days_since_purchase} days > 45-day limit). Check 1-year warranty if defective."


@tool
def search_faq(query: str) -> str:
    """Search Northwind Retail quick-reference FAQs for shipping, returns, warranty, or support hours."""
    q_words = set(query.lower().split())
    best = NORTHWIND_FAQS[0]
    best_score = -1
    for item in NORTHWIND_FAQS:
        haystack = f"{item['topic']} {item['q']} {item['a']}".lower()
        score = sum(1 for w in q_words if len(w) > 2 and w in haystack)
        if score > best_score:
            best_score = score
            best = item
    return f"FAQ ({best['topic']}): {best['q']} -> {best['a']}"
