"""Checks for Lab L4.2: Structured JSON Ticket Summary."""

from checks.nb_helper import load_lab_namespace


def test_l4_2_json_summaries():
    ns = load_lab_namespace("L4_2_ticket_json_summary.ipynb")
    summaries = ns.get("summaries")
    assert isinstance(summaries, list) and len(summaries) == 5, "summaries must have 5 dicts"
    required_keys = {"ticket_id", "category", "priority", "summary", "recommended_action"}
    for item in summaries:
        assert isinstance(item, dict)
        assert required_keys.issubset(item.keys()), f"Missing keys in {item}"
        assert all(isinstance(item[k], str) and len(item[k].strip()) > 0 for k in required_keys)
