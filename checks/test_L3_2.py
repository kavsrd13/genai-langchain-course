"""Checks for Lab L3.2: Semantic FAQ Search."""

from checks.nb_helper import load_lab_namespace


def test_l3_2_semantic_faq():
    ns = load_lab_namespace("L3_2_faq_semantic_search.ipynb")
    fn = ns.get("find_top_faqs")
    assert callable(fn), "Define find_top_faqs(query, faqs, top_k=3)"

    matches = ns.get("top_matches")
    assert isinstance(matches, list) and len(matches) == 3, "top_matches must have 3 items"
    for q, score in matches:
        assert isinstance(q, str) and len(q) > 5
        assert isinstance(score, float) and -1.0 <= score <= 1.0
    # At least one return/shipping FAQ should rank in top 3 for damaged speaker return query
    joined = " ".join(q.lower() for q, _ in matches)
    assert "return" in joined or "damaged" in joined
