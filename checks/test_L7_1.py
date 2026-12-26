"""Checks for Lab L7.1: Chroma Indexing."""

from checks.nb_helper import load_lab_namespace


def test_l7_1_chroma_indexing():
    ns = load_lab_namespace("L7_1_chroma_indexing.ipynb")
    chunks = ns.get("chunks", [])
    assert len(chunks) >= 7, "Expected >= 7 split chunks across the policy docs"
    vs = ns.get("vectorstore")
    assert vs is not None, "vectorstore must be created"
    assert vs._collection.count() == len(chunks)
    results = ns.get("results", [])
    assert len(results) == 3
    assert any("return" in d.metadata.get("source_file", "").lower() for d in results)
