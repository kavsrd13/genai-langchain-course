"""Checks for Lab L4.1: Prompt Library."""

from langchain_core.prompts import ChatPromptTemplate
from checks.nb_helper import load_lab_namespace


def test_l4_1_prompt_library():
    ns = load_lab_namespace("L4_1_prompt_library.ipynb")
    for name in ["persona_template", "few_shot_template", "cot_template"]:
        tpl = ns.get(name)
        assert isinstance(tpl, ChatPromptTemplate), f"{name} must be a ChatPromptTemplate"
    outputs = ns.get("outputs")
    assert isinstance(outputs, dict)
    for key in ["persona", "few_shot", "cot"]:
        assert isinstance(outputs.get(key), str) and len(outputs[key].strip()) > 5, f"outputs['{key}'] must be non-empty"
