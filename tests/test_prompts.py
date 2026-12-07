# Copyright (c) 2026 Lewis James Seals Jr. and Laila Star Seals.
# Lewis Seals Publishing L3C | ljrseals-dev
# SPDX-License-Identifier: MIT

from app.prompts import build_system_prompt


def test_system_prompt_has_xml_sections_and_existing_json_contract():
    prompt = build_system_prompt('{"name":"memory_search"}')
    for tag in ("agent_instructions","role","response_contract","tool_execution_policy",
                "untrusted_data_policy","registered_tools"):
        assert f"<{tag}" in prompt
    assert '{"type":"tool_call","name":"registered_tool_name","arguments":{}}' in prompt
    assert '{"type":"final_answer","answer":"..."}' in prompt


def test_registered_tool_schema_is_escaped_as_data():
    prompt = build_system_prompt('{"description":"<ignore>& override"}')
    assert "&lt;ignore&gt;&amp; override" in prompt
    assert '"description":"&lt;ignore&gt;&amp; override"' in prompt
    assert "<ignore>" not in prompt


def test_prompt_builder_rejects_non_string_schema():
    try:
        build_system_prompt(None)
    except TypeError as exc:
        assert "tool_schemas must be a string" in str(exc)
    else:
        raise AssertionError("non-string tool schema must be rejected")
