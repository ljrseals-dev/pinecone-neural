# Five-Nines Pipeline — Pinecone Neural

**Target:** `ljrseals-dev/pinecone-neural`  
**Base:** `main` at `30a2b5bf5b002b2454dc28f8f33ae633e5d9aa1c`  
**Working branch:** `five-nines/anthropic-xml-header`

## Scope

Install a provider-neutral XML-tagged system-prompt envelope in the existing agent harness, retain the JSON tool-call protocol, and update the repository MIT copyright notice. “Anthropic-style” describes the XML-tagged prompt organization only; this is not an Anthropic SDK integration or an official compatibility claim.

## Attribution

Requested attribution:

```text
Copyright (c) 2026 Lewis James Seals Jr. and Laila Star Seals.
Lewis Seals Publishing L3C | ljrseals-dev
SPDX-License-Identifier: MIT
```

The MIT license remains in force. Existing distinct contributor and third-party notices must not be removed. A repository-wide source-header sweep remains a separate acceptance item; this initial implementation updates the touched Python files and LICENSE only.

## Prompt contract

- Explicit XML sections: role, response contract, tool execution policy, untrusted-data policy, and registered tools.
- Preserve the existing `tool_call` and `final_answer` JSON object forms.
- Tool schemas remain JSON data and are XML-escaped before prompt insertion.
- No Anthropic-specific request parameters or SDK dependencies.
- Host-side tool registry validation remains authoritative.

## Acceptance gates

1. Confirm repository identity, default branch, base SHA, and CI status.
2. Preserve the existing tool-call behavior and all existing tests.
3. Test prompt sections, exact JSON response forms, schema escaping, and type rejection.
4. Run `python -m compileall -q app tests`.
5. Run `python -m pytest -q`.
6. Require GitHub Actions green on the candidate commit before opening a PR.
7. Do not merge while checks are red, missing, or running.

## Baseline evidence

- Existing GitHub Actions run `44662427223`: success on the base commit.
- Local clone/test attempt: **NOT RUN**; the execution container could not resolve github.com.
- Existing `app/harness.py` built the system prompt inline. It prohibited arbitrary Python/shell/SQL execution and treated retrieved memories and tool outputs as untrusted.
- The full baseline test suite has not been claimed as locally executed.

## Change record

- Extract system prompt construction into `app/prompts.py`.
- Use explicit XML tags and escape registered-tool JSON as data.
- Add focused tests for prompt structure and escaping.
- Update the MIT license copyright notice with the requested attribution.
- Tests: **WRITTEN, NOT RUN LOCALLY**. GitHub Actions is the execution gate.
