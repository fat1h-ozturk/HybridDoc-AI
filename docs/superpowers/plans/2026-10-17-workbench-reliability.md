# Workbench Reliability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox syntax for tracking.

**Goal:** Fix the reproduced ordinary-field and Ollama inventory failures, then avoid repeated preparation when searching the same PDF.

**Architecture:** Keep the existing local PDF, BM25, evidence and provider interfaces. Apply narrow input validation changes and keep prepared search data only on its owning WorkbenchDocument.

**Tech Stack:** Python, PyMuPDF, Streamlit, pytest, httpx; no new dependencies.

**Spec:** The user requested continued development with delegated agents after the repository inspection identified these three issues. This round implements those findings only. Main-agent choices: narrow recognized date/telephone exceptions, document-owned preparation, no new product features.

## Global Constraints

- Preserve source text, hashes, citations, confirmation scope, cloud consent, and answer_eligible=false.
- Actual formula records/groups and mathematical expressions remain blocked, even beside ordinary fields.
- No global or shared document cache, external model requests, model downloads, push, merge or publish.
- Add meaningful regression tests before changing production behavior; record RED and GREEN evidence.
- Work on fix/workbench-evidence-and-search in the current checkout; do not touch unrelated files.
- Implementers do not spawn agents. Controller owns independent review.

## Review Focus

- Date/phone-like arithmetic must not gain a blanket exemption.
- An ordinary field next to a formula must still be blocked.
- Malformed remote inventory must produce AnswerError, without exposing raw provider contents.
- Repeated searches must retain independently mutable result data and exact ranking/provenance.
- Documents with identical names must never share prepared data or source evidence.

### Task 1: Correct evidence guards and validate Ollama inventories

**Files:** Modify src/answers.py; add focused tests in tests/test_answers.py and/or tests/test_explicit_fields.py.

**Interfaces:** Preserve math_evidence_issue(item), evidence_issue(...), ollama_models(transport=...), and all provider APIs.

- [x] Write regressions for ordinary `Tarih: 17/10/2026` and `Telefon: +90 555 123 45 67` from real synthetic PDFs through open_upload/search/build_evidence. Both must pass evidence_issue when an explicit native relation exists and no formulas are present.
- [x] Pin narrow behavior: only recognized date/telephone labels with a strictly matching complete value qualify; scan all remaining source text for math. Test bare arithmetic, malformed field values, nearby math, actual formula metadata, and unchanged confirmation requirements. Do not globally strip date-like numbers or plus signs. Keep actual native formula metadata authoritative.
- [x] Write regressions for Ollama JSON null, wrong root/list types, non-object entries, missing/non-string names and malformed cloud entries. All invalid shapes raise AnswerError; valid local/remote filtering stays unchanged, and inventories remain bounded.
- [x] Run the new tests and record expected failures. Implement the smallest fix in shared functions, with no unrelated refactor.
- [x] Run focused tests and the full suite using .venv/bin/python -m pytest. Read your diff, commit only task files, and report evidence and limitations.

### Task 2: Prepare document search data once

**Files:** Modify src/workbench.py; tests in tests/test_workbench.py. Keep public constructor compatibility if existing callers construct WorkbenchDocument directly.

**Interfaces:** Preserve open_upload(name, data), WorkbenchDocument.search(question), result schemas, top-five ranking and source_crop.

- [x] First write regressions showing repeated real-PDF searches preserve ranking, source text/hash/geometry, and don't repeat BM25 preparation or full-document explicit_fields extraction. Use a narrow spy around actual preparation, not a fake search engine.
- [x] Test documents with identical names and different bytes remain isolated; mutation of one returned result's nested context/formula data cannot poison subsequent searches.
- [x] Record RED. Store prepared data on its owning document; keep only bounded document-lifetime state and keep PDF handles closed. No global cache. Prefer simple eager or lazy fields over cache infrastructure.
- [x] Preserve empty-query behavior, scan-only PDFs, formula warnings, source crops and all source-confirmation guards.
- [x] Record GREEN, run focused and full pytest, self-review and commit only task files.

### Task 3: Document the implemented behavior

**Files:** docs/grounded-answers.md and sample_docs/workbench_demo.md only.

**Interfaces:** Human documentation only; no code/config/test changes.

- [x] Read final Task 1/2 changes and add a short Turkish explanation of the narrow date/telephone behavior, remaining formula guard, and document-session preparation.
- [x] Do not promise semantic verification, general OCR, date parsing, phone validation, new model support or shared caching. Check links and diff; do not run models or the full test suite.
- [x] Report exactly which model executed this task and changed files. Controller reviews and commits documentation after implementation verification.
