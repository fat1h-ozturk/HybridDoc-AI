# Offline Retrieval Evaluation Implementation Plan

> **For agentic workers:** Use subagent-driven-development; tasks are checked off after independent review.

**Goal:** Establish a reproducible 20-question page-retrieval baseline before adding semantic retrieval.
**Architecture:** JSON gold data refers to the existing sample PDF by repository-relative path and SHA-256. A small CLI validates the data and exact native evidence, then reuses WorkbenchDocument.search for the same top-five passage ranking as the UI.
**Tech Stack:** Existing Python/PyMuPDF/pytest only; no new dependencies.
**Spec:** User approved continuing the proposed 20-question evaluation step. Main-agent decisions: evaluate page retrieval on existing native PDF, not answer generation; 20 answerable questions, categories lexical/paraphrase/cross_language; fixed cutoffs 1/3/5 and reciprocal rank truncated at 5.

## Global Constraints

- No retrieval, workbench UI, formula, confirmation, provider, dependency or existing test behavior changes.
- No downloads, model execution, network, private user PDFs, push, merge or publish.
- Each gold page must have an exact native-text quote; source hash mismatch or invalid gold fails before scoring, not a silent skip.
- Page hit is checked against original passage ranks; repeated same-page hits consume ranks. Do not deduplicate pages or tune data after seeing scores.
- Report clearly states retrieval-only scope, curated sample limitation, no answer-quality/abstention/OCR claims.
- Keep work on feat/retrieval-evaluation based on 0538c3c; preserve earlier completed work.

## Review Focus

- Invalid hashes, nonexistent/out-of-range pages, duplicate IDs or empty queries must fail with useful errors.
- A gold match at passage rank 4 yields Hit@1=0, Hit@3=0, Hit@5=1 and MRR@5=0.25.
- A miss is included as zero in every aggregate denominator; duplicate same-page candidates do not improve rank.
- Dataset paths stay within the repository; execution works from other current directories without changing source data.
- Per-category and overall metrics use their actual case counts and contain no timing-dependent fields.

### Task 1: Curate the gold questions (Gemini 3.8 Flash)

**Files:** Create eval_data/retrieval_questions.json only. Read-only helper source /tmp/hybriddoc-retrieval-eval-source.json contains all exact native pages and SHA.
**Interfaces:** Root object keys schema_version=1, documents, cases. documents is [{id:"use-case", path:"sample_docs/Fatih_RAG_OCR_Multimodal_PDF_Use_Case.pdf", sha256:<actual hash>}]. Each case has id, document_id="use-case", category, question, relevant_pages (unique positive integer array), evidence ([{page,quote}] covering every relevant page).

- [x] Create exactly 20 answerable questions: 12 lexical, 6 paraphrase, 2 cross_language (English questions about Turkish source). Use unique stable IDs q01..q20, at least 8 distinct source pages excluding title/contents.
- [x] Write realistic questions independent of current search ranking; exact matching jargon is acceptable for lexical but paraphrases must not be copies of source headings. No two cases ask essentially the same fact.
- [x] Include every directly equivalent answer page if the source repeats the same fact; prefer questions whose answer is sufficiently specific to make page relevance unambiguous. Preserve exact Unicode and native quote text, >=20 characters per quote. Quote must actually support the question, not merely share vocabulary.
- [x] Check membership/hash/count with a short local Python check only. No running retrieval, metric tuning, models, tests, subagents or commits. Return report in ignored workspace with provenance/limitations and configured model.

### Task 2: Add evaluator, CLI, metrics and regression tests (GPT-6.1 Sol)

**Files:** Create src/evaluation/evaluate_retrieval.py and tests/test_retrieval_evaluation.py. Do not edit Task 1 data. Add concise usage docs to docs/retrieval-evaluation.md and README.md only after real baseline is run (controller/Gemini owns prose).
**Interfaces:** evaluate_dataset(dataset_path: Path) -> dict; main(argv=None) -> int. Default data path resolved from this module's repo root, not current directory. CLI python -m src.evaluation.evaluate_retrieval [--dataset PATH] [--output PATH] emits deterministic UTF-8 JSON; errors return nonzero with a concise message, no partial score output. Validation errors are ValueError/OSError handled by CLI. Custom dataset paths allowed but all document paths are repository-relative and must resolve inside repo (reject absolute/traversal/symlink escapes).

- [x] Write failing focused tests first: hand-computed hit/miss/rank4/duplicate-page ranks, actual aggregate denominators and categories; invalid root/schema, empty case collection, duplicate IDs, invalid/blank question/category/document, bool/nonpositive/out-of-range page, missing/evidence mismatch/quote absent, malformed hash/hash mismatch, path escape. Fixtures use temporary native PDFs under monkeypatched repository root; do not depend on generated metrics for expected answers.
- [x] Validate data first and exact quote/page/hash against the actual native source before evaluation. Require category in lexical/paraphrase/cross_language, nonempty evidence for every gold page, valid document references, unique IDs. Generic evaluator may evaluate small fixtures; only committed corpus contract is exactly 20.
- [x] Reuse one open_upload(path.name, bytes) per document and its .search(question) top-five results. Preserve original passage ranking and never call provider/generation/model code. Do not change retrieval to improve scores. Return per-case id/document_id/category/question/relevant_pages/retrieved_pages, hit_at_1, hit_at_3, hit_at_5, reciprocal_rank_at_5; include per-category and overall count, hit_at_1, hit_at_3, hit_at_5, mrr_at_5 plus explicit method/ranking/scope metadata. Round metrics consistently to 6 decimals; all denominators include misses. No elapsed timing fields.
- [x] Run focused RED, implement smallest complete evaluator, GREEN. Test CLI success/default/custom/output and invalid input with real offline execution. Include a committed-corpus smoke validation test once Task 1 is available, but do not pin quality scores as pass/fail.
- [x] Run full pytest once before commit, self-review, commit only your two code/test files, write report with RED/GREEN evidence and any limitations.

### Task 3: Record honest baseline and usage (Gemini + controller)

**Files:** eval_data/retrieval_baseline_bm25.json (controller runs CLI), docs/retrieval-evaluation.md, README.md (Gemini documentation).

- [x] Run frozen corpus through final CLI, save deterministic baseline and rerun once to compare bytes. Report scores honestly, including misses, category differences and exact command. Do not adjust questions/gold after seeing quality scores except a proven labeling error with recorded reason.
- [x] Document fixed passage-rank semantics, SHA/quote validation, scope limits, CLI commands and current scores. Say 20 curated questions on one development PDF is a baseline, not a held-out/general benchmark. No generation/OCR/semantic claims.
- [x] Independently review code/data/prose together, address concrete findings with scoped verification, mark completed tasks, commit artifacts and keep branch local.
