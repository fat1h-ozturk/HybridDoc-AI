# Local Semantic Retrieval Implementation Plan

> **For agentic workers:** Use subagent-driven-development. Complete tasks with tests and independent review.

**Goal:** Add opt-in local semantic passage search and compare it with BM25 on the frozen twenty-question corpus.
**Architecture:** A fixed, pinned multilingual E5-small encoder loads from an explicitly prepared Hugging Face cache. Dense cosine search uses the same workbench search chunks and searchable text as BM25. The existing evaluator gains an optional dense mode; UI and default BM25 remain unchanged.
**Tech Stack:** Existing sentence-transformers/PyTorch/NumPy; optional install manifest only. No vector database, provider framework or generated answers.
**Spec:** User approved continuing after the BM25 baseline. Main-agent decisions: CPU-local multilingual-e5-small, pinned revision, explicit preparation/download only, same passage granularity/top-five ranks and frozen corpus. This round delivers CLI comparison, not UI/hybrid integration.

## Global Constraints

- Preserve eval_data/retrieval_questions.json SHA9fa08582a679cbdf067573bef001923fdb61b17734b4fc23b6565ce36d63efff and existing BM25 report SHA12840a8fe50fd2ac879deda6e1c6114dd4affe4d70001501153cafc3fb492283.
- Never tune questions, gold labels or models after seeing this corpus's scores. Choose model before measurements; report regressions/misses honestly.
- Default BM25 evaluator output must remain byte-identical; no UI/workbench/formula/answer/consent behavior changes.
- No PDF/questions sent to any model API. Only explicit preparation downloads public model weights/configuration; search/evaluation loads cached files only.
- Model ID intfloat/multilingual-e5-small; revision614241f622f53c4eeff9890bdc4f31cfecc418b3; CPU, safetensors, trust_remote_code=False, token=False, local_files_only=True at runtime. Prefix query inputs with query: and document inputs with passage: (including trailing space). Normalize embeddings, max512 tokens.
- Ordinary imports and full pytest must require no model weights/network or heavy model import on BM25 path. Tests use deterministic encoder doubles at external-model boundary.
- Preserve source order, IDs, text/hash/page/formula metadata; always answer_eligible=False. Dense nearest neighbors/similarity scores do not certify evidence or detect unanswered questions.
- Work on feat/local-semantic-retrieval based on c04f951. No push/merge/publish or unrelated dependency changes. No nested subagents.

## Review Focus

- Missing/partial cache must fail with preparation guidance; runtime must not silently download or fall back to another model.
- Prefixes/normalization, finite nonzero consistent vector shapes, empty corpora and deterministic source-order tie breaks need concrete regression tests.
- Exclude synthetic warning-only/blank chunks with the same extract_searchable_text helper as BM25; don't rank synthetic boilerplate or change chunk sizes for dense results.
- Deep-copy result metadata so caller mutation cannot corrupt later rankings/source metadata.
- Validate all gold input before loading model/preparing dense index; retain duplicate-page passage ranks and miss-inclusive precision rules.

### Task 1: Local E5 encoder and dense passage search

**Files:** Create src/embeddings/local_e5.py, src/retrieval/semantic_search.py, tests/test_local_e5.py, tests/test_semantic_search.py, requirements-semantic.txt.
**Interfaces:** LocalE5Encoder(cache_dir=None) with encode_passages(list[str])->2d array and encode_query(str)->1d array; DenseSearcher(chunks, encoder), search(question, top_k=5)->list[dict]. Prepare via python -m src.embeddings.local_e5 --download [--cache-dir DIR]; default cache root repo/.cache/embeddings/hub, no model/data upload. Use HF cache layout with fixed repo ID/revision, not arbitrary model-directory identity.

- [x] First write failing tests for lazy imports/no weights, missing or partial cache errors, explicit-only preparation pinned identity/allowed files, CPU/local/safe load options, query/passage prefixes and512 token configuration. Real model not required in pytest.
- [x] Allowed download files exactly config.json, model.safetensors, modules.json, sentence_bert_config.json, sentencepiece.bpe.model, special_tokens_map.json, tokenizer.json, tokenizer_config.json, 1_Pooling/config.json; no Python code, legacy pickle, ONNX/OpenVINO extras. Runtime checks required files before loading. Prepare may use huggingface_hub.snapshot_download; tests mock external boundary only.
- [x] Implement smallest fixed adapter with lazy optional imports and actionable missing-dependency/cache errors. Optional manifest sentence-transformers==6.1.0 (already installed/tested runtime), no changes existing lightweight requirements. Actual runtime test is controller-owned.
- [x] Test dense rank with hand-computed vectors unrelated to lexical overlap, cosine normalization, ties, top-k validation incl bool, empty/blank/question cases, finite/zero/wrong-shape embeddings, formulas/groups/flags/provenance and nested mutation isolation. Use actual extract_searchable_text for candidate inputs and one encoding per index, one per query.
- [x] Implement dense search without shared/global caches or DB. Original source_order/chunk_id preserved; skip warning-only/blank candidates; return independent copied chunk metadata plus rank, cosine score, excerpt, answer_eligible=False. No evidence-score threshold or automatic abstention claim.
- [x] Focused RED/GREEN, full suite once, self-review/commit owned files; detailed report in task-1-report.md.

### Task 2: Opt-in dense evaluation

**Files:** Modify src/evaluation/evaluate_retrieval.py and tests/test_retrieval_evaluation.py only.
**Interfaces:** evaluate_dataset(dataset_path, *, retriever="bm25", cache_dir=None)->dict; CLI adds --retriever {bm25,dense}, --cache-dir DIR. Existing no-argument behavior/output unchanged. Dense mode uses one LocalE5Encoder and one DenseSearcher per document on opened document.search_chunks, after full gold validation. Reuse existing scoring/aggregation rather than duplicate metrics.

- [x] Write failing tests for default BM25 report equality/lazy imports, invalid dense gold rejected before encoder loads, per-document preparation reuse, same corpus/chunks, top-five duplicate-page ranking/miss metrics and CLI cache/model errors. Use deterministic real dense scorer with fake encoder; no live model dependency.
- [x] Implement minimal branch in evaluator; no strategy framework, reranker, hybrid/UI integration. Dense report method identifies model ID/revision, prefixes, CPU/max512 and cosine; include runtime versions if available without changing BM25 report or adding machine-specific paths/timings. Scope warns dense always offers nearest neighbors, not calibrated probabilities/answer sufficiency.
- [x] Focused RED/GREEN and full suite once, confirm old BM25 artifact comparison byte equality; self-review and commit only owned files, task-2-report.md.

### Task 3: Frozen-corpus experiment and honest usage docs

**Files:** Controller creates eval_data/retrieval_baseline_dense_e5.json. Gemini edits docs/retrieval-evaluation.md and README.md only.

- [x] Controller prepares pinned model once, runs a real offline CPU smoke and frozen-corpus dense CLI, saves result. Repeat once for rank/metric consistency in same runtime; preserve both frozen old artifacts.
- [x] Record BM25 and dense overall/category metrics and per-case improvements/regressions without selecting another model or altering data. Note native-span fragmentation/model512-token limit, development-set size and no passage/answer verification guarantee.
- [x] Gemini documents optional setup, explicit download command versus cached offline evaluation, exact pinned model reference and commands, full honest metric comparison, BM25 default/UI unchanged. Cite model card and official SentenceTransformer offline API.
- [x] Independent whole-branch review, address concrete findings, update plan/ledger and retain local branch. Review approved c04f951..07d91e2 with no findings; full suite 765 passed, 1 skipped; real offline dense results repeated byte-identically.
