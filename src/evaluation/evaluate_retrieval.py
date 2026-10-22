"""Offline curated page-retrieval baseline using the workbench's passage ranks."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
import sys

from src.retrieval.search_pdf import tokenize
from src.workbench import WorkbenchDocument, open_upload

REPO_ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = ("lexical", "paraphrase", "cross_language")


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _entries(data, name):
    entries = data.get(name)
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{name} must be a nonempty array")
    ids = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"{name} entries must be objects")
        entry_id = _text(entry.get("id"), f"{name} id")
        if entry_id in ids:
            raise ValueError(f"duplicate {name} id: {entry_id}")
        ids.add(entry_id)
    return entries


def _validate_dataset(data):
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("dataset must be an object with schema_version 1")
    documents = _entries(data, "documents")
    cases = _entries(data, "cases")
    root = REPO_ROOT.resolve()
    opened: dict[str, WorkbenchDocument] = {}
    for document in documents:
        document_id = document["id"]
        path_text = _text(document.get("path"), f"document {document_id} path")
        relative = Path(path_text)
        windows = PureWindowsPath(path_text)
        path = (root / relative).resolve()
        if (relative.is_absolute() or windows.is_absolute() or ".." in relative.parts
                or ".." in windows.parts or not path.is_relative_to(root)):
            raise ValueError(f"document {document_id} path must stay inside the repository")
        digest = document.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"document {document_id} sha256 must contain 64 hexadecimal characters")
        pdf_bytes = path.read_bytes()
        if hashlib.sha256(pdf_bytes).hexdigest() != digest.lower():
            raise ValueError(f"document {document_id} sha256 mismatch")
        opened[document_id] = open_upload(path.name, pdf_bytes)

    for case in cases:
        label = f"case {case['id']}"
        document_id = _text(case.get("document_id"), f"{label} document_id")
        if document_id not in opened:
            raise ValueError(f"{label} refers to an unknown document: {document_id}")
        category = _text(case.get("category"), f"{label} category")
        if category not in CATEGORIES:
            raise ValueError(f"{label} category must be one of {', '.join(CATEGORIES)}")
        question = _text(case.get("question"), f"{label} question")
        if not tokenize(question):
            raise ValueError(f"{label} question must contain a searchable word")
        pages = case.get("relevant_pages")
        native_pages = opened[document_id].native_pages
        if (not isinstance(pages, list) or not pages
                or any(type(page) is not int or not 1 <= page <= len(native_pages) for page in pages)):
            raise ValueError(f"{label} relevant_pages must contain valid positive integer PDF pages")
        if len(set(pages)) != len(pages):
            raise ValueError(f"{label} relevant_pages must be unique")
        evidence = case.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            raise ValueError(f"{label} requires evidence for every relevant page")
        supported = set()
        for item in evidence:
            if not isinstance(item, dict):
                raise ValueError(f"{label} evidence entries must be objects")
            page = item.get("page")
            if type(page) is not int or page not in pages:
                raise ValueError(f"{label} evidence page must be a relevant page")
            quote = _text(item.get("quote"), f"{label} evidence quote")
            if quote not in native_pages[page - 1]["text"]:
                raise ValueError(f"{label} evidence quote not found on page {page}")
            supported.add(page)
        if supported != set(pages):
            raise ValueError(f"{label} requires evidence for every relevant page")
    return documents, cases, opened


def _aggregate(cases):
    count = len(cases)
    metrics = {"count": count}
    for output, field in (("hit_at_1", "hit_at_1"), ("hit_at_3", "hit_at_3"),
                          ("hit_at_5", "hit_at_5"), ("mrr_at_5", "reciprocal_rank_at_5")):
        metrics[output] = round(sum(case[field] for case in cases) / count, 6)
    return metrics


def evaluate_dataset(dataset_path: Path, *, retriever="bm25", cache_dir=None) -> dict:
    """Validate all sources and gold evidence before computing any scores."""
    if retriever not in ("bm25", "dense"):
        raise ValueError("retriever must be bm25 or dense")
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    documents, cases, opened = _validate_dataset(data)
    searchers = opened
    if retriever == "dense":
        from src.embeddings.local_e5 import LocalE5Encoder, MODEL_ID, MODEL_REVISION

        encoder = LocalE5Encoder(cache_dir=cache_dir)
        from src.retrieval.semantic_search import DenseSearcher

        searchers = {document_id: DenseSearcher(document.search_chunks, encoder)
                     for document_id, document in opened.items()}
    results = []
    for case in cases:
        retrieved = [hit["page_number"] for hit in searchers[case["document_id"]].search(case["question"])[:5]]
        rank = next((index for index, page in enumerate(retrieved, 1)
                     if page in case["relevant_pages"]), None)
        result = {key: case[key] for key in ("id", "document_id", "category", "question", "relevant_pages")}
        result.update(retrieved_pages=retrieved,
                      **{f"hit_at_{k}": int(rank is not None and rank <= k) for k in (1, 3, 5)},
                      reciprocal_rank_at_5=1 / rank if rank else 0.0)
        results.append(result)
    overall = _aggregate(results)
    by_category = {category: _aggregate(selected) for category in CATEGORIES
                   if (selected := [case for case in results if case["category"] == category])}
    for result in results:
        result["reciprocal_rank_at_5"] = round(result["reciprocal_rank_at_5"], 6)
    report = {
        "schema_version": 1,
        "method": "Offline BM25 via WorkbenchDocument.search (top five passages)",
        "ranking": "Original passage ranks; repeated pages consume ranks; page relevance uses any gold page.",
        "scope": "Curated page-retrieval baseline, not a held-out/general benchmark; no answer-quality, abstention or OCR claims.",
        "documents": [{key: document[key] for key in ("id", "path", "sha256")} for document in documents],
        "cases": results,
        "overall": overall,
        "by_category": by_category,
    }
    if retriever == "dense":
        from importlib import metadata

        report["method"] = (
            f"Offline dense cosine via {MODEL_ID} at revision {MODEL_REVISION} "
            "(prefixes 'query: ' and 'passage: '; CPU; normalized embeddings; max512 tokens; top five passages)"
        )
        report["scope"] += (
            " Dense offers nearest neighbors whenever searchable passages exist; cosine scores are not "
            "calibrated probabilities or evidence of answer sufficiency."
        )
        report["runtime_versions"] = {}
        for package in ("sentence-transformers", "torch", "numpy"):
            try:
                report["runtime_versions"][package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                pass
    return report


def main(argv=None) -> int:
    """Emit deterministic UTF-8 JSON; invalid input never emits partial scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "eval_data" / "retrieval_questions.json")
    parser.add_argument("--output", type=Path, help="Also save the report as UTF-8 JSON")
    parser.add_argument("--retriever", choices=("bm25", "dense"), default="bm25")
    parser.add_argument("--cache-dir", type=Path, help="Prepared local E5 cache for dense retrieval")
    args = parser.parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            report = evaluate_dataset(args.dataset, retriever=args.retriever, cache_dir=args.cache_dir)
        rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if args.output:
            args.output.write_text(rendered, encoding="utf-8")
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Retrieval evaluation failed: {exc}", file=sys.stderr)
        return 1
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
