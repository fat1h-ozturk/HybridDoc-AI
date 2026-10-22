"""Offline page-retrieval metrics and gold-data validation contracts."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pymupdf
import pytest


def make_dataset(root):
    """Equal-sized prose blocks give hand-checkable source-order ties."""
    pdf_path = root / "source.pdf"
    with pymupdf.open() as pdf:
        for blocks in (3, 1, 1):
            page = pdf.new_page()
            for block in range(blocks):
                page.insert_text((40, 50 + block * 100), "Common native evidence passage.")
        pdf.save(pdf_path)
    cases = []
    for case_id, category, question, page in [
        ("hit", "lexical", "Common", 1),
        ("rank4", "paraphrase", "Common", 2),
        ("miss", "paraphrase", "quasar", 3),
        ("rank5", "cross_language", "Common", 3),
    ]:
        cases.append({"id": case_id, "document_id": "source", "category": category,
                      "question": question, "relevant_pages": [page],
                      "evidence": [{"page": page, "quote": "Common native evidence passage."}]})
    return {"schema_version": 1, "documents": [{"id": "source", "path": "source.pdf",
            "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest()}], "cases": cases}


def save_dataset(root, data):
    path = root / "questions.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_passage_ranks_and_aggregate_denominators(tmp_path, monkeypatch):
    evaluator = importlib.import_module("src.evaluation.evaluate_retrieval")
    monkeypatch.setattr(evaluator, "REPO_ROOT", tmp_path)
    report = evaluator.evaluate_dataset(save_dataset(tmp_path, make_dataset(tmp_path)))
    hit, rank4, miss, rank5 = report["cases"]
    assert hit["retrieved_pages"] == [1, 1, 1, 2, 3]
    assert rank4 == {"id": "rank4", "document_id": "source", "category": "paraphrase",
                     "question": "Common", "relevant_pages": [2],
                     "retrieved_pages": [1, 1, 1, 2, 3], "hit_at_1": 0,
                     "hit_at_3": 0, "hit_at_5": 1, "reciprocal_rank_at_5": 0.25}
    assert (hit["hit_at_1"], hit["reciprocal_rank_at_5"]) == (1, 1.0)
    assert miss["retrieved_pages"] == []
    assert (miss["hit_at_5"], miss["reciprocal_rank_at_5"]) == (0, 0.0)
    assert rank5["reciprocal_rank_at_5"] == 0.2
    assert report["overall"] == {"count": 4, "hit_at_1": 0.25, "hit_at_3": 0.25,
                                  "hit_at_5": 0.75, "mrr_at_5": 0.3625}
    assert report["by_category"]["paraphrase"] == {
        "count": 2, "hit_at_1": 0.0, "hit_at_3": 0.0,
        "hit_at_5": 0.5, "mrr_at_5": 0.125}
    assert report["by_category"]["lexical"]["count"] == 1
    assert report["by_category"]["cross_language"]["count"] == 1


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    evaluator = importlib.import_module("src.evaluation.evaluate_retrieval")
    monkeypatch.setattr(evaluator, "REPO_ROOT", tmp_path)
    return evaluator, tmp_path, make_dataset(tmp_path)


@pytest.mark.parametrize("field,value", [
    ("question", ""), ("question", "  "), ("question", None), ("question", 1),
    ("question", "???"), ("category", "unknown"), ("category", ""),
    ("category", []), ("document_id", "missing"), ("document_id", ""),
    ("document_id", None), ("document_id", []), ("id", ""), ("id", None),
    ("relevant_pages", []), ("relevant_pages", [True]), ("relevant_pages", [0]),
    ("relevant_pages", [-1]), ("relevant_pages", [4]), ("relevant_pages", [1.0]),
    ("relevant_pages", ["1"]), ("relevant_pages", [1, 1]), ("relevant_pages", None),
    ("evidence", []), ("evidence", None), ("evidence", [{}]),
    ("evidence", [{"page": 2, "quote": "Common native evidence passage."}]),
    ("evidence", [{"page": True, "quote": "Common native evidence passage."}]),
    ("evidence", [{"page": 1, "quote": ""}]),
    ("evidence", [{"page": 1, "quote": "  "}]),
    ("evidence", [{"page": 1, "quote": "absent native quote"}]),
    ("evidence", [{"page": 1, "quote": 12}]),
])
def test_invalid_case_fails_before_any_search(dataset, monkeypatch, field, value):
    evaluator, root, data = dataset
    # An invalid later case must prevent scoring even the valid first case.
    data["cases"][-1][field] = value
    def unexpected_search(*args):
        pytest.fail("gold validation must finish before searching")
    monkeypatch.setattr(evaluator.WorkbenchDocument, "search", unexpected_search)
    with pytest.raises(ValueError):
        evaluator.evaluate_dataset(save_dataset(root, data))


@pytest.mark.parametrize("field,value", [
    ("id", ""), ("id", []), ("path", ""), ("path", None), ("path", []),
    ("path", "../source.pdf"), ("path", "nested/../source.pdf"),
    ("path", "/tmp/source.pdf"), ("path", "C:\\source.pdf"),
    ("sha256", "x" * 64), ("sha256", "0" * 63),
    ("sha256", "0" * 64), ("sha256", None),
])
def test_invalid_document_rejected(dataset, field, value):
    evaluator, root, data = dataset
    data["documents"][0][field] = value
    with pytest.raises(ValueError):
        evaluator.evaluate_dataset(save_dataset(root, data))


@pytest.mark.parametrize("data", [
    [], None, {}, {"schema_version": True}, {"schema_version": 2},
    {"schema_version": 1, "documents": [], "cases": []},
    {"schema_version": 1, "documents": {}, "cases": []},
])
def test_invalid_root_schema_or_collection(dataset, data):
    evaluator, root, _ = dataset
    with pytest.raises(ValueError):
        evaluator.evaluate_dataset(save_dataset(root, data))


@pytest.mark.parametrize("collection", ["documents", "cases"])
@pytest.mark.parametrize("problem", ["empty", "duplicate", "nonobject"])
def test_empty_duplicate_or_nonobject_entries_rejected(dataset, collection, problem):
    evaluator, root, data = dataset
    if problem == "empty":
        data[collection] = []
    elif problem == "duplicate":
        data[collection].append(data[collection][0].copy())
    else:
        data[collection].append("invalid entry")
    with pytest.raises(ValueError):
        evaluator.evaluate_dataset(save_dataset(root, data))


def test_evidence_required_for_every_relevant_page(dataset):
    evaluator, root, data = dataset
    data["cases"][0]["relevant_pages"] = [1, 2]
    with pytest.raises(ValueError, match="evidence"):
        evaluator.evaluate_dataset(save_dataset(root, data))


def test_quote_checked_on_its_claimed_page(dataset):
    evaluator, root, data = dataset
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 50), "First page has exclusive evidence.")
        pdf.new_page().insert_text((40, 50), "Common native evidence passage.")
        pdf.new_page().insert_text((40, 50), "Common native evidence passage.")
        pdf.save(root / "source.pdf")
    data["documents"][0]["sha256"] = hashlib.sha256((root / "source.pdf").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="quote"):
        evaluator.evaluate_dataset(save_dataset(root, data))


def test_document_symlink_escape_rejected(dataset, tmp_path):
    evaluator, root, data = dataset
    outside = tmp_path.parent / (tmp_path.name + "-outside.pdf")
    outside.write_bytes((root / "source.pdf").read_bytes())
    try:
        (root / "escape.pdf").symlink_to(outside)
        data["documents"][0]["path"] = "escape.pdf"
        with pytest.raises(ValueError, match="repository"):
            evaluator.evaluate_dataset(save_dataset(root, data))
    finally:
        outside.unlink()


def test_reuses_document_and_reports_provenance(dataset, monkeypatch):
    evaluator, root, data = dataset
    actual_open = evaluator.open_upload
    opened = []
    def open_once(name, pdf_bytes):
        opened.append(name)
        return actual_open(name, pdf_bytes)
    monkeypatch.setattr(evaluator, "open_upload", open_once)
    report = evaluator.evaluate_dataset(save_dataset(root, data))
    assert opened == ["source.pdf"]
    assert report["documents"] == data["documents"]
    assert "BM25" in report["method"]
    assert "passage" in report["ranking"]
    assert "curated" in report["scope"].lower()
    assert "answer" in report["scope"]


def test_cli_custom_default_output_and_determinism(dataset, capsys, monkeypatch):
    evaluator, root, data = dataset
    # Preserve non-ASCII questions in emitted JSON while searching real native text.
    data["cases"][0]["question"] = "Common café"
    path = save_dataset(root, data)
    output = root / "report.json"
    assert evaluator.main(["--dataset", str(path), "--output", str(output)]) == 0
    first = capsys.readouterr()
    assert not first.err
    assert "café" in first.out
    assert output.read_text(encoding="utf-8") == first.out
    assert json.loads(first.out)["overall"]["count"] == 4
    (root / "eval_data").mkdir()
    (root / "eval_data" / "retrieval_questions.json").write_bytes(path.read_bytes())
    elsewhere = root / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert evaluator.main([]) == 0
    second = capsys.readouterr()
    assert second.out == first.out
    assert not second.err


@pytest.mark.parametrize("problem", ["invalid_json", "invalid_gold", "missing", "output_directory"])
def test_cli_errors_have_no_score_output(dataset, capsys, problem):
    evaluator, root, data = dataset
    path = save_dataset(root, data)
    arguments = ["--dataset", str(path)]
    if problem == "invalid_json":
        path.write_text("{broken", encoding="utf-8")
    elif problem == "invalid_gold":
        data["cases"][-1]["evidence"] = []
        save_dataset(root, data)
    elif problem == "missing":
        path.unlink()
    else:
        arguments += ["--output", str(root)]
    assert evaluator.main(arguments) != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip()
    assert "Traceback" not in captured.err


def test_mrr_rounds_after_averaging_including_misses(dataset):
    evaluator, root, data = dataset
    # Equal passages on three pages put the relevant page at rank 3.
    with pymupdf.open() as pdf:
        for _ in range(3):
            pdf.new_page().insert_text((40, 50), "Common native evidence passage.")
        pdf.save(root / "source.pdf")
    data["documents"][0]["sha256"] = hashlib.sha256((root / "source.pdf").read_bytes()).hexdigest()
    data["cases"] = data["cases"][2:]
    data["cases"][1]["category"] = "paraphrase"
    report = evaluator.evaluate_dataset(save_dataset(root, data))
    assert report["cases"][1]["retrieved_pages"] == [1, 2, 3]
    assert report["cases"][1]["reciprocal_rank_at_5"] == 0.333333
    assert report["overall"]["mrr_at_5"] == 0.166667
    assert report["by_category"]["paraphrase"]["mrr_at_5"] == 0.166667


def test_module_cli_from_another_directory_with_native_fixture(dataset):
    evaluator, root, data = dataset
    repository = Path(evaluator.__file__).resolve().parents[2]
    # The subprocess resolves document paths against its real repository root.
    with tempfile.TemporaryDirectory(prefix=".retrieval-fixture-", dir=repository) as directory:
        source = Path(directory) / "source.pdf"
        source.write_bytes((root / "source.pdf").read_bytes())
        data["documents"][0]["path"] = source.relative_to(repository).as_posix()
        path = save_dataset(root, data)
        output = root / "subprocess-report.json"
        environment = dict(os.environ, PYTHONPATH=str(repository))
        command = [sys.executable, "-m", "src.evaluation.evaluate_retrieval",
                   "--dataset", str(path), "--output", str(output)]
        completed = subprocess.run(command, cwd=root, env=environment, capture_output=True,
                                   text=True, encoding="utf-8", timeout=30)
        assert completed.returncode == 0, completed.stderr
        assert completed.stderr == ""
        assert completed.stdout == output.read_text(encoding="utf-8")
        assert json.loads(completed.stdout)["overall"] == {
            "count": 4, "hit_at_1": 0.25, "hit_at_3": 0.25,
            "hit_at_5": 0.75, "mrr_at_5": 0.3625}
        path.write_text("invalid JSON", encoding="utf-8")
        failed = subprocess.run(command, cwd=root, env=environment, capture_output=True,
                                text=True, encoding="utf-8", timeout=30)
        assert failed.returncode != 0
        assert failed.stdout == ""
        assert "Retrieval evaluation failed" in failed.stderr
        assert output.read_text(encoding="utf-8") == completed.stdout


def test_committed_corpus_validates_twenty_curated_questions():
    evaluator = importlib.import_module("src.evaluation.evaluate_retrieval")
    repository = Path(evaluator.__file__).resolve().parents[2]
    report = evaluator.evaluate_dataset(repository / "eval_data" / "retrieval_questions.json")
    assert len(report["cases"]) == report["overall"]["count"] == 20
    assert [case["id"] for case in report["cases"]] == [f"q{i:02}" for i in range(1, 21)]
    assert {category: metrics["count"] for category, metrics in report["by_category"].items()} == {
        "lexical": 12, "paraphrase": 6, "cross_language": 2}
    relevant_pages = {page for case in report["cases"] for page in case["relevant_pages"]}
    assert len(relevant_pages) >= 8
    assert min(relevant_pages) > 2


def test_default_and_explicit_bm25_keep_frozen_report_bytes():
    evaluator = importlib.import_module("src.evaluation.evaluate_retrieval")
    path = evaluator.REPO_ROOT / "eval_data" / "retrieval_questions.json"
    expected = (path.parent / "retrieval_baseline_bm25.json").read_bytes()
    for options in ({}, {"retriever": "bm25", "cache_dir": Path("unused-cache")}):
        report = evaluator.evaluate_dataset(path, **options)
        rendered = (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
        assert rendered == expected


def test_bm25_import_and_evaluation_never_import_optional_dense_runtime():
    repository = Path(__file__).resolve().parents[1]
    program = """
import importlib.abc
import sys
class NoDenseImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch', 'transformers', 'sentence_transformers', 'huggingface_hub'} or fullname in {'src.embeddings.local_e5', 'src.retrieval.semantic_search'}:
            raise AssertionError('BM25 imported optional dense module: ' + fullname)
sys.meta_path.insert(0, NoDenseImports())
from src.evaluation.evaluate_retrieval import main
raise SystemExit(main(['--retriever', 'bm25']))
"""
    completed = subprocess.run([sys.executable, "-c", program], cwd=repository,
                               capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stderr.decode()
    assert completed.stderr == b""
    assert completed.stdout == (repository / "eval_data/retrieval_baseline_bm25.json").read_bytes()


def test_invalid_dense_gold_fails_before_encoder_loading(dataset, monkeypatch):
    evaluator, root, data = dataset
    adapter = importlib.import_module("src.embeddings.local_e5")
    def unexpected_encoder(*args, **kwargs):
        pytest.fail("all gold validation must precede encoder loading")
    monkeypatch.setattr(adapter, "LocalE5Encoder", unexpected_encoder)
    data["cases"][-1]["evidence"] = []
    with pytest.raises(ValueError, match="evidence"):
        evaluator.evaluate_dataset(save_dataset(root, data), retriever="dense")


def test_dense_reuses_real_chunk_indexes_and_keeps_passage_rank_metrics(dataset, monkeypatch):
    evaluator, root, data = dataset
    adapter = importlib.import_module("src.embeddings.local_e5")
    from src.retrieval.search_pdf import extract_searchable_text
    # Six passages: the final page is the semantic match for the miss query;
    # its gold page 3 moves to rank 6, outside the top-five metric window.
    with pymupdf.open(root / "source.pdf") as pdf:
        pdf.new_page().insert_text((40, 50), "Distant semantic passage.")
        pdf.saveIncr()
    data["documents"][0]["sha256"] = hashlib.sha256((root / "source.pdf").read_bytes()).hexdigest()
    data["documents"].append({**data["documents"][0], "id": "second"})
    data["cases"].append({**data["cases"][0], "id": "second-hit", "document_id": "second"})
    prepared, queries, encoders, opened = [], [], [], []
    cache = root / "chosen-cache"
    class FakeEncoder:
        def __init__(self, cache_dir=None):
            encoders.append(cache_dir)
        def encode_passages(self, passages):
            prepared.append(passages)
            return [[1, 0]] * 5 + [[-1, 0]]
        def encode_query(self, question):
            queries.append(question)
            return [-1, 0] if question == "quasar" else [1, 0]
    actual_open = evaluator.open_upload
    def capture_open(name, pdf_bytes):
        document = actual_open(name, pdf_bytes)
        opened.append(document)
        return document
    def unexpected_bm25(*args):
        pytest.fail("dense evaluation must use DenseSearcher")
    monkeypatch.setattr(adapter, "LocalE5Encoder", FakeEncoder)
    monkeypatch.setattr(evaluator, "open_upload", capture_open)
    monkeypatch.setattr(evaluator.WorkbenchDocument, "search", unexpected_bm25)
    report = evaluator.evaluate_dataset(save_dataset(root, data), retriever="dense", cache_dir=cache)
    assert encoders == [cache]
    assert len(prepared) == len(opened) == 2
    assert prepared == [[text for chunk in document.search_chunks
                         if (text := extract_searchable_text(chunk)).strip()]
                        for document in opened]
    assert prepared[0] == ["Common native evidence passage."] * 5 + ["Distant semantic passage."]
    assert queries == [case["question"] for case in data["cases"]]
    hit, rank4, miss, rank5, second = report["cases"]
    assert hit["retrieved_pages"] == rank4["retrieved_pages"] == rank5["retrieved_pages"] == [1, 1, 1, 2, 3]
    assert rank4["reciprocal_rank_at_5"] == 0.25
    assert rank5["reciprocal_rank_at_5"] == 0.2
    assert miss["retrieved_pages"] == [4, 1, 1, 1, 2]
    assert (miss["hit_at_1"], miss["hit_at_3"], miss["hit_at_5"], miss["reciprocal_rank_at_5"]) == (0, 0, 0, 0.0)
    assert second["hit_at_1"] == 1
    assert report["overall"] == {"count": 5, "hit_at_1": 0.4, "hit_at_3": 0.4,
                                  "hit_at_5": 0.8, "mrr_at_5": 0.49}
    assert report["by_category"]["paraphrase"]["mrr_at_5"] == 0.125
    assert report["documents"] == data["documents"]
    for detail in (adapter.MODEL_ID, adapter.MODEL_REVISION, "query: ", "passage: ", "CPU", "512", "cosine"):
        assert detail in report["method"]
    for limitation in ("nearest neighbors", "probabilities", "answer sufficiency"):
        assert limitation in report["scope"]


def test_dense_reports_available_runtime_versions_without_heavy_imports(dataset, monkeypatch):
    evaluator, root, data = dataset
    adapter = importlib.import_module("src.embeddings.local_e5")
    from importlib import metadata
    class FakeEncoder:
        def __init__(self, cache_dir=None):
            pass
        def encode_passages(self, passages):
            return [[1, 0]] * len(passages)
        def encode_query(self, question):
            return [1, 0]
    def installed_version(name):
        if name == "torch":
            raise metadata.PackageNotFoundError(name)
        return {"sentence-transformers": "6.1.0", "numpy": "2.0.0"}[name]
    monkeypatch.setattr(adapter, "LocalE5Encoder", FakeEncoder)
    monkeypatch.setattr(metadata, "version", installed_version)
    report = evaluator.evaluate_dataset(save_dataset(root, data), retriever="dense")
    assert report["runtime_versions"] == {"sentence-transformers": "6.1.0", "numpy": "2.0.0"}


@pytest.mark.parametrize("retriever", ["hybrid", "DENSE", "", None])
def test_unknown_retriever_is_rejected(dataset, retriever):
    evaluator, root, data = dataset
    with pytest.raises(ValueError, match="retriever"):
        evaluator.evaluate_dataset(save_dataset(root, data), retriever=retriever)


def test_dense_cli_missing_cache_has_no_partial_output(dataset, capsys):
    evaluator, root, data = dataset
    output = root / "existing-report.json"
    output.write_text("previous report", encoding="utf-8")
    arguments = ["--dataset", str(save_dataset(root, data)), "--retriever", "dense",
                 "--cache-dir", str(root / "missing-cache"), "--output", str(output)]
    assert evaluator.main(arguments) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--download" in captured.err and "--cache-dir" in captured.err
    assert "Traceback" not in captured.err
    assert output.read_text(encoding="utf-8") == "previous report"


def test_dense_cli_model_error_has_no_partial_output(dataset, capsys, monkeypatch):
    evaluator, root, data = dataset
    adapter = importlib.import_module("src.embeddings.local_e5")
    def failed_encoder(cache_dir=None):
        print("model diagnostic")
        raise RuntimeError("Pinned model could not load; prepare the local cache again")
    monkeypatch.setattr(adapter, "LocalE5Encoder", failed_encoder)
    assert evaluator.main(["--dataset", str(save_dataset(root, data)), "--retriever", "dense"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "model diagnostic" in captured.err and "prepare the local cache" in captured.err
    assert "Traceback" not in captured.err
