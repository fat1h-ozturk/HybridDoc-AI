"""Dense retrieval tests use hand-computed vectors, never live model weights."""

from copy import deepcopy
import importlib

import numpy as np
import pytest


class Encoder:
    def __init__(self, passages, query):
        self.passages = passages
        self.query = query
        self.passage_calls = []
        self.query_calls = []

    def encode_passages(self, texts):
        self.passage_calls.append(texts)
        return self.passages

    def encode_query(self, question):
        self.query_calls.append(question)
        return self.query


def searcher(chunks, encoder):
    return importlib.import_module("src.retrieval.semantic_search").DenseSearcher(chunks, encoder)


def test_cosine_ranking_ignores_lexical_overlap_and_encodes_once_per_index_and_query():
    chunks = [
        {"text": "query exact lexical overlap", "chunk_id": "first", "source_order": 1},
        {"text": "completely different passage", "chunk_id": "second", "source_order": 2},
        {"text": "third passage", "chunk_id": "third", "source_order": 3},
    ]
    encoder = Encoder([[100, 100], [2, 0], [-1, 0]], [3, 0])
    index = searcher(chunks, encoder)
    results = index.search("query exact lexical overlap")
    assert [r["chunk_id"] for r in results] == ["second", "first", "third"]
    assert [r["score"] for r in results] == pytest.approx([1, 0.7071067811865475, -1])
    assert [r["rank"] for r in results] == [1, 2, 3]
    assert encoder.passage_calls == [[c["text"] for c in chunks]]
    assert encoder.query_calls == ["query exact lexical overlap"]
    assert len(index.search("again", top_k=1)) == 1
    assert len(encoder.passage_calls) == 1
    assert encoder.query_calls == ["query exact lexical overlap", "again"]


def test_equal_cosines_use_original_source_order_and_stable_input_order():
    chunks = [
        {"text": "a", "chunk_id": "late", "source_order": 8},
        {"text": "b", "chunk_id": "early", "source_order": 2},
        {"text": "c", "chunk_id": "also-early", "source_order": 2},
    ]
    results = searcher(chunks, Encoder([[1, 0], [1, 0], [1, 0]], [1, 0])).search("anything")
    assert [r["chunk_id"] for r in results] == ["early", "also-early", "late"]


@pytest.mark.parametrize("top_k", [True, False, 0, -1, 1.5, "2", None])
def test_invalid_top_k_is_rejected_even_for_empty_corpus(top_k):
    with pytest.raises(ValueError, match="top_k"):
        searcher([], Encoder([], [])).search("query", top_k=top_k)


@pytest.mark.parametrize("question", [None, 42, ["question"]])
def test_non_string_question_is_rejected(question):
    with pytest.raises(ValueError, match="question"):
        searcher([], Encoder([], [])).search(question)


def test_blank_questions_and_empty_corpora_do_not_encode_queries():
    encoder = Encoder([[1, 0]], [1, 0])
    index = searcher([{"text": "content"}], encoder)
    assert index.search("") == []
    assert index.search(" \n\t") == []
    assert encoder.query_calls == []
    empty_encoder = Encoder([], [])
    assert searcher([], empty_encoder).search("content") == []
    assert empty_encoder.passage_calls == []
    assert empty_encoder.query_calls == []


def test_real_searchable_text_skips_synthetic_candidates_and_keeps_formula_content():
    chunks = [
        {"text": "[Unresolved formula warning]", "blocks": [{"kind": "warning", "text": "synthetic"}], "source_order": 1},
        {"text": " \n", "source_order": 2},
        {"text": "rendered formula context", "blocks": [{"kind": "text", "text": "Rule"}, {"kind": "formula_group"}],
         "formula_groups": [{"original_text": "a = b", "latex": "a=b"}],
         "formulas": [{"original_text": "c = d", "latex": "c=d"}], "source_order": 3, "chunk_id": "chunk-3"},
    ]
    encoder = Encoder([[1, 0]], [1, 0])
    results = searcher(chunks, encoder).search("rule")
    assert encoder.passage_calls == [["Rule a = b a=b c = d c=d"]]
    assert len(results) == 1
    assert results[0]["source_order"] == 3
    assert results[0]["chunk_id"] == "chunk-3"
    assert results[0]["excerpt"] == "rendered formula context"


def test_only_synthetic_or_blank_corpus_does_not_encode():
    encoder = Encoder([], [])
    chunks = [{"text": "warning", "blocks": [{"kind": "warning"}]}, {"text": ""}]
    assert searcher(chunks, encoder).search("warning") == []
    assert encoder.passage_calls == []
    assert encoder.query_calls == []


@pytest.mark.parametrize("vectors", [
    [1, 2], [[1, 2], [3, 4]], [[1], [2]], [[]], [[0, 0]],
    [[float("nan"), 1]], [[float("inf"), 1]], [[[1, 2]]], [["invalid", 0]],
])
def test_invalid_passage_embeddings_fail_clearly(vectors):
    with pytest.raises(ValueError, match="passage embeddings"):
        searcher([{"text": "content"}], Encoder(vectors, [1, 0]))


@pytest.mark.parametrize("vector", [
    [], [1], [1, 2, 3], [[1, 0]], [0, 0], [float("nan"), 1], [float("inf"), 0], ["invalid", 0],
])
def test_invalid_query_embeddings_fail_clearly(vector):
    with pytest.raises(ValueError, match="query embedding"):
        searcher([{"text": "content"}], Encoder([[1, 0]], vector)).search("query")


def test_metadata_is_preserved_and_nested_mutation_cannot_change_source_or_future_results():
    chunk = {
        "chunk_id": "chunk-7", "source_order": 7, "text": "source passage", "file_name": "source.pdf",
        "page_number": 4, "total_pages": 9, "source_sha256": "fixed-source-hash", "char_count": 14,
        "answer_eligible": True, "detection_status": "native_heuristic_incomplete",
        "math_status": "unresolved", "review_reason": "inspect source", "unresolved_reason": "glyph",
        "formulas": [{"id": "f1", "answer_eligible": False, "bbox": [1, 2, 3, 4], "sign_consistency": {"status": "unknown"}}],
        "formula_groups": [{"id": "g1", "formula_ids": ["f1"], "answer_eligible": False}],
        "source_context": {"bbox": [0, 0, 5, 5], "text": "context", "note": "source only"},
        "custom_provenance": {"pages": [4]},
    }
    original = deepcopy(chunk)
    index = searcher([chunk], Encoder([[1, 0]], [1, 0]))
    first = index.search("query")[0]
    expected = deepcopy(original)
    expected.update(rank=1, score=1.0, excerpt="source passage", answer_eligible=False)
    assert first == expected
    first["formulas"][0]["bbox"][0] = 99
    first["formulas"][0]["sign_consistency"]["status"] = "changed"
    first["formula_groups"][0]["formula_ids"].append("f2")
    first["source_context"]["bbox"].clear()
    first["custom_provenance"]["pages"].clear()
    assert chunk == original
    assert index.search("query")[0] == expected
    chunk["formulas"].clear()
    assert index.search("query")[0] == expected


def test_missing_identity_falls_back_to_original_input_position_after_skips():
    results = searcher([{"text": ""}, {"text": "real"}], Encoder([[1, 0]], [1, 0])).search("query")
    assert results[0]["source_order"] == 2
    assert results[0]["chunk_id"] == "chunk-2"
