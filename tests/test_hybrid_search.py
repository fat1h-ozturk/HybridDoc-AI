"""Hybrid search must retain lexical and semantic candidates with stable source identity."""
from copy import deepcopy
import pytest

from src.workbench import open_upload
from tests.test_workbench import pdf_bytes


def test_fusion_combines_ranks_not_incompatible_score_scales():
    from src.retrieval.hybrid_search import fuse_results
    a = {'chunk_id': 'a', 'source_order': 1, 'score': 99999, 'rank': 1, 'formulas': [{'answer_eligible': False}]}
    b = {'chunk_id': 'b', 'source_order': 2, 'score': .3, 'rank': 2}
    c = {'chunk_id': 'c', 'source_order': 3, 'score': .9, 'rank': 1}
    original = deepcopy(a)
    results = fuse_results([a, b], [c, b])
    assert [r['chunk_id'] for r in results] == ['b', 'a', 'c']
    assert results[0]['score'] == pytest.approx(2/62)
    assert results[1]['score'] == pytest.approx(1/61)
    assert len(results) == 3
    results[1]['formulas'][0]['answer_eligible'] = True
    assert a == original


def test_hybrid_workbench_preserves_both_retrievers_and_pdf_geometry(monkeypatch):
    from src.embeddings import local_e5
    class Encoder:
        def encode_passages(self, passages):
            return [[0, 1] if 'Meaning' in p else [1, 0] for p in passages]
        def encode_query(self, question):
            return [0, 1]
    monkeypatch.setattr(local_e5, 'LocalE5Encoder', Encoder)
    doc = open_upload('sources.pdf', pdf_bytes('Keyword: nebula', 'Meaning of a distant cloud.'))
    results = doc.search('nebula', engine='hybrid')
    assert {r['page_number'] for r in results} == {1, 2}
    assert all(r['source_context']['text'] and r['answer_eligible'] is False for r in results)
    assert doc.source_crop(results[0]).startswith(b'\x89PNG')
    assert doc.search('nebula')[0]['page_number'] == 1
