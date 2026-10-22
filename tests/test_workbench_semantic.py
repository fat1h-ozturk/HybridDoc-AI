"""Optional E5 integration: real ranking/geometry with a synthetic encoder, no download."""
from copy import deepcopy
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from src import workbench
from src.embeddings import local_e5
from src.retrieval.search_pdf import format_search_results
from tests.test_workbench import pdf_bytes


@pytest.fixture
def encoders(monkeypatch):
    instances = []

    class Encoder:
        def __init__(self):
            self.passages = []
            self.questions = []
            instances.append(self)

        def encode_passages(self, passages):
            self.passages.append(list(passages))
            return [[0, 1] if 'Source passages' in text else [1, 0] for text in passages]

        def encode_query(self, question):
            self.questions.append(question)
            return [0, 1]

    monkeypatch.setattr(local_e5, 'LocalE5Encoder', Encoder)
    return instances


def test_dense_workbench_reuses_index_and_preserves_native_sources(encoders):
    data = pdf_bytes('Privacy: local only.', 'Source passages are exact quotes.')
    document = workbench.open_upload('sources.pdf', data)
    assert document.search('anlamsal sorgu') == []
    assert not encoders
    first = document.search('anlamsal sorgu', engine='dense')
    assert [r['page_number'] for r in first] == [2, 1]
    assert first[0]['score'] == 1.0
    assert first[1]['score'] == 0.0  # Dense neighbors need not be relevant evidence.
    assert first[0]['excerpt'] == first[0]['source_context']['text'] == 'Source passages are exact quotes.'
    assert all(r['source_sha256'] == hashlib.sha256(data).hexdigest() for r in first)
    assert all(r['answer_eligible'] is False for r in first)
    assert document.source_crop(first[0]).startswith(b'\x89PNG')
    first[0]['source_context']['spans'][0]['text'] = 'poisoned'
    repeated = document.search('anlamsal sorgu', engine='dense')
    assert repeated[0]['source_context']['spans'][0]['text'] != 'poisoned'
    assert len(encoders) == len(encoders[0].passages) == 1
    assert encoders[0].questions == ['anlamsal sorgu'] * 2
    assert document.search('Privacy')[0]['page_number'] == 1


def test_dense_documents_with_same_name_have_separate_indexes(encoders):
    first = workbench.open_upload('same.pdf', pdf_bytes('Reference: original'))
    second = workbench.open_upload('same.pdf', pdf_bytes('Reference: replacement'))
    one = first.search('query', engine='dense')
    two = second.search('query', engine='dense')
    assert len(encoders) == 2
    assert one[0]['source_context']['field_relation']['value'] == 'original'
    assert two[0]['source_context']['field_relation']['value'] == 'replacement'
    assert one[0]['source_sha256'] != two[0]['source_sha256']


def test_dense_formula_warnings_and_nested_sources_survive(encoders):
    document = workbench.open_upload('formula.pdf', pdf_bytes('Formula: x = y - 2'))
    expected = deepcopy(document.search('formula', engine='dense'))
    formulas = deepcopy(document.formula_pages)
    assert expected[0]['formulas'] and expected[0]['review_reason']
    changed = document.search('formula', engine='dense')
    changed[0]['formulas'][0]['original_text'] = 'poisoned'
    assert document.search('formula', engine='dense') == expected
    assert document.formula_pages == formulas


@pytest.mark.parametrize('error', [ImportError, OSError, RuntimeError, ValueError])
def test_failed_model_preparation_is_actionable_and_bm25_still_works(monkeypatch, error):
    def fail():
        raise error('internal/private/path')
    monkeypatch.setattr(local_e5, 'LocalE5Encoder', fail)
    document = workbench.open_upload('sources.pdf', pdf_bytes('Native source text.'))
    with pytest.raises(RuntimeError, match='BM25 seçin') as exc:
        document.search('source', engine='dense')
    assert 'internal/private/path' not in str(exc.value)
    assert document._dense_searcher is None
    assert document.search('source')


def test_invalid_search_does_not_prepare_model(encoders):
    document = workbench.open_upload('sources.pdf', pdf_bytes('Source text.'))
    for query, engine in [('??', 'dense'), ('source', 'unsupported')]:
        with pytest.raises(ValueError):
            document.search(query, engine=engine)
    assert not encoders


def test_default_workbench_does_not_import_optional_runtime():
    result = subprocess.run([sys.executable, '-c',
        "from src.workbench import open_upload; from pathlib import Path; "
        "doc = open_upload('demo.pdf', Path('sample_docs/workbench_demo.pdf').read_bytes()); "
        "assert doc.search('source passages'); import sys; "
        "assert not {'torch', 'sentence_transformers', 'huggingface_hub', "
        "'src.retrieval.semantic_search', 'src.embeddings.local_e5'} & sys.modules.keys()"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_dense_export_describes_similarity_and_evidence_limits(encoders):
    document = workbench.open_upload('sources.pdf', pdf_bytes('Source passages.'))
    results = document.search('query', engine='dense')
    export = format_search_results(results, 'query', 'sources.pdf', engine='dense')
    assert 'E5 cosine similarity' in export and 'even for unrelated questions' in export
    assert 'BM25' not in export and 'Answer Eligible: False' in export
    empty = format_search_results([], 'query', 'sources.pdf', engine='dense')
    assert 'no searchable native source chunks' in empty and 'lexical' not in empty


def test_ui_dense_search_and_method_change_clear_review_state(encoders):
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'apps/workbench.py').run()
    app.radio[0].set_value('Demo PDF').run()
    app.text_input(key='question').set_value('source passages')
    app.button(key='search').click().run()
    assert not encoders
    app.session_state['generated_answer'] = {'answer': 'stale'}
    app.session_state['source_confirmations'] = {'stale': True}
    app.session_state['cloud_consent'] = True
    app.selectbox(key='search_engine').select('dense').run()
    assert not app.exception
    for key in ('results', 'generated_answer', 'source_confirmations', 'result_text'):
        assert key not in app.session_state
    assert not app.session_state['cloud_consent']
    assert not encoders  # Selecting E5 alone neither loads nor downloads a model.
    app.button(key='search').click().run()
    assert not app.exception
    assert app.session_state['result_engine'] == 'dense'
    assert app.session_state['results'][0]['page_number'] == 2
    assert 'E5 cosine similarity' in app.session_state['result_text']
    assert any('E5 kosinüs benzerliği' in t.value for t in app.text)
    assert any('Yerel E5 anlamsal arama' in m.value for m in app.markdown)
    app.selectbox(key='search_engine').select('bm25').run()
    assert 'results' not in app.session_state
    app.button(key='search').click().run()
    assert not app.exception and app.session_state['result_engine'] == 'bm25'
    assert len(encoders) == 1


def test_ui_missing_cache_has_setup_instructions_and_no_stale_sources(monkeypatch, tmp_path):
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(local_e5, 'DEFAULT_CACHE_DIR', tmp_path)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'apps/workbench.py').run()
    app.radio[0].set_value('Demo PDF').run()
    app.text_input(key='question').set_value('source passages')
    app.button(key='search').click().run()
    app.selectbox(key='search_engine').select('dense').run()
    app.button(key='search').click().run()
    assert not app.exception and app.error
    assert 'results' not in app.session_state and 'result_text' not in app.session_state
    assert any('BM25 seçin' in e.value for e in app.error)
    assert any('requirements-semantic.txt' in c.value and '--download' in c.value for c in app.code)
    assert list(tmp_path.iterdir()) == []
    app.selectbox(key='search_engine').select('bm25').run()
    app.button(key='search').click().run()
    assert not app.exception and app.session_state['results']
