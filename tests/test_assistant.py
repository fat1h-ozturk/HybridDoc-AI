"""The assistant must show real sources, require review, and discard stale answers."""
from pathlib import Path
import json

import httpx
import pytest

from src import answers
from tests.test_workbench import pdf_bytes
from src.workbench import open_upload

ROOT = Path(__file__).resolve().parents[1]


def test_review_is_bound_to_question_and_does_not_upgrade_math():
    from src.assistant import reviewed_evidence
    doc = open_upload('source.pdf', pdf_bytes('Files remain on this computer.'))
    results = doc.search('Files')
    evidence, _ = answers.build_evidence(results)
    reviewed = reviewed_evidence(results, 'Where do files stay?', [evidence[0]['id']])
    assert answers.evidence_issue(reviewed, question='Where do files stay?') is None
    assert answers.evidence_issue(reviewed, question='Another question')
    assert reviewed[0]['user_confirmation']['kind'] == 'passage'
    assert reviewed[0]['answer_eligible'] is False
    with pytest.raises(answers.AnswerError):
        reviewed_evidence(results, 'question', ['invented-id'])
    formula = open_upload('math.pdf', pdf_bytes('Formula: x = y - 2')).search('formula')
    sources, _ = answers.build_evidence(formula)
    with pytest.raises(answers.AnswerError):
        reviewed_evidence(formula, 'formula', [sources[0]['id']])


def test_assistant_reviews_sources_then_shows_answer_and_clears_on_query_change(monkeypatch):
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    original_client = httpx.Client
    def handle(request):
        if request.url.path == '/api/tags':
            return httpx.Response(200, json={'models': [{'name': 'local-test'}]})
        if request.url.path == '/api/show':
            return httpx.Response(200, json={'model_info': {'test.context_length': 32768}})
        body = json.loads(request.content)
        evidence = json.loads(body['messages'][1]['content'])['sources']
        assert answers.evidence_issue(evidence, question='source passages') is None
        raw = {'status': 'answered', 'answer': 'Pasajlar belgeden tam alıntılardır.',
               'citations': [{'source_id': evidence[0]['id'], 'quote': evidence[0]['text']}]}
        return httpx.Response(200, json={'done': True, 'done_reason': 'stop',
                                       'message': {'content': json.dumps(raw)}})
    monkeypatch.setattr(answers.httpx, 'Client', lambda **kw: original_client(**{**kw, 'transport': httpx.MockTransport(handle)}))
    app = AppTest.from_file(str(ROOT/'apps/assistant.py')).run()
    assert not app.exception
    app.selectbox(key='assistant_engine').select('bm25').run()
    app.text_input(key='assistant_question').set_value('source passages')
    app.button(key='assistant_search').click().run()
    assert not app.exception
    assert 'assistant_answer' not in app.session_state
    assert any('Source passages are exact quotes' in t.value for t in app.text)
    assert not app.button(key='assistant_generate').disabled
    app.button(key='assistant_generate').click().run()
    assert not app.exception
    assert app.session_state['assistant_answer']['status'] == 'answered'
    assert any('Pasajlar belgeden tam alıntılardır.' in t.value for t in app.text)
    assert app.session_state['assistant_export'].count('Sayfa 2') >= 1
    app.text_input(key='assistant_question').set_value('different question').run()
    assert 'assistant_answer' not in app.session_state
    assert 'assistant_results' not in app.session_state
    app.button(key='assistant_clear').click().run()
    assert 'assistant_answer' not in app.session_state


@pytest.mark.parametrize('thinking, disable_thinking', [(None, True), ({'values': [False, True]}, True), ({'values': ['low', 'medium', 'high']}, False)])
def test_local_generation_requests_schema_and_has_time_for_cpu_inference(thinking, disable_thinking):
    item = {'id': 'S1', 'page': 1, 'text': 'Title: source text.', 'source_sha256': 'abc',
            'association': 'explicit_same_row', 'answer_eligible': False}
    def handle(request):
        if request.url.path == '/api/show':
            return httpx.Response(200, json={'model_info': {'test.context_length': 32768}, 'thinking': thinking})
        schema = json.loads(request.content)['format']
        citation = schema['properties']['citations']['items']['properties']
        assert citation['source_id']['enum'] == ['S1']
        assert citation['quote']['enum'] == ['Title: source text.']
        assert schema['additionalProperties'] is False
        if disable_thinking:
            assert json.loads(request.content)['think'] is False
        else:
            assert 'think' not in json.loads(request.content)
        assert request.extensions['timeout']['read'] == 180
        return httpx.Response(200, json={'done': True, 'done_reason': 'stop', 'message': {'content': json.dumps({
            'status': 'answered', 'answer': 'Kaynak metin.', 'citations': [{'source_id': 'S1', 'quote': 'Title: source text.'}]})}})
    result = answers.generate_answer('Ollama', 'local-test', 'What is the title?', [item], transport=httpx.MockTransport(handle))
    assert result['status'] == 'answered'
