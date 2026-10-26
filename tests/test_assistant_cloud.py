"""Cloud UI contract, exercised with real PDF review and offline HTTP transport."""
import json
from pathlib import Path

import httpx
import pytest

from src import answers

ROOT = Path(__file__).resolve().parents[1]
QUESTION = 'source passages'
SECRET = 'offline-session-key'


@pytest.fixture
def cloud_app(monkeypatch):
    from streamlit.testing.v1 import AppTest
    requests = []
    original_client = httpx.Client

    def handle(request):
        if request.url.path == '/api/tags':
            return httpx.Response(200, json={'models': [{'name': 'local-test'}]})
        requests.append(request)
        body = json.loads(request.content)
        if 'contents' in body:
            preview = body['contents'][0]['parts'][0]['text']
        else:
            preview = body['input'][1]['content']
            if isinstance(preview, list):
                preview = preview[0]['text']
        sent = json.loads(preview)
        assert sent['question'] == QUESTION
        assert answers.evidence_issue(sent['sources'], question=QUESTION) is None
        output = json.dumps({'status': 'answered', 'answer': 'Pasajlar tam alıntılardır.',
                             'citations': [{'source_id': sent['sources'][0]['id'],
                                            'quote': sent['sources'][0]['text']}]})
        if 'contents' in body:
            return httpx.Response(200, json={'candidates': [{'finishReason': 'STOP', 'content': {
                'role': 'model', 'parts': [{'text': output}]}}]})
        return httpx.Response(200, json={'id': 'resp_offline', 'status': 'completed', 'output': [{
            'type': 'message', 'role': 'assistant', 'status': 'completed', 'content': [{
                'type': 'output_text', 'text': output, 'annotations': []}]}]})

    monkeypatch.setattr(answers.httpx, 'Client', lambda **kw: original_client(
        **{**kw, 'transport': httpx.MockTransport(handle)}))
    # Environment credentials are deliberately fake and must require separate opt-in.
    monkeypatch.setenv('GEMINI_API_KEY', 'offline-env-key')
    monkeypatch.setenv('OPENAI_API_KEY', 'offline-env-key')
    app = AppTest.from_file(str(ROOT/'apps/assistant.py')).run()
    assert not app.exception
    app.selectbox(key='assistant_engine').select('bm25').run()
    return app, requests


def select_cloud_sources(app, provider):
    app.selectbox(key='assistant_provider').select(provider).run()
    app.text_input(key='assistant_question').set_value(QUESTION)
    app.button(key='assistant_search').click().run()
    assert not app.exception
    assert app.session_state['assistant_results']


@pytest.mark.parametrize('provider', ['Gemini API', 'OpenAI API'])
def test_cloud_requires_masked_key_and_current_source_consent_before_dispatch(cloud_app, provider):
    app, requests = cloud_app
    assert app.selectbox(key='assistant_provider').value == 'Ollama'
    select_cloud_sources(app, provider)
    assert app.text_input(key='assistant_api_key').proto.type == 1
    assert app.checkbox(key='assistant_use_env').value is False
    assert app.button(key='assistant_generate').disabled
    assert not requests
    app.checkbox(key='assistant_consent').check().run()
    assert app.button(key='assistant_generate').disabled
    app.text_input(key='assistant_api_key').set_value(SECRET).run()
    assert not app.checkbox(key='assistant_consent').value
    assert app.button(key='assistant_generate').disabled
    assert not requests
    app.checkbox(key='assistant_consent').check().run()
    assert not app.button(key='assistant_generate').disabled
    assert not requests
    preview = next(c.value for c in app.code if '"sources"' in c.value)
    assert SECRET not in preview
    assert json.loads(preview)['question'] == QUESTION
    app.button(key='assistant_generate').click().run()
    assert not app.exception
    assert app.session_state['assistant_answer']['status'] == 'answered'
    assert 'Pasajlar tam alıntılardır.' in app.session_state['assistant_export']
    assert SECRET not in app.session_state['assistant_export']
    assert len(requests) == 1
    request = requests[0]
    assert SECRET not in str(request.url)
    assert SECRET not in request.content.decode()
    body = json.loads(request.content)
    sent_preview = (body['contents'][0]['parts'][0]['text'] if provider == 'Gemini API'
                    else body['input'][1]['content'])
    if isinstance(sent_preview, list):
        sent_preview = sent_preview[0]['text']
    assert preview == sent_preview


@pytest.mark.parametrize('change', ['question', 'model', 'key', 'provider', 'selected', 'source', 'search'])
def test_cloud_changes_invalidate_answer_and_consent(cloud_app, change):
    app, requests = cloud_app
    select_cloud_sources(app, 'Gemini API')
    app.text_input(key='assistant_api_key').set_value(SECRET).run()
    app.checkbox(key='assistant_consent').check().run()
    app.button(key='assistant_generate').click().run()
    assert 'assistant_answer' in app.session_state
    if change == 'question':
        app.text_input(key='assistant_question').set_value('another question').run()
    elif change == 'model':
        models = app.selectbox(key='assistant_gemini_model').options
        app.selectbox(key='assistant_gemini_model').select(models[-1]).run()
    elif change == 'key':
        app.text_input(key='assistant_api_key').set_value('replacement-key').run()
    elif change == 'provider':
        app.selectbox(key='assistant_provider').select('Ollama').run()
        assert app.session_state.get('assistant_api_key', '') == ''
        assert app.session_state.get('assistant_use_env', False) is False
    elif change == 'selected':
        app.multiselect(key='assistant_selected').set_value([]).run()
    elif change == 'source':
        app.radio(key='assistant_source').set_value('PDF yükle').run()
    else:
        app.button(key='assistant_search').click().run()
    assert not app.exception
    assert 'assistant_answer' not in app.session_state
    assert app.session_state.get('assistant_consent', False) is False
    assert len(requests) == 1


def test_clear_key_disables_environment_fallback_and_revokes_consent(cloud_app):
    app, requests = cloud_app
    select_cloud_sources(app, 'Gemini API')
    app.checkbox(key='assistant_use_env').check().run()
    app.checkbox(key='assistant_consent').check().run()
    assert not app.button(key='assistant_generate').disabled
    app.button(key='assistant_clear_key').click().run()
    assert app.text_input(key='assistant_api_key').value == ''
    assert app.checkbox(key='assistant_use_env').value is False
    assert app.checkbox(key='assistant_consent').value is False
    assert app.button(key='assistant_generate').disabled
    assert not requests


def test_switching_providers_resets_each_model_selector_to_its_own_default(cloud_app):
    app, requests = cloud_app
    assert app.selectbox(key='assistant_model').value == 'local-test'
    app.selectbox(key='assistant_provider').select('Gemini API').run()
    assert not app.exception
    assert app.selectbox(key='assistant_gemini_model').value == 'gemini-3.5-flash-lite'
    app.selectbox(key='assistant_gemini_model').select('gemini-4-argon').run()
    app.selectbox(key='assistant_provider').select('OpenAI API').run()
    assert not app.exception
    assert app.selectbox(key='assistant_openai_model').value == 'gpt-6-luna'
    app.selectbox(key='assistant_openai_model').select('gpt-6.1-sol').run()
    app.selectbox(key='assistant_provider').select('Gemini API').run()
    assert app.selectbox(key='assistant_gemini_model').value == 'gemini-3.5-flash-lite'
    app.selectbox(key='assistant_provider').select('OpenAI API').run()
    assert app.selectbox(key='assistant_openai_model').value == 'gpt-6-luna'
    app.selectbox(key='assistant_provider').select('Ollama').run()
    assert app.selectbox(key='assistant_model').value == 'local-test'
    assert not app.exception
    assert not requests
