"""Cloud setup uses fake sentinels and HTTPX only; never live credentials/quota."""
import json
import sys

import httpx
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from src import answers
from tests.test_answers import confirmed_evidence, response_for
from tests.test_workbench_ui import APP, confirm_first_passage


@pytest.fixture(autouse=True)
def restore_test_main_module():
    # AppTest replaces __main__; later multiprocessing spawn must import pytest, not the UI.
    original = sys.modules['__main__']
    yield
    sys.modules['__main__'] = original


@pytest.mark.parametrize('provider,model,header', [
    ('Groq API', 'openai/gpt-oss-20b', 'authorization'),
    ('Gemini API', 'gemini-3.5-flash-lite', 'x-goog-api-key'),
])
def test_ui_key_overrides_env_with_exact_preview(provider, model, header, monkeypatch):
    monkeypatch.setenv('GEMINI_API_KEY', 'fake-env-gemini')
    monkeypatch.setenv('GROQ_API_KEY', 'fake-env-groq')
    monkeypatch.delenv('HYBRIDDOC_GEMINI_MODELS', raising=False)
    evidence = confirmed_evidence()
    calls = []
    def handle(request):
        calls.append(request)
        assert request.headers[header] == ('Bearer ' if provider == 'Groq API' else '') + 'fake-ui-sentinel'
        assert 'fake-' not in str(request.url) + request.content.decode()
        body = json.loads(request.content)
        result = json.dumps(response_for(evidence))
        if provider == 'Groq API':
            assert str(request.url) == 'https://api.groq.com/openai/v1/chat/completions'
            assert body['messages'] == [{'role': 'system', 'content': answers.SYSTEM_PROMPT},
                                        {'role': 'user', 'content': answers.request_preview('capital?', evidence)}]
            schema = body['response_format']['json_schema']
            assert schema['strict'] is True
            assert schema['schema']['additionalProperties'] is False
            assert schema['schema']['required'] == ['status', 'answer', 'citations']
            assert body['stream'] is False and body['max_completion_tokens'] == 1500
            assert 'tools' not in body
            return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': result}}]})
        assert str(request.url) == 'https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent'
        assert body['contents'][0]['parts'][0]['text'] == answers.request_preview('capital?', evidence)
        return httpx.Response(200, json={'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': result}]}}]})
    assert answers.generate_answer(provider, model, 'capital?', evidence, consent=True,
                                   api_key='fake-ui-sentinel', transport=httpx.MockTransport(handle))['status'] == 'answered'
    assert len(calls) == 1


@pytest.mark.parametrize('mutation', ['consent', 'key', 'header', 'model', 'empty', 'math', 'unconfirmed'])
def test_groq_guards_before_network(mutation, monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'fake-env')
    evidence = confirmed_evidence()
    key, consent, model = 'fake-key', True, 'openai/gpt-oss-20b'
    if mutation == 'consent': consent = False
    if mutation == 'key': key = ''  # Explicit empty disables env fallback.
    if mutation == 'header': key = 'fake\r\nAuthorization: injected'
    if mutation == 'model': model = 'unsupported/model'
    if mutation == 'empty': evidence = []
    if mutation == 'math': evidence[0]['text'] = 'x + 1 = 2'
    if mutation == 'unconfirmed': evidence[0].pop('user_confirmation')
    with pytest.raises(answers.AnswerError):
        answers.generate_answer('Groq API', model, 'capital?', evidence, consent=consent, api_key=key,
                                transport=httpx.MockTransport(lambda r: pytest.fail('unauthorized HTTP')))


@pytest.mark.parametrize('kind', [401, 429, 404, 400, 'timeout', 'refusal', 'length', 'bad-json', 'unknown', 'quote'])
def test_groq_safe_errors_and_citation_validation(kind):
    evidence = confirmed_evidence()
    def handle(request):
        if isinstance(kind, int): return httpx.Response(kind, text='fake-sentinel raw-private')
        if kind == 'timeout': raise httpx.ReadTimeout('fake-sentinel raw-private', request=request)
        result = response_for(evidence)
        if kind == 'unknown': result['citations'][0]['source_id'] = 'unknown'
        if kind == 'quote': result['citations'][0]['quote'] = 'not exact'
        message = {'role': 'assistant', 'content': json.dumps(result)}
        if kind == 'refusal': message['refusal'] = 'fake-sentinel raw-private'
        if kind == 'bad-json': message['content'] = '{bad'
        return httpx.Response(200, json={'choices': [{'finish_reason': 'length' if kind == 'length' else 'stop', 'message': message}]})
    with pytest.raises(answers.AnswerError) as error:
        answers.generate_answer('Groq API', 'openai/gpt-oss-20b', 'capital?', evidence, consent=True,
                                api_key='fake-sentinel', transport=httpx.MockTransport(handle))
    assert 'fake-sentinel' not in str(error.value) and 'raw-private' not in str(error.value)


def setup_app():
    app = AppTest.from_file(str(APP)).run()
    app.radio[0].set_value('Demo PDF').run()
    app.text_input(key='question').set_value('source passages')
    app.button(key='search').click().run()
    app.checkbox(key='generation_enabled').check().run()
    return app


def test_masked_session_keys_switch_clear_consent_and_no_implicit_http(monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    monkeypatch.delenv('HYBRIDDOC_GEMINI_MODELS', raising=False)
    calls = []
    def handle(request):
        calls.append(request)
        sent = json.loads(json.loads(request.content)['messages'][1]['content'])
        source = sent['sources'][0]
        result = dict(status='answered', answer='<script>fake answer</script>',
                      citations=[{'source_id': source['id'], 'quote': source['text']}])
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': json.dumps(result)}}]})
    client = httpx.Client
    monkeypatch.setattr(answers.httpx, 'Client', lambda **kw: client(**{**kw, 'transport': httpx.MockTransport(handle)}))
    app = setup_app()
    assert app.selectbox(key='answer_provider').value == 'Groq API'
    field = app.text_input(key='provider_api_key')
    assert field.proto.type == field.proto.PASSWORD
    field.set_value('fake-ui-sentinel').run()
    confirm_first_passage(app)
    app.checkbox(key='cloud_consent').check().run()
    assert not calls and not app.button(key='generate_answer').disabled
    assert not app.exception
    app.button(key='generate_answer').click().run()
    assert len(calls) == 1 and 'generated_answer' in app.session_state
    assert any(t.value == '<script>fake answer</script>' for t in app.text)
    for elements in (app.text, app.caption, app.markdown, app.info, app.error):
        assert all('fake-ui-sentinel' not in item.value for item in elements)
    assert 'fake-ui-sentinel' not in app.session_state['result_text']
    app.button(key='report').click().run()
    assert 'fake-ui-sentinel' not in app.session_state['report_html']
    app.run()
    assert len(calls) == 1
    app.text_input(key='provider_api_key').set_value('fake-replacement').run()
    assert 'generated_answer' not in app.session_state
    assert not app.checkbox(key='cloud_consent').value
    app.checkbox(key='cloud_consent').check().run()
    app.selectbox(key='groq_model').select('openai/gpt-oss-120b').run()
    assert not app.checkbox(key='cloud_consent').value
    app.button(key='clear_api_key').click().run()
    assert app.text_input(key='provider_api_key').value == ''
    assert app.button(key='generate_answer').disabled
    app.text_input(key='provider_api_key').set_value('fake-groq-only').run()
    app.checkbox(key='cloud_consent').check().run()
    app.selectbox(key='answer_provider').select('Gemini API').run()
    assert app.text_input(key='provider_api_key').value == ''
    assert not app.checkbox(key='cloud_consent').value
    assert any('Google' in c.label for c in app.checkbox)
    other = setup_app()
    assert other.text_input(key='provider_api_key').value == ''
    assert not calls[1:]
    app.button(key='clear').click().run()
    assert 'provider_api_key' not in app.session_state


def test_env_key_fallback_is_never_echoed_and_clear_disables_it(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'fake-env-sentinel')
    app = setup_app()
    assert app.text_input(key='provider_api_key').value == ''
    confirm_first_passage(app)
    app.checkbox(key='cloud_consent').check().run()
    assert not app.button(key='generate_answer').disabled
    assert all('fake-env-sentinel' not in x.value for x in app.caption)
    app.button(key='clear_api_key').click().run()
    assert app.button(key='generate_answer').disabled
    assert not app.checkbox(key='use_env_key').value


@pytest.mark.parametrize('catalog', ['', 'bad/path?fake-sentinel', ','.join('gemini-m' + str(i) for i in range(21))])
def test_bad_gemini_catalog_disables_gui_without_request(catalog, monkeypatch):
    monkeypatch.setenv('HYBRIDDOC_GEMINI_MODELS', catalog)
    monkeypatch.setattr(answers.httpx, 'Client', lambda **kw: pytest.fail('catalog display must be offline'))
    app = setup_app()
    app.selectbox(key='answer_provider').select('Gemini API').run()
    app.text_input(key='provider_api_key').set_value('fake-ui-key').run()
    assert not app.exception
    assert not [s for s in app.selectbox if s.key == 'gemini_model']
    assert app.button(key='generate_answer').disabled
    assert all('fake-sentinel' not in x.value for x in app.error)


def test_gemini_gui_key_without_shell_catalog_sends_only_on_click(monkeypatch, caplog):
    monkeypatch.delenv('HYBRIDDOC_GEMINI_MODELS', raising=False)
    monkeypatch.setenv('GEMINI_API_KEY', 'fake-env-gemini')
    calls = []
    def handle(request):
        calls.append(request)
        assert request.headers['x-goog-api-key'] == 'fake-typed-gemini'
        assert 'authorization' not in request.headers
        body = json.loads(request.content)
        assert body['systemInstruction']['parts'][0]['text'] == answers.SYSTEM_PROMPT
        return httpx.Response(200, json={'candidates': [{'finishReason': 'STOP', 'content': {'parts': [
            {'text': json.dumps(dict(status='abstained', answer='SİMÜLASYON: kaynakta yok.', citations=[]))}]}}]})
    client = httpx.Client
    monkeypatch.setattr(answers.httpx, 'Client', lambda **kw: client(**{**kw, 'transport': httpx.MockTransport(handle)}))
    app = setup_app()
    app.selectbox(key='answer_provider').select('Gemini API').run()
    assert app.text_input(key='provider_api_key').proto.type == 1
    assert app.text_input(key='provider_api_key').value == ''
    app.text_input(key='provider_api_key').set_value('fake-typed-gemini').run()
    confirm_first_passage(app)
    app.checkbox(key='cloud_consent').check().run()
    preview = next(t.value for t in app.text if '"question": "source passages"' in t.value)
    assert not calls
    app.button(key='generate_answer').click().run()
    assert not app.exception and len(calls) == 1
    assert json.loads(calls[0].content)['contents'][0]['parts'][0]['text'] == preview
    assert app.session_state['generated_answer']['status'] == 'abstained'
    app.text_input(key='provider_api_key').set_value('fake-new-key').run()
    assert 'generated_answer' not in app.session_state
    assert not app.checkbox(key='cloud_consent').value
    assert answers.os.environ['GEMINI_API_KEY'] == 'fake-env-gemini'
    assert 'fake-typed-gemini' not in caplog.text
    app.radio[0].set_value('PDF yükle').run()
    app.radio[0].set_value('Demo PDF').run()
    app.text_input(key='question').set_value('source passages')
    app.button(key='search').click().run()
    app.checkbox(key='generation_enabled').check().run()
    assert not app.checkbox(key='cloud_consent').value
    assert len(calls) == 1


@pytest.mark.parametrize('provider,env_name,header', [
    ('Groq API', 'GROQ_API_KEY', 'authorization'),
    ('Gemini API', 'GEMINI_API_KEY', 'x-goog-api-key'),
])
def test_env_fallback_stays_with_selected_provider(provider, env_name, header, monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'fake-env-groq')
    monkeypatch.setenv('GEMINI_API_KEY', 'fake-env-gemini')
    expected = 'fake-env-groq' if provider == 'Groq API' else 'fake-env-gemini'
    def handle(request):
        assert request.headers[header] == ('Bearer ' if provider == 'Groq API' else '') + expected
        assert ('x-goog-api-key' not in request.headers) if provider == 'Groq API' else ('authorization' not in request.headers)
        return httpx.Response(429, text='fake-private')
    with pytest.raises(answers.AnswerError, match='kota'):
        answers.generate_answer(provider, 'openai/gpt-oss-20b' if provider == 'Groq API' else 'gemini-3.5-flash-lite',
                                'capital?', confirmed_evidence(), consent=True,
                                transport=httpx.MockTransport(handle))


def test_groq_response_limit_and_no_redirect(monkeypatch):
    calls = []
    def handle(request):
        calls.append(request)
        return httpx.Response(200, content=b'x' * 65537)
    with pytest.raises(answers.AnswerError, match='boyut'):
        answers.generate_answer('Groq API', 'openai/gpt-oss-20b', 'capital?', confirmed_evidence(),
                                consent=True, api_key='fake-key', transport=httpx.MockTransport(handle))
    assert len(calls) == 1
    calls.clear()
    def redirect(request):
        calls.append(request)
        return httpx.Response(302, headers={'Location': 'https://untrusted.invalid/'})
    with pytest.raises(answers.AnswerError):
        answers.generate_answer('Groq API', 'openai/gpt-oss-20b', 'capital?', confirmed_evidence(),
                                consent=True, api_key='fake-key', transport=httpx.MockTransport(redirect))
    assert len(calls) == 1


def test_resets_are_sent_to_browser_widgets_not_only_backend_state(monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    app = setup_app()
    app.text_input(key='provider_api_key').set_value('fake-first').run()
    app.checkbox(key='cloud_consent').check().run()
    app.text_input(key='provider_api_key').set_value('fake-second').run()
    # An explicit widget update is needed to clear an already checked browser checkbox.
    consent = app.checkbox(key='cloud_consent').proto
    assert consent.set_value and consent.value is False
    app.selectbox(key='answer_provider').select('Gemini API').run()
    key = app.text_input(key='provider_api_key').proto
    assert key.set_value and key.value == ''
