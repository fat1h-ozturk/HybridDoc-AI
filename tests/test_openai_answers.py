"""GPT provider contract at HTTP boundary; never real keys or paid API calls."""
import json
from copy import deepcopy

import httpx
import pytest

from src import answers
from tests.test_answers import confirmed_evidence, response_for


def completed_response(evidence):
    return {'status': 'completed', 'error': None, 'incomplete_details': None,
            'output': [{'type': 'reasoning', 'id': 'test-reasoning', 'summary': []},
                       {'type': 'message', 'role': 'assistant', 'status': 'completed',
                        'content': [{'type': 'output_text', 'text': json.dumps(response_for(evidence)), 'annotations': []}]}]}


def test_openai_catalog_and_keys_stay_provider_specific(monkeypatch):
    monkeypatch.delenv('HYBRIDDOC_OPENAI_MODELS', raising=False)
    assert 'gpt-6.1-sol' in answers.openai_models()
    monkeypatch.setenv('HYBRIDDOC_OPENAI_MODELS', 'gpt-4o-mini,gpt-4o-mini,gpt-6.1-sol')
    assert answers.openai_models() == ['gpt-4o-mini', 'gpt-6.1-sol']
    monkeypatch.setenv('HYBRIDDOC_OPENAI_MODELS', 'https://other.example/key')
    with pytest.raises(answers.AnswerError):
        answers.openai_models()
    monkeypatch.setenv('OPENAI_API_KEY', 'fake-openai-env')
    monkeypatch.setenv('GEMINI_API_KEY', 'fake-gemini-env')
    assert answers.resolve_api_key('OpenAI API') == 'fake-openai-env'
    assert answers.resolve_api_key('OpenAI API', 'fake-ui-key') == 'fake-ui-key'
    with pytest.raises(answers.AnswerError):
        answers.resolve_api_key('OpenAI API', '')
    assert answers.resolve_api_key('Gemini API') == 'fake-gemini-env'


def test_openai_sends_exact_reviewed_preview_with_strict_schema_and_no_storage(monkeypatch):
    monkeypatch.delenv('HYBRIDDOC_OPENAI_MODELS', raising=False)
    evidence = confirmed_evidence()
    def handle(request):
        assert request.method == 'POST'
        assert str(request.url) == 'https://api.openai.com/v1/responses'
        assert request.headers['authorization'] == 'Bearer fake-ui-key'
        body = json.loads(request.content)
        assert body['input'] == [{'role': 'developer', 'content': answers.SYSTEM_PROMPT},
                                 {'role': 'user', 'content': answers.request_preview('capital?', evidence)}]
        assert body['store'] is False and body['stream'] is False
        assert not body.get('tools')
        assert body['text']['format']['type'] == 'json_schema'
        assert body['text']['format']['strict'] is True
        props = body['text']['format']['schema']['properties']['citations']['items']['properties']
        assert props['source_id']['enum'] == [evidence[0]['id']]
        assert props['quote']['enum'] == ['Ankara is the capital of Turkey.']
        assert 'fake-ui-key' not in request.content.decode() + str(request.url)
        return httpx.Response(200, json=completed_response(evidence))
    result = answers.generate_answer('OpenAI API', 'gpt-6.1-sol', 'capital?', evidence,
        consent=True, api_key='fake-ui-key', transport=httpx.MockTransport(handle))
    assert result['answer'] == 'Turkey has its capital in Ankara.'
    assert result['citations'][0]['quote'] == 'Ankara is the capital of Turkey.'


@pytest.mark.parametrize('change', ['no-consent', 'wrong-model', 'no-key', 'unconfirmed'])
def test_openai_refuses_before_network_when_configuration_or_evidence_is_invalid(change, monkeypatch):
    monkeypatch.delenv('HYBRIDDOC_OPENAI_MODELS', raising=False)
    evidence = confirmed_evidence()
    model, consent, key = 'gpt-6.1-sol', True, 'fake-ui-key'
    if change == 'no-consent': consent = False
    if change == 'wrong-model': model = 'gpt-invented-model'
    if change == 'no-key': key = ''
    if change == 'unconfirmed': evidence[0].pop('user_confirmation')
    with pytest.raises(answers.AnswerError):
        answers.generate_answer('OpenAI API', model, 'capital?', evidence, consent=consent, api_key=key,
            transport=httpx.MockTransport(lambda r: pytest.fail('Invalid request reached network')))


@pytest.mark.parametrize('change', ['incomplete', 'missing', 'refusal', 'tool-call', 'two-messages',
                                    'wrong-role', 'wrong-source', 'partial-quote', 'invalid-json'])
def test_openai_rejects_refused_incomplete_or_uncited_answers(change, monkeypatch):
    monkeypatch.delenv('HYBRIDDOC_OPENAI_MODELS', raising=False)
    evidence = confirmed_evidence()
    data = completed_response(evidence)
    message = data['output'][1]
    if change == 'incomplete': data['status'] = 'incomplete'
    elif change == 'missing': data['output'] = []
    elif change == 'refusal': message['content'] = [{'type': 'refusal', 'refusal': 'private raw refusal'}]
    elif change == 'tool-call': data['output'].append({'type': 'function_call', 'name': 'unexpected'})
    elif change == 'two-messages': data['output'].append(deepcopy(message))
    elif change == 'wrong-role': message['role'] = 'user'
    elif change == 'invalid-json': message['content'][0]['text'] = 'not json'
    else:
        answer = response_for(evidence)
        answer['citations'][0]['source_id' if change == 'wrong-source' else 'quote'] = 'invented' if change == 'wrong-source' else 'Ankara'
        message['content'][0]['text'] = json.dumps(answer)
    with pytest.raises(answers.AnswerError) as exc:
        answers.generate_answer('OpenAI API', 'gpt-6.1-sol', 'capital?', evidence, consent=True, api_key='fake-ui-key',
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json=data)))
    assert 'private raw refusal' not in str(exc.value)


def test_openai_authentication_error_does_not_expose_provider_body_or_key(monkeypatch):
    monkeypatch.delenv('HYBRIDDOC_OPENAI_MODELS', raising=False)
    with pytest.raises(answers.AnswerError) as exc:
        answers.generate_answer('OpenAI API', 'gpt-6.1-sol', 'capital?', confirmed_evidence(), consent=True, api_key='fake-sensitive',
            transport=httpx.MockTransport(lambda r: httpx.Response(401, text='private fake-sensitive')))
    assert 'erişimi reddedildi' in str(exc.value)
    assert 'fake-sensitive' not in str(exc.value) and 'private' not in str(exc.value)


def test_gemini_requests_full_source_quote_schema(monkeypatch):
    monkeypatch.delenv('HYBRIDDOC_GEMINI_MODELS', raising=False)
    evidence = confirmed_evidence()
    def handle(request):
        body = json.loads(request.content)
        schema = body['generationConfig']['responseJsonSchema']
        assert schema['properties']['citations']['items']['properties']['quote']['enum'] == [evidence[0]['text']]
        assert request.headers['x-goog-api-key'] == 'fake-gemini'
        return httpx.Response(200, json={'candidates': [{'finishReason': 'STOP', 'content': {
            'parts': [{'text': json.dumps(response_for(evidence))}]}}]})
    result = answers.generate_answer('Gemini API', 'gemini-3.8-flash', 'capital?', evidence,
                                    consent=True, api_key='fake-gemini', transport=httpx.MockTransport(handle))
    assert result['status'] == 'answered'


def test_advanced_workbench_openai_is_explicit_and_keeps_source_validation(monkeypatch):
    pytest.importorskip('streamlit')
    from tests.test_cloud_setup import setup_app
    from tests.test_workbench_ui import confirm_first_passage
    monkeypatch.setenv('OPENAI_API_KEY', 'fake-env-key')
    monkeypatch.delenv('HYBRIDDOC_OPENAI_MODELS', raising=False)
    requests = []
    client = httpx.Client
    def handle(request):
        requests.append(request)
        assert str(request.url) == 'https://api.openai.com/v1/responses'
        assert request.headers['authorization'] == 'Bearer fake-advanced-key'
        sent = json.loads(json.loads(request.content)['input'][1]['content'])
        assert sent['question'] == 'source passages'
        return httpx.Response(200, json=completed_response(sent['sources']))
    monkeypatch.setattr(answers.httpx, 'Client', lambda **kw: client(**{**kw, 'transport': httpx.MockTransport(handle)}))
    app = setup_app()
    app.selectbox(key='answer_provider').select('OpenAI API').run()
    assert not app.exception
    field = app.text_input(key='provider_api_key')
    assert field.proto.type == field.proto.PASSWORD
    field.set_value('fake-advanced-key').run()
    confirm_first_passage(app)
    assert not requests and app.button(key='generate_answer').disabled
    app.checkbox(key='cloud_consent').check().run()
    assert not requests and not app.button(key='generate_answer').disabled
    app.button(key='generate_answer').click().run()
    assert not app.exception and len(requests) == 1
    assert app.session_state['generated_answer']['status'] == 'answered'
