"""Browser-only app: synthetic provider responses, never real API traffic."""
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx
from src import answers

LOG = Path(os.environ['HYBRIDDOC_BROWSER_REQUEST_LOG'])
if not hasattr(httpx, '_hybriddoc_browser_client'):
    httpx._hybriddoc_browser_client = httpx.Client
original_client = httpx._hybriddoc_browser_client


def handle(request):
    if request.url.host == '127.0.0.1' and request.url.path == '/api/tags':
        return httpx.Response(200, json={'models': [{'name': 'local-browser-test'}]})
    assert request.url.host in ('api.groq.com', 'generativelanguage.googleapis.com', 'api.openai.com')
    payload = json.loads(request.content)
    groq = request.url.host == 'api.groq.com'
    openai = request.url.host == 'api.openai.com'
    preview = (payload['messages'][1]['content'] if groq
               else payload['input'][1]['content'] if openai
               else payload['contents'][0]['parts'][0]['text'])
    sent = json.loads(preview)
    key = request.headers.get('authorization', request.headers.get('x-goog-api-key', ''))
    denied = 'fake-denied' in key
    # Credentials and source text never enter the request ledger.
    with LOG.open('a', encoding='utf-8') as log:
        log.write(json.dumps({'host': request.url.host, 'path': request.url.path,
                              'question': sent['question'], 'sources': len(sent['sources']),
                              'status': 401 if denied else 200}) + '\n')
    if denied:
        return httpx.Response(401, text='raw provider error: fake-denied sentinel')
    source = sent['sources'][0]
    answer = json.dumps({'status': 'answered',
                         'answer': 'SİMÜLASYON: Kaynak pasajları belgeden tam alıntılardır.',
                         'citations': [{'source_id': source['id'], 'quote': source['text']}]})
    if groq:
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
            'role': 'assistant', 'content': answer}}]})
    if openai:
        return httpx.Response(200, json={'status': 'completed', 'output': [{
            'type': 'message', 'role': 'assistant', 'status': 'completed',
            'content': [{'type': 'output_text', 'text': answer, 'annotations': []}]}]})
    return httpx.Response(200, json={'candidates': [{'finishReason': 'STOP', 'content': {
        'parts': [{'text': answer}]}}]})


answers.httpx.Client = lambda **kw: original_client(
    **{**kw, 'transport': httpx.MockTransport(handle)})
app = os.environ.get('HYBRIDDOC_BROWSER_APP', 'workbench')
assert app in ('workbench', 'assistant')
if app == 'assistant':
    import streamlit as st
    # Provider browser checks need no optional E5 model or model downloads in CI.
    st.session_state.setdefault('assistant_engine', 'bm25')
runpy.run_path(str(ROOT / 'apps' / (app + '.py')), run_name='__main__')
