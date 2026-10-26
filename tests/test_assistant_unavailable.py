"""Searching a PDF remains available when local generation is unavailable."""
from pathlib import Path
import pytest


def test_missing_local_service_does_not_block_source_inspection(monkeypatch):
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    from src import answers
    def unavailable():
        raise answers.AnswerError('Yerel servise erişilemiyor.')
    monkeypatch.setattr(answers, 'ollama_models', unavailable)
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'apps/assistant.py')).run()
    app.selectbox(key='assistant_engine').select('bm25').run()
    app.text_input(key='assistant_question').set_value('source passages')
    app.button(key='assistant_search').click().run()
    assert not app.exception and app.session_state['assistant_results']
    assert app.button(key='assistant_generate').disabled
    assert app.code and any('ollama pull' in c.value for c in app.code)


@pytest.mark.parametrize('remaining', [['other-model'], []])
def test_inventory_refresh_removes_answer_when_selected_model_disappears(monkeypatch, remaining):
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    from src import answers
    models = ['first-model', 'other-model']
    monkeypatch.setattr(answers, 'ollama_models', lambda: list(models))
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'apps/assistant.py')).run()
    app.selectbox(key='assistant_engine').select('bm25').run()
    app.text_input(key='assistant_question').set_value('source passages')
    app.button(key='assistant_search').click().run()
    app.session_state['assistant_answer'] = {'status': 'abstained', 'answer': 'Eski model cevabı', 'citations': []}
    app.session_state['assistant_export'] = 'Eski model cevabı'
    app.session_state['assistant_evidence'] = []
    app.run()
    assert any('Eski model cevabı' in t.value for t in app.text)
    models[:] = remaining
    app.button(key='assistant_refresh').click().run()
    assert not app.exception
    assert 'assistant_answer' not in app.session_state
    assert 'assistant_export' not in app.session_state
    assert not any('Eski model cevabı' in t.value for t in app.text)
