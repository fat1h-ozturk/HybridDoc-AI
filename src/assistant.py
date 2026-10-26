"""Small shared operations for the user-facing local PDF assistant."""
from src.answers import (AnswerError, build_evidence, confirm_source_passage,
                         math_evidence_issue)


def reviewed_evidence(results: list, question: str, selected_ids: list) -> list:
    """Called only after the user approves the displayed, selected passages."""
    sources, _ = build_evidence(results)
    by_id = {item['id']: item for item in sources}
    if not selected_ids or any(sid not in by_id for sid in selected_ids):
        raise AnswerError('En az bir geçerli kaynak pasajı seçin.')
    selected = [item for item in sources if item['id'] in selected_ids]
    for item in selected:
        if issue := math_evidence_issue(item):
            raise AnswerError(issue)
        item['user_confirmation'] = confirm_source_passage(selected, item['id'], question)
    return selected


def answer_export(answer: dict, evidence: list, question: str, file_name: str) -> str:
    sources = {item['id']: item for item in evidence}
    lines = [f'# {file_name}', f'\nSoru: {question}', '\n' + answer['answer'], '\n## Kaynaklar']
    for citation in answer['citations']:
        item = sources[citation['source_id']]
        lines.extend([f"\n### Sayfa {item['page']} — {citation['source_id']}", citation['quote']])
    lines.append('\nAlıntılar kaynak metinle eşleştirilmiştir; cevabın doğruluğunu kaynakla karşılaştırın.')
    return '\n'.join(lines) + '\n'
