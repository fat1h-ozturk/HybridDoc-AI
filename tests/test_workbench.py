"""Workbench integration contracts: upload boundaries, source fidelity and cleanup."""
import hashlib
from copy import deepcopy
from pathlib import Path

import pymupdf
import pytest

from src import workbench


def pdf_bytes(*texts, encrypted=False):
    with pymupdf.open() as doc:
        for text in texts:
            page = doc.new_page()
            page.insert_textbox((40, 40, 550, 800), text)
        if encrypted:
            return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,
                              owner_pw="owner", user_pw="secret")
        return doc.tobytes()


@pytest.mark.parametrize("name,data", [
    ("notes.txt", b"%PDF-1.7"), ("../notes.pdf", b"%PDF-1.7"),
    ("a\\notes.pdf", b"%PDF-1.7"), ("bad\x00.pdf", b"%PDF-1.7"),
    ("empty.pdf", b""), ("fake.pdf", b"hello"),
    ("broken.pdf", b"%PDF-1.7\nnot a document"),
])
def test_invalid_upload_rejected_without_files(name, data, tmp_path, monkeypatch):
    monkeypatch.setattr(workbench.tempfile, "tempdir", str(tmp_path))
    with pytest.raises(ValueError):
        workbench.open_upload(name, data)
    assert list(tmp_path.iterdir()) == []


def test_upload_limits_and_encryption(tmp_path, monkeypatch):
    monkeypatch.setattr(workbench.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(workbench, "MAX_UPLOAD_BYTES", 100)
    with pytest.raises(ValueError, match="boyut"):
        workbench.open_upload("large.pdf", pdf_bytes("large"))
    monkeypatch.setattr(workbench, "MAX_UPLOAD_BYTES", 20 * 1024 * 1024)
    with pytest.raises(ValueError, match="ifre"):
        workbench.open_upload("locked.pdf", pdf_bytes("locked", encrypted=True))
    monkeypatch.setattr(workbench, "MAX_PAGES", 1)
    with pytest.raises(ValueError, match="sayfa"):
        workbench.open_upload("long.pdf", pdf_bytes("one", "two"))
    assert list(tmp_path.iterdir()) == []


def test_complete_source_keyword_page_and_private_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(workbench.tempfile, "tempdir", str(tmp_path))
    text = "Native source passages preserve the entire original text. " * 50
    data = pdf_bytes("Privacy: files stay on this computer.", text)
    original = tmp_path / "source.pdf"
    original.write_bytes(b"user-owned sentinel")
    document = workbench.open_upload("source.pdf", data)
    assert original.read_bytes() == b"user-owned sentinel"
    assert list(tmp_path.iterdir()) == [original]
    assert document.native_pages[1]["text"].endswith("original text.")
    results = document.search("source passages")
    assert results[0]["page_number"] == 2
    assert results[0]["file_name"] == "source.pdf"
    assert results[0]["source_sha256"] == hashlib.sha256(data).hexdigest()
    assert all(r["answer_eligible"] is False for r in results)
    assert document.search("quasar") == []
    with pytest.raises(ValueError, match="sözcük"):
        document.search("??")
    full = document.native_export()
    assert document.native_pages[1]["text"] in full
    assert "Page 2 of 2" in full
    assert full.encode("utf-8").decode("utf-8") == full
    assert len(document.native_chunks) > 2
    assert all(c["char_count"] <= 1000 for c in document.native_chunks)
    for chunk in document.native_chunks:
        assert chunk["text"] in document.chunks_export()
    other = workbench.open_upload("source.pdf", pdf_bytes("replacement nebula"))
    assert other.search("passages") == []
    assert document.search("passages")


def test_empty_native_pdf_is_honest():
    document = workbench.open_upload("scanned.pdf", pdf_bytes(""))
    assert document.search("anything") == []
    assert document.native_pages[0]["text"] == ""
    assert document.formula_pages[0]["unresolved_reason"]


def test_report_reuses_extraction_and_escapes_untrusted_text(tmp_path, monkeypatch):
    monkeypatch.setattr(workbench.tempfile, "tempdir", str(tmp_path))
    document = workbench.open_upload("<evil>.pdf", pdf_bytes("x = y - 2\n<script>alert('evil')</script>"))
    report = document.formula_report()
    assert "&lt;evil&gt;.pdf" in report
    assert "<script>" not in report
    assert "answer_eligible: false" in report
    assert "data:image/png;base64," in report
    assert list(tmp_path.iterdir()) == []


def test_extraction_failure_also_removes_temporary_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(workbench.tempfile, "tempdir", str(tmp_path))
    def fail(_):
        raise RuntimeError("native failure")
    monkeypatch.setattr(workbench, "load_pdf_formulas", fail)
    with pytest.raises(ValueError, match="okunamadı"):
        workbench.open_upload("valid.pdf", pdf_bytes("valid"))
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def preparation_calls(monkeypatch):
    searchers, pdfs = [], []
    original_init = workbench.BM25Searcher.__init__
    original_fields = workbench.explicit_fields

    def prepare_searcher(searcher, *args, **kwargs):
        searchers.append(searcher)
        original_init(searcher, *args, **kwargs)

    def prepare_fields(pdf):
        pdfs.append(pdf)
        return original_fields(pdf)

    monkeypatch.setattr(workbench.BM25Searcher, '__init__', prepare_searcher)
    monkeypatch.setattr(workbench, 'explicit_fields', prepare_fields)
    return searchers, pdfs


@pytest.mark.parametrize('direct_constructor', [False, True])
def test_repeated_search_prepares_once_and_preserves_sources(preparation_calls, direct_constructor):
    text = 'Source passages are exact quotes.'
    data = pdf_bytes(*([text] * 6))
    document = workbench.open_upload('sources.pdf', data)
    if direct_constructor:
        document = workbench.WorkbenchDocument(
            document.file_name, document.pdf_bytes, document.native_pages,
            document.native_chunks, document.formula_pages, document.search_chunks)
    searchers, pdfs = preparation_calls
    with pytest.raises(ValueError, match='sözcük'):
        document.search('??')
    assert not searchers and not pdfs

    first = document.search('source passages')
    # Each page retains its non-searchable native-detection warning before the prose chunk.
    assert [(r['rank'], r['source_order'], r['page_number'], r['score']) for r in first] == [
        (1, 2, 1, 0.9561), (2, 4, 2, 0.9561), (3, 6, 3, 0.9561),
        (4, 8, 4, 0.9561), (5, 10, 5, 0.9561)]
    for result in first:
        assert result['excerpt'] == result['source_context']['text'] == text
        assert result['file_name'] == 'sources.pdf'
        assert result['source_sha256'] == hashlib.sha256(data).hexdigest()
        assert result['answer_eligible'] is False
        context = result['source_context']
        assert context['association'] == 'not_inferred'
        with pymupdf.open(stream=data, filetype='pdf') as pdf:
            spans = pdf[result['page_number'] - 1].get_text('dict')['blocks'][0]['lines'][0]['spans']
            assert context['spans'] == [{'text': s['text'], 'bbox': list(s['bbox'])} for s in spans]
            assert all(pymupdf.Rect(context['bbox']).contains(pymupdf.Rect(s['bbox'])) for s in spans)
    crop = document.source_crop(first[0])
    assert pymupdf.Pixmap(crop).width > 0
    assert document.search('passages')
    assert document.search('quasar') == []
    repeated = document.search('source passages')
    assert repeated == first
    assert document.source_crop(repeated[0]) == crop
    assert len(searchers) == len(pdfs) == 1
    assert all(pdf.is_closed for pdf in pdfs)


def test_same_name_documents_keep_preparation_and_nested_fields_isolated(preparation_calls):
    first_data = pdf_bytes('Reference: original')
    second_data = pdf_bytes('Reference: replacement')
    first = workbench.open_upload('same.pdf', first_data)
    second = workbench.open_upload('same.pdf', second_data)
    expected = deepcopy(first.search('Reference'))
    other = second.search('Reference')
    assert expected[0]['source_context']['field_relation']['value'] == 'original'
    assert other[0]['source_context']['field_relation']['value'] == 'replacement'
    assert expected[0]['source_sha256'] == hashlib.sha256(first_data).hexdigest()
    assert other[0]['source_sha256'] == hashlib.sha256(second_data).hexdigest()
    assert second.search('original') == []
    assert first.search('replacement') == []

    changed = first.search('Reference')[0]['source_context']
    changed['bbox'][0] = -999
    changed['spans'][0]['text'] = 'poisoned context'
    changed['field_relation']['bbox'][0] = -999
    changed['field_relation']['spans'][0]['text'] = 'poisoned relation'
    assert first.search('Reference') == expected
    assert second.search('Reference') == other
    searchers, pdfs = preparation_calls
    assert len(searchers) == len(pdfs) == 2
    assert searchers[0] is not searchers[1]
    assert all(pdf.is_closed for pdf in pdfs)


@pytest.mark.parametrize('grouped', [False, True])
def test_nested_formula_result_mutation_cannot_change_document_or_later_search(grouped):
    if grouped:
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=500, height=400)
            page.insert_text((40, 60), 'Integration constant:')
            page.insert_text((420, 60), 'K =')
            page.insert_text((40, 76), '2')
            page.insert_text((46, 73), '-', fontsize=6)
            page.insert_text((51, 71), '2', fontsize=6)
            page.insert_text((51, 76), '3', fontsize=6)
            page.draw_line((51, 73), (56, 73))
            page.insert_text((60, 76), '. Next step in the derivation.')
            data = pdf.tobytes()
        query = 'K'
    else:
        data, query = pdf_bytes('Formula: x = y - 2'), 'x y'
    document = workbench.open_upload('formula.pdf', data)
    expected = deepcopy(document.search(query))
    formula_pages = deepcopy(document.formula_pages)
    changed = document.search(query)[0]
    assert changed['formulas'] and changed['answer_eligible'] is False
    assert changed['review_reason']
    changed['formulas'][0]['original_text'] = 'poisoned formula'
    changed['formulas'][0]['bbox'][0] = -999
    if grouped:
        group = changed['formula_groups'][0]
        assert group['answer_eligible'] is False
        group['formula_ids'].append('poisoned id')
        group['formulas'][0]['original_text'] = 'poisoned child'
    assert document.search(query) == expected
    assert document.formula_pages == formula_pages
