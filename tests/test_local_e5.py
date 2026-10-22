"""Offline contract tests at the external model/download boundary."""

import importlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest


MODEL_ID = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
FILES = {
    "config.json", "model.safetensors", "modules.json", "sentence_bert_config.json",
    "sentencepiece.bpe.model", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json", "1_Pooling/config.json",
}


def make_cache(cache, files=FILES):
    snapshot = cache / "models--intfloat--multilingual-e5-small" / "snapshots" / REVISION
    for name in files:
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    return snapshot


def adapter():
    return importlib.import_module("src.embeddings.local_e5")


def test_import_and_bm25_path_do_not_import_model_libraries():
    result = subprocess.run(
        [sys.executable, "-c", "import src.embeddings.local_e5; import src.retrieval.search_pdf; "
         "import sys; assert not {'torch', 'sentence_transformers', 'huggingface_hub'} & sys.modules.keys()"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("missing", [FILES, {"model.safetensors"}, {"1_Pooling/config.json"}])
def test_missing_or_partial_cache_fails_before_model_import(tmp_path, monkeypatch, missing):
    make_cache(tmp_path, FILES - missing)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(RuntimeError, match=r"python -m src.embeddings.local_e5 --download"):
        adapter().LocalE5Encoder(cache_dir=tmp_path)


def test_arbitrary_model_directory_cannot_replace_pinned_hf_cache(tmp_path):
    for name in FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    with pytest.raises(RuntimeError, match="--download"):
        adapter().LocalE5Encoder(cache_dir=tmp_path)


def test_missing_optional_dependency_has_install_guidance(tmp_path, monkeypatch):
    make_cache(tmp_path)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(RuntimeError, match="requirements-semantic.txt"):
        adapter().LocalE5Encoder(cache_dir=tmp_path)


def test_local_cpu_safe_pinned_loading_and_prefixed_normalized_encoding(tmp_path, monkeypatch):
    make_cache(tmp_path)
    loaded = []
    encoded = []

    class Model:
        def __init__(self, model_id, **kwargs):
            loaded.append((model_id, kwargs))

        def encode(self, texts, **kwargs):
            encoded.append((texts, kwargs, self.max_seq_length))
            return np.array([[0.6, 0.8] for _ in texts])

        def get_sentence_embedding_dimension(self):
            return 2

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model))
    encoder = adapter().LocalE5Encoder(cache_dir=tmp_path)
    np.testing.assert_array_equal(encoder.encode_passages(["Türkçe açıklama", "x = y"]), [[0.6, 0.8], [0.6, 0.8]])
    np.testing.assert_array_equal(encoder.encode_query("ne demek?"), [0.6, 0.8])
    assert loaded == [(MODEL_ID, {
        "revision": REVISION, "cache_folder": str(tmp_path), "device": "cpu",
        "trust_remote_code": False, "local_files_only": True, "token": False,
        "model_kwargs": {"use_safetensors": True},
    })]
    assert encoded == [
        (["passage: Türkçe açıklama", "passage: x = y"], {
            "normalize_embeddings": True, "convert_to_numpy": True, "show_progress_bar": False,
        }, 512),
        (["query: ne demek?"], {
            "normalize_embeddings": True, "convert_to_numpy": True, "show_progress_bar": False,
        }, 512),
    ]
    assert encoder.encode_passages([]).shape == (0, 2)
    assert len(encoded) == 2


def test_prepare_requires_explicit_download_and_restricts_downloaded_files(tmp_path, monkeypatch, capsys):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(make_cache(tmp_path))

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    with pytest.raises(SystemExit) as exc:
        adapter().main(["--cache-dir", str(tmp_path)])
    assert exc.value.code == 2
    assert calls == []
    assert adapter().main(["--download", "--cache-dir", str(tmp_path)]) == 0
    assert len(calls) == 1
    assert calls[0]["repo_id"] == MODEL_ID
    assert calls[0]["revision"] == REVISION
    assert calls[0]["cache_dir"] == str(tmp_path)
    assert calls[0]["token"] is False
    assert set(calls[0]["allow_patterns"]) == FILES
    assert "Prepared" in capsys.readouterr().out


def test_default_cache_is_repo_local():
    assert adapter().DEFAULT_CACHE_DIR == Path(__file__).resolve().parents[1] / ".cache/embeddings/hub"


def test_prepare_missing_dependency_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(RuntimeError, match="requirements-semantic.txt"):
        adapter().prepare_model(tmp_path)


def test_prepare_does_not_accept_partial_download(tmp_path, monkeypatch):
    def download(**kwargs):
        return str(make_cache(tmp_path, FILES - {"model.safetensors"}))

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    with pytest.raises(RuntimeError, match="model.safetensors"):
        adapter().prepare_model(tmp_path)
