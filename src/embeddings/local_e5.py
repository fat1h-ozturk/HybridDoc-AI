"""Fixed local E5 encoder; model downloads require explicit preparation."""

import argparse
from pathlib import Path


MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache/embeddings/hub"
REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "1_Pooling/config.json",
)
_INSTALL = "Install optional dependencies: pip install -r requirements-semantic.txt"


def _check_cache(cache_dir: Path) -> Path:
    snapshot = cache_dir / "models--intfloat--multilingual-e5-small" / "snapshots" / MODEL_REVISION
    missing = [name for name in REQUIRED_FILES if not (snapshot / name).is_file()]
    if missing:
        raise RuntimeError(
            f"Pinned E5 cache is missing required files: {', '.join(missing)}. "
            "Prepare explicitly with python -m src.embeddings.local_e5 --download "
            f"--cache-dir {str(cache_dir)!r}"
        )
    return snapshot


def prepare_model(cache_dir=None) -> Path:
    """Explicitly download only the fixed model's safe runtime files."""
    cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(_INSTALL) from exc
    snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=str(cache_dir),
        allow_patterns=list(REQUIRED_FILES),
        token=False,
    )
    return _check_cache(cache_dir)


class LocalE5Encoder:
    """Load pinned safetensors on CPU from an already prepared HF cache."""

    def __init__(self, cache_dir=None):
        cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        _check_cache(cache_dir)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(_INSTALL) from exc
        self._model = SentenceTransformer(
            MODEL_ID,
            revision=MODEL_REVISION,
            cache_folder=str(cache_dir),
            device="cpu",
            trust_remote_code=False,
            local_files_only=True,
            token=False,
            model_kwargs={"use_safetensors": True},
        )
        self._model.max_seq_length = 512

    def encode_passages(self, passages: list[str]):
        """Return normalized passage vectors with E5's required prefix."""
        if not passages:
            import numpy as np

            return np.empty((0, self._model.get_sentence_embedding_dimension()), dtype=np.float32)
        return self._model.encode(
            [f"passage: {passage}" for passage in passages],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def encode_query(self, question: str):
        """Return one normalized query vector with E5's required prefix."""
        return self._model.encode(
            [f"query: {question}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Explicitly prepare the pinned local multilingual E5 model.")
    parser.add_argument("--download", action="store_true", help="Download public model files into the local cache")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args(argv)
    if not args.download:
        parser.error("preparation requires explicit --download")
    try:
        snapshot = prepare_model(args.cache_dir)
    except (RuntimeError, OSError, ValueError) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")
    print(f"Prepared {MODEL_ID} at revision {MODEL_REVISION}: {snapshot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
