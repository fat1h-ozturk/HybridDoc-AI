"""Dense cosine passage ranking for source inspection, never answer certification."""

from copy import deepcopy

import numpy as np

from src.retrieval.search_pdf import extract_searchable_text


def _normalized_vectors(values, label, *, rows=None, dimension=None):
    try:
        vectors = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain numeric vectors") from exc
    if rows is not None:
        valid_shape = vectors.ndim == 2 and vectors.shape[0] == rows and vectors.shape[1] > 0
    else:
        valid_shape = vectors.ndim == 1 and vectors.shape[0] == dimension
    if not valid_shape:
        raise ValueError(f"{label} have an invalid shape")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{label} must contain finite values")
    scale = np.max(np.abs(vectors), axis=-1, keepdims=True)
    if (scale == 0).any():
        raise ValueError(f"{label} must contain nonzero vectors")
    scaled = vectors / scale
    return scaled / np.linalg.norm(scaled, axis=-1, keepdims=True)


class DenseSearcher:
    """Encode eligible chunks once and return their nearest cosine neighbors."""

    def __init__(self, chunks, encoder):
        self.encoder = encoder
        self.chunks = []
        passages = []
        for position, chunk in enumerate(chunks, start=1):
            text = extract_searchable_text(chunk)
            if not text.strip():
                continue
            candidate = deepcopy(chunk)
            candidate.setdefault("source_order", position)
            candidate.setdefault("chunk_id", f"chunk-{candidate['source_order']}")
            self.chunks.append(candidate)
            passages.append(text)
        self.embeddings = None
        if passages:
            self.embeddings = _normalized_vectors(
                encoder.encode_passages(passages), "passage embeddings", rows=len(passages)
            )

    def search(self, question, top_k=5) -> list[dict]:
        """Return ranks and cosine scores, including zero or negative similarities."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(question, str):
            raise ValueError("question must be a string")
        if not question.strip() or not self.chunks:
            return []
        query = _normalized_vectors(
            self.encoder.encode_query(question), "query embedding", dimension=self.embeddings.shape[1]
        )
        scores = np.clip(self.embeddings @ query, -1.0, 1.0)
        order = sorted(range(len(self.chunks)), key=lambda i: (-scores[i], self.chunks[i]["source_order"]))
        results = []
        for rank, index in enumerate(order[:top_k], start=1):
            result = deepcopy(self.chunks[index])
            result.update(
                rank=rank,
                score=float(scores[index]),
                excerpt=result.get("text", ""),
                answer_eligible=False,
            )
            results.append(result)
        return results
