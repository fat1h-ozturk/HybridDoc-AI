"""Reciprocal rank fusion; BM25 and cosine magnitudes are never compared."""
from copy import deepcopy


def fuse_results(lexical: list, semantic: list, *, top_k: int = 5) -> list:
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    candidates, scores = {}, {}
    for ranking in (lexical, semantic):
        seen = set()
        for rank, result in enumerate(ranking, start=1):
            identity = (result['chunk_id'], result['source_order'])
            if identity in seen:
                continue
            seen.add(identity)
            candidates.setdefault(identity, result)
            scores[identity] = scores.get(identity, 0.0) + 1 / (60 + rank)
    order = sorted(candidates, key=lambda key: (-scores[key], candidates[key]['source_order']))
    return [dict(deepcopy(candidates[key]), rank=rank, score=scores[key])
            for rank, key in enumerate(order[:top_k], start=1)]
