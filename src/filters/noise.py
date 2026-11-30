"""Candidate noise scores that try to separate incoherent text from rare-but-real text.

The plain reference log-perplexity (mean token NLL) mixes two things: a few very
surprising tokens (rare words, names) and a uniformly raised NLL (text that does not
hang together). Only the second is noise. These scores keep the reference model but
change how token NLLs are pooled, or measure coherence directly.

All functions are pure and work on precomputed arrays. Higher score = more noise-like,
except ``coherence`` where lower = more noise-like.
"""
from __future__ import annotations

from collections import Counter

import numpy as np


def mean_nll(token_nll: list[np.ndarray]) -> np.ndarray:
    """Reference log-perplexity, as used by the current filter."""
    return np.array([x.mean() if len(x) else np.nan for x in token_nll])


def trimmed_mean_nll(token_nll: list[np.ndarray], trim: float) -> np.ndarray:
    """Mean NLL after dropping the ``trim`` share of most surprising tokens per document.

    Rare words show up as isolated NLL spikes; dropping the top tokens removes them
    while a uniformly high NLL (incoherence) survives.
    """
    out = np.full(len(token_nll), np.nan)
    for i, x in enumerate(token_nll):
        if len(x):
            keep = max(1, int(np.ceil(len(x) * (1 - trim))))
            out[i] = np.sort(x)[:keep].mean()
    return out


def median_nll(token_nll: list[np.ndarray]) -> np.ndarray:
    return np.array([np.median(x) if len(x) else np.nan for x in token_nll])


def token_frequencies(token_ids: list[np.ndarray]) -> Counter:
    counts: Counter = Counter()
    for ids in token_ids:
        counts.update(ids.tolist())
    return counts


def common_token_nll(token_nll: list[np.ndarray], token_ids: list[np.ndarray], freq: Counter,
                     min_count: int) -> np.ndarray:
    """Mean NLL over tokens seen at least ``min_count`` times in real training text.

    Rare and unseen tokens are excluded instead of trimmed, so the score asks only
    "is the common part of the text likely?". Falls back to the plain mean when a
    document has no common tokens.
    """
    out = np.full(len(token_nll), np.nan)
    for i, (x, ids) in enumerate(zip(token_nll, token_ids)):
        if not len(x):
            continue
        keep = np.fromiter((freq.get(t, 0) >= min_count for t in ids.tolist()), bool, len(ids))
        out[i] = x[keep].mean() if keep.any() else x.mean()
    return out


def coherence(sentence_emb: np.ndarray, doc_of_sentence: np.ndarray, n_docs: int) -> np.ndarray:
    """Mean cosine similarity between consecutive sentences of each document.

    ``sentence_emb`` rows must be L2-normalised and grouped by document in order.
    Documents with a single sentence get NaN (treated as unscored).
    """
    out = np.full(n_docs, np.nan)
    same_doc = doc_of_sentence[1:] == doc_of_sentence[:-1]
    sims = np.einsum("ij,ij->i", sentence_emb[1:], sentence_emb[:-1])
    docs = doc_of_sentence[1:][same_doc]
    total = np.bincount(docs, weights=sims[same_doc], minlength=n_docs)
    count = np.bincount(docs, minlength=n_docs)
    has = count > 0
    out[has] = total[has] / count[has]
    return out


def calibrated_reject(score: np.ndarray, real_score: np.ndarray, side: str, q: float) -> tuple[np.ndarray, float]:
    """Reject mask for ``score`` using the ``q`` quantile of real validation scores.

    ``side="high"`` rejects scores above the real ``q`` quantile, ``side="low"``
    rejects scores below the real ``1 - q`` quantile. NaN scores are kept.
    """
    real = real_score[np.isfinite(real_score)]
    if side == "high":
        bound = float(np.quantile(real, q))
        return np.nan_to_num(score, nan=-np.inf) > bound, bound
    if side == "low":
        bound = float(np.quantile(real, 1 - q))
        return np.nan_to_num(score, nan=np.inf) < bound, bound
    raise ValueError(side)
