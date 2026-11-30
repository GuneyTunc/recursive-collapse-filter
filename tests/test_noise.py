from collections import Counter

import numpy as np

from src.filters import noise


def test_trimmed_mean_ignores_isolated_spike():
    flat = np.full(20, 2.0)
    spiky = flat.copy()
    spiky[3] = 15.0  # one rare word
    uniform_high = np.full(20, 3.0)  # incoherent text
    scores = noise.trimmed_mean_nll([flat, spiky, uniform_high], trim=0.1)
    assert np.isclose(scores[0], scores[1])
    assert scores[2] > scores[1]
    assert noise.mean_nll([spiky])[0] > scores[1]


def test_common_token_nll_excludes_rare_ids():
    nll = [np.array([1.0, 1.0, 9.0])]
    ids = [np.array([5, 5, 7])]
    freq = Counter({5: 100, 7: 1})
    assert noise.common_token_nll(nll, ids, freq, min_count=10)[0] == 1.0
    # no common token -> fall back to the plain mean
    assert np.isclose(noise.common_token_nll(nll, [np.array([7, 7, 7])], freq, 10)[0], 11 / 3)


def test_coherence_per_document():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    emb = np.stack([a, a, a, a, b, b])
    doc = np.array([0, 0, 1, 1, 2, 2])
    # doc 0: a->a (1), doc 1: a->a (1), doc 2: b->b (1); boundaries between docs ignored
    assert np.allclose(noise.coherence(emb, doc, 4)[:3], 1.0)
    assert np.isnan(noise.coherence(emb, doc, 4)[3])
    emb2 = np.stack([a, b, a])
    assert np.isclose(noise.coherence(emb2, np.array([0, 0, 0]), 1)[0], 0.0)


def test_calibrated_reject_sides_and_nan():
    real = np.arange(101, dtype=float)
    score = np.array([50.0, 100.0, np.nan, -1.0])
    hi, bound = noise.calibrated_reject(score, real, "high", 0.99)
    assert bound == 99.0 and hi.tolist() == [False, True, False, False]
    lo, bound = noise.calibrated_reject(score, real, "low", 0.99)
    assert np.isclose(bound, 1.0) and lo.tolist() == [False, False, False, True]
