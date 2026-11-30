"""Offline screening of noise-axis candidates on existing synthetic pools.

The current noise axis (mean reference log-PPL above the real 99% quantile) removes
incoherent text but also the docs that carry rare words. This script scores existing
pools with alternative signals, calibrates each on *real validation* text exactly like
the pipeline does, and compares what each one rejects. No test data is used.

    py -3.13 scripts/noise_signals.py --root "G:/My Drive/Model_Collapse_Data_Mining" \
        --pools _shared/seed0/gen1 raw/seed0/gen5 --device cpu

Outputs: per-token NLL / embedding caches under ``--cache`` (not in git) and a summary
table plus examples under ``--out``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SENT = re.compile(r"(?<=[.!?])\s+")


def read_texts(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def save_ragged(path: Path, arrays: list[np.ndarray]) -> None:
    offsets = np.cumsum([0] + [len(a) for a in arrays])
    np.savez(path, flat=np.concatenate(arrays) if arrays else np.empty(0), offsets=offsets)


def load_ragged(path: Path) -> list[np.ndarray]:
    z = np.load(path)
    flat, off = z["flat"], z["offsets"]
    return [flat[off[i]: off[i + 1]] for i in range(len(off) - 1)]


def token_stats(texts, name, cache, model, tok, cfg):
    """Cached per-token NLL and target ids under the frozen gen-0 model."""
    from src.lm import per_token_nll

    f_nll, f_ids = cache / f"{name}_nll.npz", cache / f"{name}_ids.npz"
    if f_nll.exists() and f_ids.exists():
        return load_ragged(f_nll), load_ragged(f_ids)
    nll, ids = per_token_nll(model(), tok, texts, cfg["model"]["max_length"], cfg["filter"]["ppl_batch_size"],
                             cfg["model"]["precision"], desc=f"nll {name}")
    save_ragged(f_nll, nll)
    save_ragged(f_ids, ids)
    return nll, ids


def sentence_coherence(texts, name, cache, emb_model):
    from src.features import embed
    from src.filters.noise import coherence

    sents, doc = [], []
    for i, t in enumerate(texts):
        for s in SENT.split(t.strip()):
            if s:
                sents.append(s)
                doc.append(i)
    emb = embed(sents, emb_model, 256, cache / f"{name}_sent_emb.npy")
    return coherence(emb, np.array(doc), len(texts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder holding outputs/ and data/real/ (e.g. the Drive copy)")
    ap.add_argument("--pools", nargs="+", default=["_shared/seed0/gen1", "raw/seed0/gen5"],
                    help="pool folders under outputs/ that contain generated.jsonl")
    ap.add_argument("--seed-dir", default="_shared/seed0", help="shared folder with gen0/model and reference.json")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu"])
    ap.add_argument("--q", type=float, default=None, help="real-val quantile; default filter.bounds.ppl_high")
    ap.add_argument("--trims", type=float, nargs="+", default=[0.1, 0.2])
    ap.add_argument("--common-min-count", type=int, default=20,
                    help="a token is 'common' if it occurs this often in real training text")
    ap.add_argument("--n-select", type=int, default=None, help="kept docs are subsampled to this size; default data.n_train")
    ap.add_argument("--cache", default="outputs/analysis/noise_signals", help="relative to the repo or absolute")
    ap.add_argument("--out", default="results/noise_signals", help="relative to the repo or absolute")
    ap.add_argument("--model-path", default=None,
                    help="override the reference model (smoke tests only; default <seed-dir>/gen0/model)")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N docs of each set (smoke tests)")
    args = ap.parse_args()
    if args.device == "cpu":
        os.environ["MC_DEVICE"] = "cpu"  # read by src.lm at import time

    from src.config import load_config
    from src.filters import noise
    from src.filters.heuristics import words, repeated_ngram_ratio
    from src.features import embed
    from src.lm import load_model, load_tokenizer
    from src.metrics.embedding import frechet_distance
    from src.metrics.text import divergences, rare_recall, rare_words, unigram_counts

    cfg = load_config(ROOT / args.config)
    q = args.q if args.q is not None else cfg["filter"]["bounds"]["ppl_high"]
    n_select = args.n_select or cfg["data"]["n_train"]
    emb_model = cfg["filter"]["embedding_model"]
    root = Path(args.root)
    outputs, real_dir = root / "outputs", root / "data" / "real"
    cache = ROOT / args.cache
    out = ROOT / args.out
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    model_path = args.model_path or outputs / args.seed_dir / "gen0" / "model"
    tok = load_tokenizer(model_path)
    _model = {}

    def model():
        if "m" not in _model:
            _model["m"] = load_model(model_path)
        return _model["m"]

    lim = slice(args.limit)
    train, val = read_texts(real_dir / "train.jsonl"), read_texts(real_dir / "val.jsonl")[lim]
    train_words = [words(t) for t in train]
    rare = rare_words(unigram_counts(train_words), cfg["eval"]["rare_min_count"], cfg["eval"]["rare_max_count"])
    train_vocab = set().union(*map(set, train_words))
    from src.lm import encode_documents
    tok_freq = noise.token_frequencies([np.array(s[1:]) for s in encode_documents(tok, train, cfg["model"]["max_length"])])

    def scores(texts, name):
        nll, ids = token_stats(texts, name, cache, model, tok, cfg)
        s = {"mean_nll": noise.mean_nll(nll), "median_nll": noise.median_nll(nll)}
        for t in args.trims:
            s[f"trim{int(t * 100)}_nll"] = noise.trimmed_mean_nll(nll, t)
        s[f"common{args.common_min_count}_nll"] = noise.common_token_nll(nll, ids, tok_freq, args.common_min_count)
        s["coherence"] = sentence_coherence(texts, name, cache, emb_model)
        return s

    side = {k: "high" for k in ["mean_nll", "median_nll", *[f"trim{int(t * 100)}_nll" for t in args.trims],
                                f"common{args.common_min_count}_nll"]}
    side["coherence"] = "low"

    val_scores = scores(val, "real_val")
    val_emb = embed(val, emb_model, 256, cache / "real_val_emb.npy")
    val_counts = unigram_counts([words(t) for t in val])

    rows, examples = [], []
    rng = np.random.default_rng(0)
    for pool_rel in args.pools:
        pool_dir = outputs / pool_rel
        texts = read_texts(pool_dir / "generated.jsonl")[lim]
        name = pool_rel.replace("/", "_")
        pool_scores = scores(texts, name)
        emb = embed(texts, emb_model, 256, cache / f"{name}_emb.npy")
        tokenized = [words(t) for t in texts]
        rare_rate = np.array([sum(w in rare for w in ws) / max(1, len(ws)) for ws in tokenized])
        oov_rate = np.array([sum(w not in train_vocab for w in ws) / max(1, len(ws)) for ws in tokenized])
        rep3 = np.array([repeated_ngram_ratio(ws) for ws in tokenized])
        base_reject, _ = noise.calibrated_reject(pool_scores["mean_nll"], val_scores["mean_nll"], "high", q)

        def kept_metrics(keep: np.ndarray) -> dict:
            idx = np.flatnonzero(keep)
            idx = rng.choice(idx, min(n_select, len(idx)), replace=False)
            sub = [tokenized[i] for i in idx]
            return {"kept_rare_recall": rare_recall(sub, rare),
                    "kept_js_val": divergences(val_counts, unigram_counts(sub))["js_real_gen"],
                    "kept_frechet_val": frechet_distance(emb[idx], val_emb),
                    "kept_n_words": float(np.mean([len(w) for w in sub]))}

        rows.append({"pool": pool_rel, "signal": "none (random)", "bound": np.nan, "reject_rate": 0.0,
                     "overlap_with_mean_nll": np.nan, "rej_rare_rate": np.nan, "rej_oov_rate": np.nan,
                     "rej_rep3": np.nan, **kept_metrics(np.ones(len(texts), bool))})
        for sig, sc in pool_scores.items():
            rej, bound = noise.calibrated_reject(sc, val_scores[sig], side[sig], q)
            rows.append({
                "pool": pool_rel, "signal": sig, "bound": bound, "reject_rate": rej.mean(),
                "overlap_with_mean_nll": (rej & base_reject).sum() / max(1, rej.sum()),
                "rej_rare_rate": rare_rate[rej].mean(), "rej_oov_rate": oov_rate[rej].mean(),
                "rej_rep3": rep3[rej].mean(), **kept_metrics(~rej)})
            if sig != "mean_nll":
                rescued = np.flatnonzero(base_reject & ~rej)
                newly = np.flatnonzero(rej & ~base_reject)
                for label, pick in [("rescued (mean rejects, this keeps)", rescued),
                                    ("newly rejected (only this rejects)", newly)]:
                    for i in rng.choice(pick, min(2, len(pick)), replace=False):
                        examples.append(f"[{pool_rel}] {sig} | {label} | mean_nll={pool_scores['mean_nll'][i]:.2f} "
                                        f"{sig}={sc[i]:.3f}\n{texts[i][:500]}\n")
        rows.append({"pool": pool_rel, "signal": "(pool rates)", "bound": np.nan, "reject_rate": np.nan,
                     "overlap_with_mean_nll": np.nan, "rej_rare_rate": rare_rate.mean(),
                     "rej_oov_rate": oov_rate.mean(), "rej_rep3": rep3.mean()})

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    (out / "examples.txt").write_text("\n".join(examples), encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(df.round(4).to_string(index=False))
    print(f"\nreal-val quantile q={q}; kept sets subsampled to {n_select}. Wrote {out}")


if __name__ == "__main__":
    main()
