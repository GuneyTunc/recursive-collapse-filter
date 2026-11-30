"""Causal LM helpers: loading, tokenisation with document separators, perplexity."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

# MC_DEVICE=cpu forces CPU (e.g. while the GPU is busy). Hiding the GPU with
# CUDA_VISIBLE_DEVICES breaks transformers 5 imports on Windows.
DEVICE = os.environ.get("MC_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(precision: str = "auto") -> torch.dtype | None:
    """Autocast dtype for ``model.precision``; None means plain fp32.

    ``auto`` picks bf16 only on compute capability >= 8 (Ampere and newer). Older
    GPUs such as Colab's T4 only emulate bf16, which is far slower than fp16.
    """
    if DEVICE != "cuda" or precision == "fp32":
        return None
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    if precision != "auto":
        raise ValueError(f"Unknown precision {precision!r}")
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16


def autocast(precision: str = "auto"):
    dtype = amp_dtype(precision)
    return torch.autocast(DEVICE, dtype=dtype or torch.float32, enabled=dtype is not None)


def load_tokenizer(name_or_path: str | Path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(name_or_path))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name_or_path: str | Path, dtype=torch.float32):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(name_or_path), dtype=dtype)
    return model.to(DEVICE)


def separator_id(tok) -> int:
    """Token placed before every document (BOS when it exists, otherwise EOS)."""
    return tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id


def encode_documents(tok, texts: list[str], max_length: int) -> list[list[int]]:
    """``[sep] + text + [eos]``, truncated to ``max_length`` tokens."""
    sep, eos = separator_id(tok), tok.eos_token_id
    body = tok(texts, add_special_tokens=False, truncation=True, max_length=max_length - 2)["input_ids"]
    return [[sep] + ids + [eos] for ids in body]


def pad_batch(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids, mask


def _batched_token_nll(model, tok, seqs: list[list[int]], batch_size: int, precision: str,
                       desc: str, chunk_tokens: int):
    """Yield ``(doc_idx, rows, targets, per_token_nll)`` per length-sorted batch.

    The LM head is applied to ``chunk_tokens`` valid positions at a time, so the
    full (batch, length, vocab) logit tensor is never materialised: with a 49k
    vocabulary it otherwise dominates memory and overflows 8 GB cards.
    ``rows`` indexes into ``doc_idx`` and is ordered by position within each document.
    """
    model.eval()
    decoder, head = model.get_decoder(), model.get_output_embeddings()
    order = np.argsort([len(s) for s in seqs])  # length-sorted batches waste less padding
    for start in tqdm(range(0, len(seqs), batch_size), desc=desc, leave=False):
        idx = order[start: start + batch_size]
        ids, mask = pad_batch([seqs[i] for i in idx], tok.pad_token_id)
        ids, mask = ids.to(DEVICE), mask.to(DEVICE)
        with autocast(precision):
            hidden = decoder(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
        valid = mask[:, 1:].bool()
        rows = valid.nonzero(as_tuple=True)[0]
        h, target = hidden[valid], ids[:, 1:][valid]
        per_tok = torch.empty(len(target), device=DEVICE)
        for c in range(0, len(target), chunk_tokens):
            with autocast(precision):
                logits = head(h[c: c + chunk_tokens])
            per_tok[c: c + chunk_tokens] = torch.nn.functional.cross_entropy(
                logits.float(), target[c: c + chunk_tokens], reduction="none")
        yield idx, rows, target, per_tok


@torch.inference_mode()
def token_nll(model, tok, texts: list[str], max_length: int, batch_size: int = 32,
              precision: str = "auto", desc: str = "ppl", chunk_tokens: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Per-document summed NLL and number of predicted tokens."""
    seqs = encode_documents(tok, texts, max_length)
    nll = np.zeros(len(seqs))
    count = np.zeros(len(seqs))
    for idx, rows, _, per_tok in _batched_token_nll(model, tok, seqs, batch_size, precision, desc, chunk_tokens):
        nll[idx] = torch.zeros(len(idx), device=DEVICE).index_add_(0, rows, per_tok).cpu().numpy()
        count[idx] = torch.bincount(rows, minlength=len(idx)).cpu().numpy()
    return nll, count


@torch.inference_mode()
def per_token_nll(model, tok, texts: list[str], max_length: int, batch_size: int = 32,
                  precision: str = "auto", desc: str = "token-nll",
                  chunk_tokens: int = 2048) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per-document arrays of token NLLs and the predicted token ids (same order)."""
    seqs = encode_documents(tok, texts, max_length)
    nlls: list[np.ndarray] = [np.empty(0, np.float32)] * len(seqs)
    targets: list[np.ndarray] = [np.empty(0, np.int64)] * len(seqs)
    for idx, rows, target, per_tok in _batched_token_nll(model, tok, seqs, batch_size, precision, desc,
                                                         chunk_tokens):
        rows, target, per_tok = rows.cpu().numpy(), target.cpu().numpy(), per_tok.float().cpu().numpy()
        bounds = np.searchsorted(rows, np.arange(len(idx) + 1))
        for j, doc in enumerate(idx):
            nlls[doc] = per_tok[bounds[j]: bounds[j + 1]]
            targets[doc] = target[bounds[j]: bounds[j + 1]]
    return nlls, targets


def doc_log_ppl(model, tok, texts: list[str], max_length: int, batch_size: int = 32,
                precision: str = "auto") -> np.ndarray:
    """Per-document log-perplexity (mean token NLL)."""
    nll, count = token_nll(model, tok, texts, max_length, batch_size, precision, desc="doc-ppl")
    return nll / np.maximum(count, 1)


def corpus_ppl(model, tok, texts: list[str], max_length: int, batch_size: int = 32,
               precision: str = "auto") -> float:
    """Token-weighted corpus perplexity."""
    nll, count = token_nll(model, tok, texts, max_length, batch_size, precision, desc="test-ppl")
    return float(math.exp(nll.sum() / count.sum()))
