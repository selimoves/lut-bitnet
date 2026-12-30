"""Compatibility layer: the service prototype was written against the research
prototype's globals; expose the same names on top of the `lut_bitnet` package."""
import os
import sys

import numpy as np

from lut_bitnet import (ST, LutDLL, PrefillEngineC, HIDDEN, INTER, N_HEADS, N_KV,
                        HEAD_DIM, VOCAB, EPS, BOS, EOS, N_LAYERS,
                        mem_info, rope_tables)
from lut_bitnet._model import LutModel as _LutModel, default_model_dir
from lut_bitnet.engine import _build_layers_c

MODEL_DIR = default_model_dir()
MODEL_PATH = os.path.join(MODEL_DIR, 'model.safetensors')
TOKENIZER_PATH = os.path.join(MODEL_DIR, 'tokenizer.json')
MAX_POS = 4096

_COS_NP, _SIN_NP = rope_tables(MAX_POS)
_COS_NP = np.ascontiguousarray(_COS_NP, dtype=np.float32)
_SIN_NP = np.ascontiguousarray(_SIN_NP, dtype=np.float32)


def _cos_ptr(pos):
    return _COS_NP.ctypes.data + int(pos) * HEAD_DIM * 4


def _sin_ptr(pos):
    return _SIN_NP.ctypes.data + int(pos) * HEAD_DIM * 4


def build_layers_c(model, kcaches=None, vcaches=None):
    return _build_layers_c(model, kcaches, vcaches)


def LutModel(dll, st, compiled=False, mode='decode', need_embed=False, **kw):
    # `need_embed` is accepted for compatibility with the research prototype; the
    # runtime keeps the tied embedding as a zero-copy mmap view in every mode.
    return _LutModel(dll, st, compiled=compiled, mode=mode, **kw)


def get_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(TOKENIZER_PATH)


_FALLBACK_TEXT = (
    "The BitNet ternary lookup-table runtime computes exact FP32-activation matrix "
    "products on CPU. Weights are stored as packed ternary digits and evaluated with "
    "precomputed subset-sum tables, so no per-weight multiplications are needed. "
    "This fallback text is used only when the WikiText-2 validation parquet is not "
    "available; it is long enough for the service self-test token offsets. "
) * 24


def wiki_token_stream(tk):
    """Token stream for service self-tests; uses WikiText-2 valid if present."""
    import glob
    cands = []
    env = os.environ.get('LUT_BITNET_WIKI_VALID')
    if env:
        cands.append(env)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cands += [os.path.join(root, 'data', 'wikitext2', 'raw', 'valid.parquet'),
              os.path.join(root, 'ai-research', 'data', 'wikitext2',
                           'raw', 'valid.parquet'),
              os.path.join(os.path.dirname(root), 'ai-research', 'data', 'wikitext2',
                           'raw', 'valid.parquet')]
    for p in cands:
        if p and os.path.exists(p):
            try:
                import pyarrow.parquet as pq
                rows = pq.read_table(p).column('text').to_pylist()
                text = ''.join(rows)
                ids = tk.encode(text, add_special_tokens=False).ids
                if len(ids) > 700:
                    return np.asarray(ids, dtype=np.int64)
            except Exception:
                pass
    ids = tk.encode(_FALLBACK_TEXT, add_special_tokens=False).ids
    need = 96032  # covers service.py selftest/prefix offsets (stream[90000:90032])
    if len(ids) < need:
        ids = (ids * (need // max(1, len(ids)) + 1))[:need]
    return np.asarray(ids, dtype=np.int64)
