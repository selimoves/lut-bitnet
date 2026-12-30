"""lm_head tests: BF16 default unchanged, experimental INT8 weight-only path, cache reuse."""
import numpy as np
import pytest

from lut_bitnet import FastEngineC, PrefillEngineC, BatchEngineC, Runtime, HIDDEN, VOCAB
from lut_bitnet._model import resolve_lm_head_dtype, get_lm_head_int8, lm_head_int8_path


def _rel(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(b - a) / (np.linalg.norm(a) + 1e-30))


def test_lm_head_dtype_default_and_env(monkeypatch):
    monkeypatch.delenv('LUT_BITNET_LM_HEAD', raising=False)
    assert resolve_lm_head_dtype(None) == 'bf16'
    assert resolve_lm_head_dtype('INT8') == 'int8'
    monkeypatch.setenv('LUT_BITNET_LM_HEAD', 'int8')
    assert resolve_lm_head_dtype(None) == 'int8'
    monkeypatch.setenv('LUT_BITNET_LM_HEAD', 'fp4')
    with pytest.raises(ValueError, match='lm_head_dtype'):
        resolve_lm_head_dtype(None)
    with pytest.raises(ValueError, match='lm_head_dtype'):
        resolve_lm_head_dtype('int4')


def test_default_lm_head_is_bf16_and_unchanged(rt):
    assert rt.lm_head_dtype == 'bf16'
    model = rt._get_model('decode', False)
    eng = FastEngineC(model, max_len=32)
    assert eng.lm_head_dtype == 'bf16' and eng._lm8 is None
    ids = rt.encode('The capital of France is', add_bos=False)
    for p in range(len(ids) - 1):
        eng.step_fused(ids[p], p, threads=6, do_lm_head=False)
    logits = eng.step_fused(ids[-1], len(ids) - 1, threads=6, do_lm_head=True).copy()
    assert logits.argmax() == 12366  # Paris, same as round-10 BF16 path
    assert np.isfinite(logits).all()


def test_int8_cache_and_decode_prefill_batch_consistency(rt):
    model = rt._get_model('decode', False)
    lm8 = get_lm_head_int8(model)
    assert lm8['path'] == lm_head_int8_path(rt.model_dir)
    assert lm8['bytes'] == VOCAB * HIDDEN + VOCAB * 4
    assert lm8['scales'].shape == (VOCAB,) and np.isfinite(lm8['scales']).all()
    assert (lm8['scales'] > 0).all()
    prompt = rt.encode('The capital of France is', add_bos=False)

    eb = FastEngineC(model, max_len=32, lm_head_dtype='bf16')
    e8 = FastEngineC(model, max_len=32, lm_head_dtype='int8')
    for p in range(len(prompt) - 1):
        eb.step_fused(prompt[p], p, threads=6, do_lm_head=False)
        e8.step_fused(prompt[p], p, threads=6, do_lm_head=False)
    assert np.array_equal(eb.h, e8.h)
    lb = eb.step_fused(prompt[-1], len(prompt) - 1, threads=6, do_lm_head=True).copy()
    l8 = e8.step_fused(prompt[-1], len(prompt) - 1, threads=6, do_lm_head=True).copy()
    assert np.isfinite(l8).all()
    assert np.array_equal(eb.h, e8.h)
    assert lb.argmax() == l8.argmax() == 12366
    assert _rel(lb, l8) < 0.02

    with pytest.raises(ValueError, match='spin-pool'):
        e8.step_fused(prompt[-1], len(prompt) - 1, threads=6, do_lm_head=True, omp=True)

    # Prefill + batched decode wrappers use the same q8 kernels.
    pm = rt._get_model('prefill', False)
    pb = PrefillEngineC(pm, max_S=32, lm_head_dtype='bf16')
    p8 = PrefillEngineC(pm, max_S=32, lm_head_dtype='int8')
    hb, lpb = pb.prefill_ids(prompt, threads=6, do_lm_head=True)
    h8, lp8 = p8.prefill_ids(prompt, threads=6, do_lm_head=True)
    assert np.array_equal(hb, h8)
    assert lpb.argmax() == lp8.argmax() == 12366 and _rel(lpb, lp8) < 0.02

    seqs = [prompt, rt.encode('A quick brown fox jumps over', add_bos=False)]
    P = min(len(s) for s in seqs)
    seqs = [s[:P] for s in seqs]
    bb = BatchEngineC(pm, max_len=32, lm_head_dtype='bf16')
    b8 = BatchEngineC(pm, max_len=32, lm_head_dtype='int8')
    for p in range(P - 1):
        cur = [s[p] for s in seqs]
        bb.step(cur, p, threads=6, do_lm_head=False)
        b8.step(cur, p, threads=6, do_lm_head=False)
    cur = [s[P - 1] for s in seqs]
    lb2 = bb.step(cur, P - 1, threads=6, do_lm_head=True)
    l82 = b8.step(cur, P - 1, threads=6, do_lm_head=True)
    assert np.array_equal(bb.h[:2], b8.h[:2])
    assert np.array_equal(lb2.argmax(1), l82.argmax(1))
    assert _rel(lb2, l82) < 0.02
    with pytest.raises(ValueError, match='spin-pool'):
        b8.step(cur, P - 1, threads=6, do_lm_head=True, use_pool=False)


def test_int8_gemv_and_gemm_direct(rt):
    model = rt._get_model('decode', False)
    lm8 = get_lm_head_int8(model)
    L = rt.dll.lib
    W = rt.st.embed_u16()
    rng = np.random.default_rng(3)
    x = rng.standard_normal(HIDDEN).astype(np.float32)
    yb = np.empty(VOCAB, dtype=np.float32)
    y8 = np.empty(VOCAB, dtype=np.float32)
    L.bf16_gemv_f32(W.ctypes.data, x.ctypes.data, yb.ctypes.data, VOCAB, HIDDEN, 6)
    L.int8_gemv_f32(lm8['q_ptr'], lm8['scales_ptr'], x.ctypes.data, y8.ctypes.data, VOCAB, HIDDEN, 6)
    assert np.isfinite(y8).all() and _rel(yb, y8) < 0.05

    S = 3  # non-multiple of the 8-row GEMM tile
    X = rng.standard_normal((S, HIDDEN)).astype(np.float32)
    Yb = np.empty((S, VOCAB), dtype=np.float32)
    Y8 = np.empty((S, VOCAB), dtype=np.float32)
    L.bf16_gemm_f32(W.ctypes.data, X.ctypes.data, Yb.ctypes.data, S, VOCAB, HIDDEN, 6)
    L.int8_gemm_f32(lm8['q_ptr'], lm8['scales_ptr'], X.ctypes.data, Y8.ctypes.data,
                    S, VOCAB, HIDDEN, 6)
    assert np.isfinite(Y8).all() and _rel(Yb, Y8) < 0.05
