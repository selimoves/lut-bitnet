"""Long-context tests: prefill S=256/512, decode past 128, Runtime(max_len=...).

Marked slow; skipped when the BitNet model + LUT codes are not available.
"""
import os

import numpy as np
import pytest

from lut_bitnet import Runtime
from lut_bitnet._model import (MAX_POS, HIDDEN, N_KV, HEAD_DIM, VOCAB, default_model_dir)
from lut_bitnet.engine import FastEngineC


def _model_available():
    d = os.environ.get('LUT_BITNET_MODEL_DIR') or default_model_dir()
    return all(os.path.exists(os.path.join(d, p)) for p in (
        'model.safetensors', 'tokenizer.json',
        os.path.join('lut_codes', 'decode_full', 'L00_qkv.bin'),
        os.path.join('lut_codes', 'prefill_full', 'L00_qkv.bin')))


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _model_available(), reason='BitNet model + lut_codes not available'),
]


@pytest.fixture(scope='module')
def rt_long():
    r = Runtime(threads=6, max_len=256)
    yield r
    r.close()


@pytest.fixture(scope='module')
def long_ids(rt_long):
    text = ('The capital of France is Paris. In the beginning God created the heaven and the earth. ' * 80)
    ids = rt_long.encode(text, add_bos=False)
    assert len(ids) >= 512
    return ids[:512]


def test_prefill_s256_s512(rt_long, long_ids):
    h128 = rt_long.prefill(long_ids[:128], threads=6)
    assert np.isfinite(h128.hidden).all() and np.isfinite(h128.logits).all()
    for S in (256, 512):
        r = rt_long.prefill(long_ids[:S], threads=6)
        assert r.tokens == S
        assert r.hidden.shape == (S, HIDDEN)
        assert r.logits.shape == (VOCAB,)
        assert np.isfinite(r.hidden).all() and np.isfinite(r.logits).all()
        assert r.ms > 0 and r.tokens_per_s > 0
        # Causal prefix: appended context must not change earlier hidden states.
        assert np.array_equal(r.hidden[:128], h128.hidden)
        r2 = rt_long.prefill(long_ids[:S], threads=6)
        assert np.array_equal(r.hidden, r2.hidden)
        assert np.array_equal(r.logits, r2.logits)
    # Non-multiple-of-8 length exercises the padded tail lanes.
    r257 = rt_long.prefill(long_ids[:257], threads=6)
    assert r257.hidden.shape == (257, HIDDEN)
    assert np.isfinite(r257.hidden).all() and np.isfinite(r257.logits).all()
    assert np.array_equal(r257.hidden[:128], h128.hidden)


def test_decode_beyond_128(rt_long, long_ids):
    ids = long_ids[:256]
    eng0 = rt_long._get_decode_engine(False, 8)
    assert eng0.max_len == 256 and eng0.kcache[0].shape == (256, N_KV * HEAD_DIM)
    pre = rt_long.prefill(ids, threads=6)
    g = rt_long.generate(ids, max_new_tokens=2, threads=6, stop_on_eos=False)
    assert len(g.token_ids) == 2
    assert all(0 <= t < VOCAB for t in g.token_ids)
    assert g.token_ids[0] == int(pre.logits.argmax())
    # need_len 258 > max_len 256 grew the decode engine on demand
    assert rt_long._decode_engines[False].max_len >= len(ids) + 2
    assert rt_long._decode_engines[False].kcache[0].shape[1] == N_KV * HEAD_DIM

    # Decode step at position 512 (attention over 513 KV slots) without 512 loop steps.
    model = rt_long._get_model('decode', False)

    def run_at_512():
        eng = FastEngineC(model, max_len=516)
        eng.step_fused(ids[0], 0, threads=6, do_lm_head=False)
        out = []
        for i in range(4):
            lg = eng.step_fused(ids[i + 1], 512 + i, threads=6, do_lm_head=True)
            out.append((eng.h.copy(), lg.copy()))
        with pytest.raises(IndexError):
            eng.step_fused(ids[0], 516, threads=6, do_lm_head=False)
        return out

    for (ha, la), (hb, lb) in zip(run_at_512(), run_at_512()):
        assert np.isfinite(ha).all() and np.isfinite(la).all()
        assert np.array_equal(ha, hb) and np.array_equal(la, lb)


def test_runtime_max_len(rt_long):
    for bad in (0, MAX_POS + 1):
        with pytest.raises(ValueError, match='max_len'):
            Runtime(threads=6, max_len=bad)
    assert rt_long.max_len == 256
    eng = rt_long._get_decode_engine(False, 8)
    assert eng.max_len >= 256 and eng.kcache[0].shape[1] == N_KV * HEAD_DIM
    g = rt_long.generate('The capital of France is', max_new_tokens=2, threads=6, add_bos=False)
    assert len(g.token_ids) == 2
