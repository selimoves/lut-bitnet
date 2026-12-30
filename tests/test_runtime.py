"""Runtime tests: exact-int kernels, MT vs serial, bit-exact unroll/pool/batch,
argmax/top-5 vs fp32 torch reference, generation smoke, CLI and error hints.

Run from 03_runtime/:  python -m pytest tests -q
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from lut_bitnet import Runtime
from lut_bitnet import selftest as st


def test_kernel_exact_int_and_mt_bit_exact():
    res = st.test_kernel_exact_int()
    assert res['ok'], [c for c in res['checks'] if not c['ok']]
    assert len(res['checks']) == 16


def test_decode_pool_unroll_vs_base_vs_omp_bit_exact(rt):
    prompts = [rt.encode('The capital of France is', add_bos=True),
               rt.encode('In the beginning God created the heaven and the earth.', add_bos=True)[:12]]
    res = st.test_decode_pool_bit_exact(rt, threads=6, prompts=prompts, max_len=64)
    assert res['ok'], res['prompt_results']
    for r in res['prompt_results']:
        assert r['hidden_bit_exact'] and r['logits_bit_exact']
        assert r['hidden_max_abs'] == 0.0 and r['logits_max_abs'] == 0.0
        assert r['argmax_equal']


def test_batch_pool_4lane_8lane_bit_exact(rt, batch_ids):
    model = rt._get_model('prefill', False)
    res = st.test_batch_pool_bit_exact(model, batch_ids, threads=6, max_len=32)
    assert res['ok'], res['cases']
    assert {c['vs'] for c in res['cases']} == {'omp', 'pool8', 'B8_8lane_duplicated'}
    for c in res['cases']:
        assert c['hidden_bit_exact'] and c['logits_bit_exact'] and c['argmax_equal']


def test_reference_argmax_top5_vs_torch(rt):
    """fp32 torch reference (dense dequantized weights) on one prompt; ~25 s."""
    pytest.importorskip('torch')
    res = st.test_reference(rt, ['The capital of France is'], threads=6)
    assert res['ok'], res['prompts']
    p = res['prompts'][0]
    assert p['argmax_equal']
    assert p['top5_set_equal'] and p['top5_order_equal']
    assert p['hidden_last_rel_l2'] < 1e-5
    assert p['logits_rel_l2'] < 5e-3


def test_generate_prefill_batch_smoke(rt):
    res = st.test_generate_smoke(rt, threads=6)
    assert res['ok'], res
    assert res['deterministic'] and res['stream_equal'] and res['callback_equal']
    assert res['prefill_first_token_equal'] and res['batch_first_token_all_match']
    assert len(res['tokens']) == 6 and res['tokens_per_s'] > 0


def test_cli_generate_json():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, '-m', 'lut_bitnet', 'generate', 'The capital of France is',
                        '-n', '3', '-t', '6', '--json', '--no-bos'],
                       cwd=here, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert len(d['token_ids']) == 3 and d['stop_reason'] in ('length', 'eos')
    assert d['ms_per_token'] > 0


def test_closed_runtime_guards():
    rt = Runtime(threads=2)
    g = rt.generate('Hi', max_new_tokens=1, stream=True)
    rt.close()
    rt.close()  # idempotent
    assert rt.closed
    with pytest.raises(RuntimeError, match='Runtime is closed'):
        next(g)
    with pytest.raises(RuntimeError, match='Runtime is closed'):
        rt.generate('Hi', max_new_tokens=1)
    with pytest.raises(RuntimeError, match='Runtime is closed'):
        rt.generate('Hi', max_new_tokens=1, stream=True)
    with pytest.raises(RuntimeError, match='Runtime is closed'):
        rt.prefill('Hi')
    with pytest.raises(RuntimeError, match='Runtime is closed'):
        rt.batch_generate(['Hi'], max_new_tokens=1)
    with pytest.raises(RuntimeError, match='Runtime is closed'):
        rt.encode('Hi')


def test_helpful_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match='model directory not found'):
        Runtime(model_dir=str(tmp_path / 'nope'))
    with pytest.raises(FileNotFoundError, match='build-cache') as ei:
        Runtime(model_dir=str(tmp_path))
    assert 'LUT_BITNET_CACHE_DIR' in str(ei.value)
    rt = Runtime(threads=6)
    try:
        with pytest.raises(ValueError, match='equal prompt token lengths'):
            rt.batch_generate(['Short', 'This prompt is a bit longer than the first one'], max_new_tokens=2)
        with pytest.raises(ValueError, match='empty'):
            rt.generate('', max_new_tokens=2, add_bos=False)
        with pytest.raises(ValueError, match='max_new_tokens'):
            rt.generate('hello', max_new_tokens=0)
        with pytest.raises(ValueError, match='threads'):
            rt.generate('hello', max_new_tokens=2, threads=32)
        with pytest.raises(ValueError, match='exceeds max positions'):
            rt.generate([1, 2, 3], max_new_tokens=5000, add_bos=False)
    finally:
        rt.close()
