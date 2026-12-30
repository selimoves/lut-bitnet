"""Service contract tests without a model: selftest exit code, explicit validation,
prefix-template payloads."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SERVICE_DIR = os.path.join(ROOT, 'service')
for _p in (ROOT, SERVICE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import service as sv  # noqa: E402

r9 = sv.r9


def test_selftest_exit_false(monkeypatch):
    monkeypatch.setattr(sv, 'cmd_selftest', lambda args: False)
    monkeypatch.setattr(sys, 'argv', ['service.py', 'selftest'])
    assert sv.main() == 1


def test_selftest_exit_true(monkeypatch):
    monkeypatch.setattr(sv, 'cmd_selftest', lambda args: True)
    monkeypatch.setattr(sys, 'argv', ['service.py', 'selftest'])
    assert sv.main() == 0


def _dummy_engine(max_S=4, cap=8, max_slots=2):
    eng = sv.SvcEngine.__new__(sv.SvcEngine)
    eng.max_S = max_S
    eng.cap = cap
    eng.max_slots = max_slots
    eng.kv_dtype = 'fp32'
    eng.nl = 2
    eng.kv = np.zeros((max_slots, eng.nl, 2, cap, sv.KV_ROW), dtype=np.float32)
    return eng


def test_svc_engine_init_validation(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError('loaded')

    monkeypatch.setattr(sv, 'build_service_dll', _boom)
    monkeypatch.setattr(sv.r9, 'ST', _boom)
    monkeypatch.setattr(sv.r9, 'LutDLL', _boom)
    with pytest.raises(ValueError):
        sv.SvcEngine(kv_dtype='fp16')
    with pytest.raises(ValueError):
        sv.SvcEngine(max_S=0)
    with pytest.raises(ValueError):
        sv.SvcEngine(max_slots=9)
    with pytest.raises(ValueError):
        sv.SvcEngine(cap=0)
    with pytest.raises(ValueError, match='1..4096'):
        sv.SvcEngine(cap=r9.MAX_POS + 1)
    for good in (1, r9.MAX_POS):
        with pytest.raises(AssertionError, match='loaded'):
            sv.SvcEngine(cap=good)


def test_b1_fast_stream_decode_step_pos_validation():
    b1 = sv.B1FastStream.__new__(sv.B1FastStream)
    b1.eng = _dummy_engine(cap=8)
    b1.pool_ready = False
    with pytest.raises(ValueError, match='pos must be in 0..7'):
        b1.decode_step(1, 8, 1)
    with pytest.raises(ValueError, match='pos must be in 0..7'):
        b1.decode_step(1, -1, 1)


def test_svc_engine_prefill_validation():
    eng = _dummy_engine()
    with pytest.raises(ValueError):
        eng.prefill(0, list(range(5)), 0, 1)
    with pytest.raises(ValueError):
        eng.prefill(2, [1], 0, 1)
    with pytest.raises(ValueError):
        eng.prefill(None, [1], 0, 1)
    with pytest.raises(ValueError):
        eng.prefill(True, [1], 0, 1)
    with pytest.raises(ValueError):
        eng.prefill(0, [1], -1, 1)
    with pytest.raises(ValueError):
        eng.prefill(0, [1], 8, 1)
    with pytest.raises(ValueError):
        eng.prefill(0, [r9.VOCAB], 0, 1)
    with pytest.raises(ValueError):
        eng.prefill(0, [], 0, 1)


def test_svc_engine_decode_batch_validation():
    eng = _dummy_engine()
    with pytest.raises(ValueError):
        eng.decode_batch([0, 1], [0], [1, 2], 1)
    with pytest.raises(ValueError):
        eng.decode_batch([0], [8], [1], 1)
    with pytest.raises(ValueError):
        eng.decode_batch([2], [0], [1], 1)
    with pytest.raises(ValueError):
        eng.decode_batch([0], [0], [r9.VOCAB], 1)


def test_svc_engine_copy_blocks_in_validation():
    eng = _dummy_engine()
    good = np.zeros((eng.nl, 2, sv.BLOCK, sv.KV_ROW), dtype=np.float32)
    bad_shape = np.zeros((eng.nl, 2, sv.BLOCK, sv.KV_ROW + 1), dtype=np.float32)
    bad_dtype = np.zeros((eng.nl, 2, sv.BLOCK, sv.KV_ROW), dtype=np.uint16)
    with pytest.raises(ValueError):
        eng.copy_blocks_in(0, None)
    with pytest.raises(ValueError):
        eng.copy_blocks_in(0, object())
    with pytest.raises(ValueError):
        eng.copy_blocks_in(0, [None])
    with pytest.raises(ValueError):
        eng.copy_blocks_in(0, [bad_shape])
    with pytest.raises(ValueError):
        eng.copy_blocks_in(0, [bad_dtype])
    with pytest.raises(ValueError):
        eng.copy_blocks_in(0, [object()])
    with pytest.raises(ValueError):
        eng.copy_blocks_in(0, [good] * 2)
    with pytest.raises(ValueError):
        eng.copy_blocks_in(2, [good])
    with pytest.raises(ValueError):
        eng.copy_blocks_in(None, [])
    with pytest.raises(ValueError):
        eng.copy_blocks_in(True, [])


def test_svc_engine_slot_validation_all_methods():
    eng = _dummy_engine()
    with pytest.raises(ValueError):
        eng.decode_batch([None], [0], [1], 1)
    with pytest.raises(ValueError):
        eng.decode_batch([True], [0], [1], 1)
    r = eng._check_slot(np.int64(1))
    assert r == 1 and type(r) is int
    assert eng._check_slot(0) == 0
    for bad in (1.5, '0'):
        with pytest.raises(ValueError):
            eng._check_slot(bad)
    eng2 = _dummy_engine(max_S=16, cap=16, max_slots=2)
    good = np.zeros((eng2.nl, 2, sv.BLOCK, sv.KV_ROW), dtype=np.float32)
    eng2.copy_blocks_in(np.int64(1), [good])


def test_run_schedule_svc_validation(monkeypatch):
    eng = _dummy_engine()
    with pytest.raises(ValueError):
        sv.run_schedule_svc(eng, [[1]], [1], policy='bad', batch_cap=2)
    with pytest.raises(ValueError):
        sv.run_schedule_svc(eng, [[1]], [1], admit_order='random', batch_cap=2)
    with pytest.raises(ValueError):
        sv.run_schedule_svc(eng, [], [], batch_cap=2)
    with pytest.raises(ValueError):
        sv.run_schedule_svc(eng, [[1]], [1, 2], batch_cap=2)
    with pytest.raises(ValueError):
        sv.run_schedule_svc(eng, [[1]], [0], batch_cap=2)
    with pytest.raises(ValueError):
        sv.run_schedule_svc(eng, [[1, 2, 3, 4, 5]], [1], batch_cap=2)
    with pytest.raises(ValueError):
        sv.run_schedule_svc(eng, [[1]], [1], batch_cap=3)
    with pytest.raises(ValueError):
        sv.run_schedule_svc(eng, [[r9.VOCAB]], [1], batch_cap=2)

    def _stop():
        raise RuntimeError('reached-mem_info')

    monkeypatch.setattr(sv.r9, 'mem_info', _stop)
    with pytest.raises(RuntimeError, match='reached-mem_info'):
        sv.run_schedule_svc(eng, [[1]], [1], batch_cap=2)


def test_prefix_template_payloads():
    tpl = dict(sv.PrefixKVCache().chain([7] * 16))
    sentinel = object()
    payload_map = {k: sentinel for k in tpl}
    pc = sv.PrefixKVCache(template=tpl, template_payloads=payload_map)
    payload_map.clear()
    hb, payloads = pc.lookup([7] * 16)
    assert hb == 1 and payloads == [sentinel]
    hb2, payloads2 = sv.PrefixKVCache(template=tpl).lookup([7] * 16)
    assert hb2 == 1 and payloads2 == [None]


def test_scheduler_template_without_payload_raises():
    tpl = dict(sv.PrefixKVCache().chain([7] * 16))
    pc = sv.PrefixKVCache(template=tpl)
    eng = _dummy_engine(max_S=48, cap=64)
    prompt = [7] * 16 + [1] * 16
    with pytest.raises(ValueError, match='prefix template block has no KV payload'):
        sv.run_schedule_svc(eng, [prompt], [1], batch_cap=2, cache=pc)
