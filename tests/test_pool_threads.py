"""Variable spin-pool thread counts in one process (slow; skipped without the model)."""
import os

import pytest

from lut_bitnet import Runtime
from lut_bitnet._model import default_model_dir


def _model_available():
    d = os.environ.get('LUT_BITNET_MODEL_DIR') or default_model_dir()
    return all(os.path.exists(os.path.join(d, p)) for p in ('model.safetensors', 'tokenizer.json'))


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _model_available(), reason='BitNet model not available'),
]


def test_close_second_runtime_keeps_first_pool():
    r1 = Runtime(threads=2)
    r2 = None
    try:
        ref = list(r1.generate('The capital of France is', max_new_tokens=2,
                               threads=2, add_bos=True).token_ids)
        r2 = Runtime(threads=2)
        r2.close()
        got = list(r1.generate('The capital of France is', max_new_tokens=2,
                               threads=2, add_bos=True).token_ids)
        assert got == ref, (ref, got)
    finally:
        if r2 is not None:
            r2.close()
        r1.close()


def test_variable_pool_threads_greedy_deterministic():
    rt = Runtime(threads=12)
    try:
        outs = []
        for t in [12, 6, 12, 6, 12]:
            res = rt.generate('The capital of France is', max_new_tokens=8, threads=t, add_bos=True)
            outs.append(list(res.token_ids))
        assert all(o == outs[0] for o in outs), outs
    finally:
        rt.close()
