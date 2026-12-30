import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME_DIR = os.path.dirname(HERE)
if RUNTIME_DIR not in sys.path:
    sys.path.insert(0, RUNTIME_DIR)

from lut_bitnet import Runtime  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: long-context model tests (tens of seconds)')


@pytest.fixture(scope='module')
def rt():
    r = Runtime(threads=6)
    yield r
    r.close()


def _equal6(rt):
    prompts = []
    for p in ['The capital of France is', 'A quick brown fox jumps over',
              'In the beginning God created the', 'Quantum mechanics is a theory',
              'The quick brown fox jumps over', 'Once upon a time there was a',
              'Machine learning models are trained', 'The weather today is very nice']:
        x = rt.encode(p, add_bos=False)
        prompts.append((x + [13] * 6)[:6])
    return prompts


@pytest.fixture(scope='module')
def batch_ids(rt):
    return _equal6(rt)
