"""lut_bitnet — BitNet-2B4T exact FP32-LUT CPU runtime (round 10 package).

Quick start (from 03_runtime/):
    python build.py                      # compile C core -> build/bitnet_lut.dll
    python -m lut_bitnet build-cache     # warm lut_codes caches (if missing)
    python -m lut_bitnet selftest        # correctness checks
    python -m lut_bitnet generate "The capital of France is" -n 16

Python:
    from lut_bitnet import Runtime
    with Runtime(threads=6) as rt:
        res = rt.generate("The capital of France is", max_new_tokens=16)
        print(res.text, res.ms_per_token)
"""
from .engine import (Runtime, GenerationResult, PrefillResult, BatchResult,
                     FastEngineC, PrefillEngineC, BatchEngineC)
from ._model import (LutModel, ST, Tokenizer, build_cache, mem_info, rope_tables,
                     HIDDEN, INTER, N_LAYERS, N_HEADS, N_KV, HEAD_DIM, VOCAB, EPS, BOS, EOS,
                     MAT_KINDS, NORM_NAMES, SECTIONS)
from ._dll import LutDLL, find_dll

__all__ = [
    'Runtime', 'GenerationResult', 'PrefillResult', 'BatchResult',
    'FastEngineC', 'PrefillEngineC', 'BatchEngineC', 'LutDLL', 'LutModel', 'ST', 'Tokenizer',
    'build_cache', 'benchmark', 'run_selftest', 'find_dll', 'mem_info', 'rope_tables',
    'HIDDEN', 'INTER', 'N_LAYERS', 'N_HEADS', 'N_KV', 'HEAD_DIM', 'VOCAB', 'EPS', 'BOS', 'EOS',
]
__version__ = '0.1.1'


def benchmark(*args, **kwargs):
    """Lazy import to keep `import lut_bitnet` light."""
    from .bench import benchmark as _benchmark
    return _benchmark(*args, **kwargs)


def run_selftest(*args, **kwargs):
    from .selftest import run_selftest as _run
    return _run(*args, **kwargs)
