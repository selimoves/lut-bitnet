"""ctypes bindings for build/bitnet_lut.dll (Windows) or build/bitnet_lut.so (Linux), from csrc/bitnet_lut.c."""
import ctypes
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_NAME = 'bitnet_lut.dll' if sys.platform == 'win32' else 'bitnet_lut.so'
DEFAULT_DLL = os.path.join(_HERE, '..', 'build', _LIB_NAME)
# Active LutDLL instances per normalized library path; the C spin-pool is per library.
_ACTIVE_BY_PATH = {}


def find_dll(path=None):
    cand = path or os.environ.get('LUT_BITNET_DLL') or DEFAULT_DLL
    cand = os.path.abspath(cand)
    if not os.path.exists(cand):
        if sys.platform == 'win32':
            hint = ('Install MSYS2 UCRT64 GCC, then run: python build.py  (from the repo root), '
                    'or set LUT_BITNET_DLL.')
        else:
            hint = ('Install gcc (e.g. sudo apt-get install -y gcc), then run: python build.py  '
                    '(from the repo root), or set LUT_BITNET_DLL.')
        raise FileNotFoundError(
            f'BitNet LUT core not found: {cand}\nBuild it first: {hint}')
    return cand


class LutDLL:
    def __init__(self, path=None):
        self.path = find_dll(path)
        self.lib = ctypes.CDLL(self.path)
        L = self.lib
        P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        # group API
        L.lut_group_create.restype = P
        L.lut_group_create.argtypes = [I, I, ctypes.POINTER(I), ctypes.POINTER(P), I]
        L.lut_group_create_codes.restype = P
        L.lut_group_create_codes.argtypes = [I, I, ctypes.POINTER(I), ctypes.POINTER(P), I]
        L.lut_group_codes.restype = P
        L.lut_group_codes.argtypes = [P, I]
        L.lut_group_free.argtypes = [P]
        L.lut_group_fwd_b1.argtypes = [P, P]
        L.lut_group_fwd_b8.argtypes = [P, P, I]
        L.lut_group_fwd_b1_mt.argtypes = [P, P, P, I]
        L.lut_group_fwd_b8_mt.argtypes = [P, P, I, P, I]
        L.lut_group_fwd_b8_rows_mt.argtypes = [P, P, I, P, I]
        L.lut_group_reserve.argtypes = [P, I]
        L.lut_group_rows.argtypes = [P, I]
        L.lut_group_rows.restype = I
        L.lut_group_ntiles.argtypes = [P]
        L.lut_group_ntiles.restype = I
        L.lut_group_code_bytes.argtypes = [P]
        L.lut_group_code_bytes.restype = ctypes.c_longlong
        L.lut_group_y.restype = P
        L.lut_group_y.argtypes = [P, I]
        # ops
        L.rmsnorm_f32.argtypes = [P, P, P, I, F, I]
        L.rmsnorm_rows_f32.argtypes = [P, P, P, I, I, F, I]
        L.relu2_subnorm_f32.argtypes = [P, P, P, P, I, I, I, F, P, I]
        L.relu2_subnorm_rows_f32.argtypes = [P, P, P, P, I, I, I, I, F, P, I, I]
        L.add_inplace_f32.argtypes = [P, P, I, I]
        L.add_rows_f32.argtypes = [P, P, I, I, I]
        L.bf16_rows_f32.argtypes = [P, P, I, I, P]
        L.rope_attn_decode_f32.argtypes = [P, P, P, P, P, I, P, P, P, I, I, I, F, I]
        L.rope_attn_decode_batch_f32.argtypes = [P, P, P, P, P, I, I, P, P, P, I, I, I, I, F, I]
        L.rope_attn_prefill_f32.argtypes = [P, P, P, P, I, P, P, I, I, I, F, I]
        L.bf16_gemv_f32.argtypes = [P, P, P, I, I, I]
        L.bf16_gemm_f32.argtypes = [P, P, P, I, I, I, I]
        L.int8_gemv_f32.argtypes = [P, P, P, P, I, I, I]
        L.int8_gemm_f32.argtypes = [P, P, P, P, I, I, I, I]
        L.bitnet_omp_max_threads.restype = I
        # fused steps
        L.bitnet_decode_step.argtypes = [P, I, P, I, P, P, P, P, P, P, I, I, I, I, I, F, P, P, I, P, I, I]
        L.bitnet_prefill_step.argtypes = [P, I, P, I, P, P, P, P, P, I, I, I, I, I, F, P, P, I, P, I, I, P]
        L.bitnet_batch_decode_step.argtypes = [P, I, P, I, I, I, P, P, P, P, P, I, I, I, I, I, F, P, P, I, P, I, I, P]
        L.bitnet_pool_init.argtypes = [I]
        L.bitnet_pool_free.argtypes = []
        L.bitnet_decode_step_pool.argtypes = [P, I, P, I, P, P, P, P, P, P, I, I, I, I, I, F, P, P, I, P, I, I]
        # round-10 entry points
        L.bitnet_decode_step_pool_base.argtypes = [P, I, P, I, P, P, P, P, P, P, I, I, I, I, I, F, P, P, I, P, I, I]
        L.bitnet_batch_decode_step_pool.argtypes = [P, I, P, I, I, I, P, P, P, P, P, I, I, I, I, I, F, P, P, I, P, I, I, P]
        L.bitnet_batch_decode_step_pool8.argtypes = [P, I, P, I, I, I, P, P, P, P, P, I, I, I, I, I, F, P, P, I, P, I, I, P]
        L.bitnet_decode_step_pool_int8.argtypes = [P, I, P, I, P, P, P, P, P, P, I, I, I, I, I, F, P, P, P, I, P, I, I]
        L.bitnet_prefill_step_int8.argtypes = [P, I, P, I, P, P, P, P, P, I, I, I, I, I, F, P, P, P, I, P, I, I, P]
        L.bitnet_batch_decode_step_pool_int8.argtypes = [P, I, P, I, I, I, P, P, P, P, P, I, I, I, I, I, F, P, P, P, I, P, I, I, P]
        self.handles = []
        self._key = os.path.normcase(os.path.realpath(os.path.abspath(self.path)))
        self._destroyed = False
        _ACTIVE_BY_PATH[self._key] = _ACTIVE_BY_PATH.get(self._key, 0) + 1

    def destroy(self):
        if self._destroyed:
            return
        self._destroyed = True
        for h in self.handles:
            self.lib.lut_group_free(h)
        self.handles = []
        left = _ACTIVE_BY_PATH.get(self._key, 0) - 1
        if left <= 0:
            _ACTIVE_BY_PATH.pop(self._key, None)
            self.lib.bitnet_pool_free()
        else:
            _ACTIVE_BY_PATH[self._key] = left

    # ---- groups -----------------------------------------------------------
    def create_group(self, ws, K, mode):
        for w in ws:
            if w.dtype != np.int8 or not w.flags['C_CONTIGUOUS'] or w.shape[1] != K:
                raise ValueError('weights must be contiguous int8 [rows, K] arrays')
        M = len(ws)
        rows_c = (ctypes.c_int * M)(*[int(w.shape[0]) for w in ws])
        ptrs = (ctypes.c_void_p * M)(*[w.ctypes.data for w in ws])
        h = self.lib.lut_group_create(M, K, rows_c, ptrs, int(mode))
        if not h:
            raise RuntimeError('lut_group_create failed')
        self.handles.append(h)
        return h

    def create_group_codes(self, rows, codes, K, mode):
        for c in codes:
            if c.dtype != np.uint8 or not c.flags['C_CONTIGUOUS']:
                raise ValueError('codes must be contiguous uint8 arrays')
        M = len(codes)
        rows_c = (ctypes.c_int * M)(*[int(r) for r in rows])
        ptrs = (ctypes.c_void_p * M)(*[c.ctypes.data for c in codes])
        h = self.lib.lut_group_create_codes(M, K, rows_c, ptrs, int(mode))
        if not h:
            raise RuntimeError('lut_group_create_codes failed')
        self.handles.append(h)
        return h

    def codes_array(self, h, m, rows, mode):
        nt = int(self.lib.lut_group_ntiles(h))
        T = 8 if mode == 0 else 4
        n = nt * int(rows) * T
        ptr = self.lib.lut_group_codes(h, m)
        return np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_ubyte)), shape=(n,))

    def code_bytes(self, h):
        return int(self.lib.lut_group_code_bytes(h))
