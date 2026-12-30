"""BitNet-2B4T LUT runtime: ctypes engines + high-level Runtime (generate/prefill/batch)."""
import ctypes
import os
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Sequence, Union

import numpy as np

from ._dll import LutDLL
from ._model import (ST, Tokenizer, LutModel, resolve_model_dir, rope_tables, mem_info,
                     resolve_lm_head_dtype, get_lm_head_int8,
                     HIDDEN, INTER, N_LAYERS, N_HEADS, N_KV, HEAD_DIM, VOCAB, EPS, BOS, EOS,
                     MAX_POS, SECTIONS)


# --------------------------------------------------------------------------- low-level engine structs
class BitnetLayerC(ctypes.Structure):
    _fields_ = [('qkv_h', ctypes.c_void_p), ('o_h', ctypes.c_void_p),
                ('gu_h', ctypes.c_void_p), ('down_h', ctypes.c_void_p),
                ('in_norm', ctypes.c_void_p), ('post_norm', ctypes.c_void_p),
                ('attn_norm', ctypes.c_void_p), ('ffn_norm', ctypes.c_void_p),
                ('jk', ctypes.c_void_p), ('n_act', ctypes.c_int), ('n_res', ctypes.c_int),
                ('sc_qkv', ctypes.c_void_p), ('sc_o', ctypes.c_void_p),
                ('sc_gu', ctypes.c_void_p), ('sc_down', ctypes.c_void_p),
                ('kcache', ctypes.c_void_p), ('vcache', ctypes.c_void_p)]


def _build_layers_c(model, kcaches=None, vcaches=None):
    """BitnetLayerC array + keep-alive numpy list from a LutModel."""
    L = model.dll.lib
    layers_c = (BitnetLayerC * len(model.layer_ids))()
    keep = []
    for idx, li in enumerate(model.layer_ids):
        lay = model.layers[li]
        jk = lay['jk']
        jk_np = np.ascontiguousarray(jk, dtype=np.int32) if jk is not None else None
        n_act = int(lay['n_out'])
        n_res = int(len(jk_np)) if jk_np is not None else n_act
        sc = lay['sc_np']
        keep += [lay['in_norm'], lay['post_norm'], lay['attn_norm'], lay['ffn_norm'],
                 jk_np, sc['qkv'], sc['o'], sc['gu'], sc['down']]
        st = layers_c[idx]
        st.qkv_h = int(lay['qkv_h']); st.o_h = int(lay['o_h'])
        st.gu_h = int(lay['gu_h']); st.down_h = int(lay['down_h'])
        st.in_norm = lay['in_norm'].ctypes.data
        st.post_norm = lay['post_norm'].ctypes.data
        st.attn_norm = lay['attn_norm'].ctypes.data
        st.ffn_norm = lay['ffn_norm'].ctypes.data
        st.jk = 0 if jk_np is None else jk_np.ctypes.data
        st.n_act = n_act; st.n_res = n_res
        st.sc_qkv = sc['qkv'].ctypes.data; st.sc_o = sc['o'].ctypes.data
        st.sc_gu = sc['gu'].ctypes.data; st.sc_down = sc['down'].ctypes.data
        st.kcache = 0 if kcaches is None else kcaches[li].ctypes.data
        st.vcache = 0 if vcaches is None else vcaches[li].ctypes.data
    return layers_c, keep


class FastEngineC:
    """B=1 decode: one C call per token (30 layers + final norm + BF16 lm_head).

    Uses decode-mode LUT codes (k5/T8). pool_kernel='unroll' (default) or 'base'
    for A/B comparisons; omp=True selects the OpenMP (round-9 base) path.
    """

    def __init__(self, model, max_len=256, pool_kernel='unroll', lm_head_dtype=None):
        if max_len > MAX_POS:
            raise ValueError(f'max_len {max_len} exceeds model max positions {MAX_POS}')
        self.model = model
        self.L = model.dll.lib
        self.max_len = int(max_len)
        self.pool_kernel = pool_kernel
        self.lm_head_dtype = resolve_lm_head_dtype(lm_head_dtype)
        self._lm8 = get_lm_head_int8(model) if self.lm_head_dtype == 'int8' else None
        self.h = np.zeros(HIDDEN, dtype=np.float32)
        self.x = np.zeros(HIDDEN, dtype=np.float32)
        self.xff = np.zeros(INTER, dtype=np.float32)
        self.attn_out = np.zeros(HIDDEN, dtype=np.float32)
        self.logits = np.zeros(VOCAB, dtype=np.float32)
        self._ids = np.zeros(1, dtype=np.int32)
        self._emb = model.st.embed_u16()
        self._emb_ptr = self._emb.ctypes.data
        self.final_norm = np.ascontiguousarray(model.final_norm, dtype=np.float32)
        cos, sin = rope_tables(self.max_len)
        self.cos_np, self.sin_np = cos, sin
        self.kcache = {li: np.zeros((self.max_len, N_KV * HEAD_DIM), dtype=np.float32)
                       for li in model.layer_ids}
        self.vcache = {li: np.zeros((self.max_len, N_KV * HEAD_DIM), dtype=np.float32)
                       for li in model.layer_ids}
        self.attn_scratch = np.zeros(2 * (self.max_len + 2), dtype=np.float32)
        self._layers_c, self._keep = _build_layers_c(model, self.kcache, self.vcache)
        self._layers_ptr = ctypes.addressof(self._layers_c)

    def embed_token(self, token_id):
        self._ids[0] = int(token_id)
        self.L.bf16_rows_f32(self._emb_ptr, self._ids.ctypes.data, 1, HIDDEN, self.h.ctypes.data)

    def step_fused(self, token_id, pos, threads=6, do_lm_head=True, omp=False, pool_kernel=None):
        """Embed token_id, run all layers at position pos, optionally lm_head. Returns logits view.
        pool_kernel='unroll' (default) or 'base' overrides the engine default for A/B runs."""
        if not (0 <= pos < self.max_len):
            raise IndexError(f'pos {pos} outside KV cache (max_len={self.max_len})')
        self.embed_token(token_id)
        pk = pool_kernel or self.pool_kernel
        if self.lm_head_dtype == 'int8':
            if omp:
                raise ValueError('lm_head_dtype=int8 supports only the spin-pool path (omp=False)')
            self.L.bitnet_decode_step_pool_int8(
                self._layers_ptr, len(self.model.layer_ids), self.h.ctypes.data, int(pos),
                self.cos_np.ctypes.data + pos * HEAD_DIM * 4,
                self.sin_np.ctypes.data + pos * HEAD_DIM * 4,
                self.x.ctypes.data, self.xff.ctypes.data, self.attn_out.ctypes.data,
                self.attn_scratch.ctypes.data, HIDDEN, INTER, N_HEADS, N_KV, HEAD_DIM, EPS,
                self.final_norm.ctypes.data, self._lm8['q_ptr'], self._lm8['scales_ptr'], VOCAB,
                self.logits.ctypes.data, int(threads), int(bool(do_lm_head)))
            return self.logits
        if omp:
            fn = self.L.bitnet_decode_step
        elif pk == 'base':
            fn = self.L.bitnet_decode_step_pool_base
        else:
            fn = self.L.bitnet_decode_step_pool
        fn(self._layers_ptr, len(self.model.layer_ids), self.h.ctypes.data, int(pos),
           self.cos_np.ctypes.data + pos * HEAD_DIM * 4,
           self.sin_np.ctypes.data + pos * HEAD_DIM * 4,
           self.x.ctypes.data, self.xff.ctypes.data, self.attn_out.ctypes.data,
           self.attn_scratch.ctypes.data, HIDDEN, INTER, N_HEADS, N_KV, HEAD_DIM, EPS,
           self.final_norm.ctypes.data, self._emb_ptr, VOCAB, self.logits.ctypes.data,
           int(threads), int(bool(do_lm_head)))
        return self.logits


class PrefillEngineC:
    """Whole-prompt prefill (S rows, 30 layers, causal GQA attention, optional lm_head
    for the last row) in one C/OpenMP call. Uses prefill-mode LUT codes (k4/T4)."""

    def __init__(self, model, max_S=160, lm_head_dtype=None):
        max_S = int(max_S)
        if max_S > MAX_POS:
            raise ValueError(f'max_S {max_S} exceeds model max positions {MAX_POS}')
        self.model = model
        self.L = model.dll.lib
        self.max_S = max_S
        self.lm_head_dtype = resolve_lm_head_dtype(lm_head_dtype)
        self._lm8 = get_lm_head_int8(model) if self.lm_head_dtype == 'int8' else None
        self.h = np.zeros((max_S, HIDDEN), dtype=np.float32)
        self.x = np.zeros((max_S, HIDDEN), dtype=np.float32)
        self.xff = np.zeros((max_S, INTER), dtype=np.float32)
        self.attn_out = np.zeros((max_S, HIDDEN), dtype=np.float32)
        self.logits = np.zeros(VOCAB, dtype=np.float32)
        self._ids = np.zeros(max_S, dtype=np.int32)
        self._emb = model.st.embed_u16()
        self._emb_ptr = self._emb.ctypes.data
        self.final_norm = np.ascontiguousarray(model.final_norm, dtype=np.float32)
        self._layers_c, self._keep = _build_layers_c(model)
        self._layers_ptr = ctypes.addressof(self._layers_c)
        self.cos_np, self.sin_np = rope_tables(max_S)

    def prefill_ids(self, ids, threads=6, do_lm_head=True, prof=None):
        S = len(ids)
        if S < 1:
            raise ValueError('prompt must contain at least one token')
        if S > self.max_S:
            raise ValueError(f'prompt length {S} exceeds prefill capacity {self.max_S}')
        ids_np = np.ascontiguousarray(ids, dtype=np.int32)
        self.L.bf16_rows_f32(self._emb_ptr, ids_np.ctypes.data, S, HIDDEN, self.h.ctypes.data)
        pp = 0 if prof is None else prof.ctypes.data
        if self.lm_head_dtype == 'int8':
            self.L.bitnet_prefill_step_int8(
                self._layers_ptr, len(self.model.layer_ids), self.h.ctypes.data,
                int(S), self.cos_np.ctypes.data, self.sin_np.ctypes.data,
                self.x.ctypes.data, self.xff.ctypes.data, self.attn_out.ctypes.data,
                HIDDEN, INTER, N_HEADS, N_KV, HEAD_DIM, EPS,
                self.final_norm.ctypes.data, self._lm8['q_ptr'], self._lm8['scales_ptr'], VOCAB,
                self.logits.ctypes.data, int(threads), int(bool(do_lm_head)), pp)
        else:
            self.L.bitnet_prefill_step(self._layers_ptr, len(self.model.layer_ids), self.h.ctypes.data,
                                       int(S), self.cos_np.ctypes.data, self.sin_np.ctypes.data,
                                       self.x.ctypes.data, self.xff.ctypes.data, self.attn_out.ctypes.data,
                                       HIDDEN, INTER, N_HEADS, N_KV, HEAD_DIM, EPS,
                                       self.final_norm.ctypes.data, self._emb_ptr, VOCAB,
                                       self.logits.ctypes.data, int(threads), int(bool(do_lm_head)), pp)
        return self.h[:S].copy(), (self.logits.copy() if do_lm_head else None)


class BatchEngineC:
    """Batched decode B<=8 at a common position (prefill-mode LUT codes, per-seq KV cache).

    step(use_pool=True) uses the round-10 spin-pool path (4-lane LUT for B<=4, 8-lane
    for B=5..8); use_pool=False is the round-9 OpenMP reference. Both are bit-exact.
    """

    def __init__(self, model, max_len=64, Bmax=8, lm_head_dtype=None):
        if max_len > MAX_POS:
            raise ValueError(f'max_len {max_len} exceeds model max positions {MAX_POS}')
        self.model = model
        self.L = model.dll.lib
        self.max_len = int(max_len)
        self.Bmax = int(Bmax)
        self.lm_head_dtype = resolve_lm_head_dtype(lm_head_dtype)
        self._lm8 = get_lm_head_int8(model) if self.lm_head_dtype == 'int8' else None
        self.h = np.zeros((8, HIDDEN), dtype=np.float32)
        self.x = np.zeros((8, HIDDEN), dtype=np.float32)
        self.xff = np.zeros((8, INTER), dtype=np.float32)
        self.attn_out = np.zeros((8, HIDDEN), dtype=np.float32)
        self.logits = np.zeros((8, VOCAB), dtype=np.float32)
        self._ids = np.zeros(8, dtype=np.int32)
        self._emb = model.st.embed_u16()
        self._emb_ptr = self._emb.ctypes.data
        self.final_norm = np.ascontiguousarray(model.final_norm, dtype=np.float32)
        self.kcache = {li: np.zeros((Bmax, self.max_len, N_KV * HEAD_DIM), dtype=np.float32)
                       for li in model.layer_ids}
        self.vcache = {li: np.zeros((Bmax, self.max_len, N_KV * HEAD_DIM), dtype=np.float32)
                       for li in model.layer_ids}
        self._layers_c, self._keep = _build_layers_c(model, self.kcache, self.vcache)
        self._layers_ptr = ctypes.addressof(self._layers_c)
        self.cos_np, self.sin_np = rope_tables(self.max_len)

    def embed(self, ids_list):
        B = len(ids_list)
        self._ids[:B] = np.asarray(ids_list, dtype=np.int32)
        self.L.bf16_rows_f32(self._emb_ptr, self._ids.ctypes.data, B, HIDDEN, self.h.ctypes.data)

    def step(self, ids_list, pos, threads=6, do_lm_head=True, prof=None, use_pool=True,
             do_embed=True, pool_lanes8=False):
        B = len(ids_list)
        if not (1 <= B <= 8):
            raise ValueError(f'batch size must be 1..8, got {B}')
        if not (0 <= pos < self.max_len):
            raise IndexError(f'pos {pos} outside KV cache (max_len={self.max_len})')
        if do_embed:
            self.embed(ids_list)
        pp = 0 if prof is None else prof.ctypes.data
        cos_p = self.cos_np.ctypes.data + pos * HEAD_DIM * 4
        sin_p = self.sin_np.ctypes.data + pos * HEAD_DIM * 4
        if use_pool:
            if self.lm_head_dtype == 'int8':
                if pool_lanes8:
                    raise ValueError('lm_head_dtype=int8 does not support pool_lanes8=True')
                self.L.bitnet_batch_decode_step_pool_int8(
                    self._layers_ptr, len(self.model.layer_ids), self.h.ctypes.data,
                    int(pos), int(self.max_len), int(B), cos_p, sin_p,
                    self.x.ctypes.data, self.xff.ctypes.data, self.attn_out.ctypes.data,
                    HIDDEN, INTER, N_HEADS, N_KV, HEAD_DIM, EPS, self.final_norm.ctypes.data,
                    self._lm8['q_ptr'], self._lm8['scales_ptr'], VOCAB, self.logits.ctypes.data,
                    int(threads), int(bool(do_lm_head)), pp)
            else:
                fn = self.L.bitnet_batch_decode_step_pool8 if pool_lanes8 else self.L.bitnet_batch_decode_step_pool
                fn(
                    self._layers_ptr, len(self.model.layer_ids), self.h.ctypes.data,
                    int(pos), int(self.max_len), int(B), cos_p, sin_p,
                    self.x.ctypes.data, self.xff.ctypes.data, self.attn_out.ctypes.data,
                    HIDDEN, INTER, N_HEADS, N_KV, HEAD_DIM, EPS, self.final_norm.ctypes.data,
                    self._emb_ptr, VOCAB, self.logits.ctypes.data, int(threads), int(bool(do_lm_head)), pp)
        else:
            if self.lm_head_dtype == 'int8':
                raise ValueError('lm_head_dtype=int8 supports only the spin-pool path (use_pool=True)')
            self.L.bitnet_batch_decode_step(
                self._layers_ptr, len(self.model.layer_ids), self.h.ctypes.data,
                int(pos), int(self.max_len), int(B), cos_p, sin_p,
                self.x.ctypes.data, self.xff.ctypes.data, self.attn_out.ctypes.data,
                HIDDEN, INTER, N_HEADS, N_KV, HEAD_DIM, EPS, self.final_norm.ctypes.data,
                self._emb_ptr, VOCAB, self.logits.ctypes.data, int(threads), int(bool(do_lm_head)), pp)
        return self.logits[:B].copy()


# --------------------------------------------------------------------------- results / high-level runtime
@dataclass
class GenerationResult:
    prompt_ids: List[int]
    token_ids: List[int]
    text: str
    ms: float
    prefill_ms: float
    decode_ms: float
    ms_per_token: float
    tokens_per_s: float
    threads: int
    compiled: bool
    stop_reason: str = 'length'
    prompt_tokens: int = 0
    peak_rss_mb: float = -1.0

    def as_dict(self):
        return asdict(self)


@dataclass
class PrefillResult:
    tokens: int
    ms: float
    tokens_per_s: float
    threads: int
    compiled: bool
    hidden: np.ndarray = field(repr=False)
    logits: Optional[np.ndarray] = field(default=None, repr=False)

    def last_token_top5(self):
        if self.logits is None:
            raise ValueError('prefill was called with do_lm_head=False')
        idx = np.argsort(-self.logits)[:5]
        return [(int(i), float(self.logits[i])) for i in idx]


@dataclass
class BatchResult:
    results: List[dict]
    B: int
    threads: int
    compiled: bool
    ms: float
    ms_per_step: float
    tokens_per_s: float
    peak_rss_mb: float = -1.0

    def as_dict(self):
        d = asdict(self)
        return d


def _fmt_top5(logits):
    idx = np.argsort(-logits)[:5]
    return [(int(i), float(logits[i])) for i in idx]


class Runtime:
    """High-level BitNet-2B4T LUT runtime.

    Runtime(model_dir=None, compiled=False, threads=6, dll_path=None, max_len=128, add_bos=True,
            lm_head_dtype=None)
      - generate(prompt, max_new_tokens=32, ...)  greedy B=1 decode (spin pool + unrolled LUT)
      - prefill(prompt, ...)                       whole-prompt forward (hidden + last-token logits)
      - batch_generate(prompts, max_new_tokens=16, ...)  greedy B<=8 batched decode (equal prompt lengths)
    max_len preallocates the decode/batch KV cache (0.1465 MiB/token/lane; grows on demand).
    Prefill capacity is independent of max_len and grows to S (<= MAX_POS).
    Code caches are loaded from <cache_root>/lut_codes and built on first use if missing,
    where <cache_root> is LUT_BITNET_CACHE_DIR or <model_dir>.
    lm_head_dtype: 'bf16' (default, exact) or experimental 'int8' weight-only lm_head
    (also via env LUT_BITNET_LM_HEAD; quantized cache <cache_root>/lm_head_int8.bin).
    """

    def __init__(self, model_dir=None, compiled=False, threads=6, dll_path=None, max_len=128,
                 add_bos=True, verbose=False, lm_head_dtype=None):
        max_len = int(max_len)
        if not (1 <= max_len <= MAX_POS):
            raise ValueError(f'max_len must be in 1..{MAX_POS}, got {max_len}')
        self.model_dir = resolve_model_dir(model_dir)
        self.compiled = bool(compiled)
        self.default_threads = int(threads)
        self.max_len = max_len
        self.add_bos = bool(add_bos)
        self.verbose = verbose
        self.lm_head_dtype = resolve_lm_head_dtype(lm_head_dtype)
        self.dll = LutDLL(dll_path)
        self.st = ST(os.path.join(self.model_dir, 'model.safetensors'))
        self.tokenizer = Tokenizer(os.path.join(self.model_dir, 'tokenizer.json'))
        self._models = {}
        self._decode_engines = {}
        self._prefill_engines = {}
        self._batch_engines = {}
        self.closed = False

    # ---- model plumbing ---------------------------------------------------
    def _check_open(self):
        if self.closed:
            raise RuntimeError('Runtime is closed')

    def _get_model(self, mode, compiled):
        key = (mode, bool(compiled))
        if key not in self._models:
            if self.verbose:
                print(f'loading {mode} codes ({"compiled" if compiled else "full"})...', flush=True)
            self._models[key] = LutModel(self.dll, self.st, compiled=compiled, mode=mode,
                                         model_dir=self.model_dir, verbose=self.verbose)
        return self._models[key]

    def _get_decode_engine(self, compiled, need_len):
        if need_len > MAX_POS:
            raise ValueError(f'prompt + max_new_tokens = {need_len} exceeds max positions {MAX_POS}')
        cap = min(MAX_POS, max(self.max_len, need_len))
        ent = self._decode_engines.get(bool(compiled))
        if ent is not None and ent.max_len >= need_len:
            return ent
        if ent is not None:
            cap = max(cap, need_len)
        eng = FastEngineC(self._get_model('decode', compiled), max_len=cap,
                          lm_head_dtype=self.lm_head_dtype)
        self._decode_engines[bool(compiled)] = eng
        return eng

    def _get_prefill_engine(self, compiled, S):
        if S > MAX_POS:
            raise ValueError(f'prompt length {S} exceeds max positions {MAX_POS}')
        ent = self._prefill_engines.get(bool(compiled))
        if ent is not None and ent.max_S >= S:
            return ent
        cap = min(MAX_POS, max(160, S))
        eng = PrefillEngineC(self._get_model('prefill', compiled), max_S=cap,
                             lm_head_dtype=self.lm_head_dtype)
        self._prefill_engines[bool(compiled)] = eng
        return eng

    def _get_batch_engine(self, compiled, need_len):
        if need_len > MAX_POS:
            raise ValueError(f'prompts + max_new_tokens = {need_len} exceeds max positions {MAX_POS}')
        cap = min(MAX_POS, max(self.max_len, need_len))
        ent = self._batch_engines.get(bool(compiled))
        if ent is not None and ent.max_len >= need_len:
            return ent
        eng = BatchEngineC(self._get_model('prefill', compiled), max_len=cap,
                           lm_head_dtype=self.lm_head_dtype)
        self._batch_engines[bool(compiled)] = eng
        return eng

    def encode(self, prompt, add_bos=None):
        """str -> token ids (add_bos default = self.add_bos); sequence of ints -> list."""
        self._check_open()
        if isinstance(prompt, str):
            bos = self.add_bos if add_bos is None else bool(add_bos)
            ids = self.tokenizer.encode(prompt, add_special_tokens=bos)
        else:
            ids = [int(i) for i in prompt]
        if not ids:
            raise ValueError('prompt produced an empty token sequence')
        for i in ids:
            if not (0 <= i < VOCAB):
                raise ValueError(f'token id {i} outside vocabulary [0, {VOCAB})')
        return ids

    # ---- generation -------------------------------------------------------
    def _generate_events(self, prompt, max_new_tokens, threads, compiled, stop_on_eos, add_bos):
        """Generator: yields (index, token_id, text_piece); returns GenerationResult."""
        self._check_open()
        if max_new_tokens < 1:
            raise ValueError('max_new_tokens must be >= 1')
        ids = self.encode(prompt, add_bos=add_bos)
        P = len(ids)
        eng = self._get_decode_engine(compiled, P + max_new_tokens)
        t_all = time.perf_counter()
        t0 = t_all
        for p in range(P - 1):
            eng.step_fused(ids[p], p, threads=threads, do_lm_head=False)
        t_pre = time.perf_counter() - t0
        gen = []
        decoded_prev = ''
        stop_reason = 'length'
        t_dec0 = time.perf_counter()
        tok_in = ids[-1]
        for i in range(max_new_tokens):
            self._check_open()
            logits = eng.step_fused(tok_in, P - 1 + i, threads=threads, do_lm_head=True)
            tok = int(np.argmax(logits))
            gen.append(tok)
            full = self.tokenizer.decode(gen, skip_special_tokens=True)
            piece = full[len(decoded_prev):]
            decoded_prev = full
            yield i, tok, piece
            if stop_on_eos and tok == EOS:
                stop_reason = 'eos'
                break
            tok_in = tok
        t_dec = time.perf_counter() - t_dec0
        ms = (time.perf_counter() - t_all) * 1000.0
        n = len(gen)
        return GenerationResult(
            prompt_ids=ids, token_ids=gen, text=decoded_prev, ms=ms,
            prefill_ms=t_pre * 1000.0, decode_ms=t_dec * 1000.0,
            ms_per_token=(t_dec * 1000.0 / n) if n else 0.0,
            tokens_per_s=(n / t_dec) if t_dec > 0 else 0.0,
            threads=int(threads), compiled=bool(compiled), stop_reason=stop_reason,
            prompt_tokens=P, peak_rss_mb=mem_info()['peak_working_set_mb'])

    def generate(self, prompt, max_new_tokens=32, *, threads=None, compiled=None, stream=False,
                 stop_on_eos=True, add_bos=None, on_token=None):
        """Greedy generation from a text prompt or token ids.

        Returns GenerationResult, or, with stream=True and on_token=None, a generator
        yielding (index, token_id, text_piece) whose return value is the GenerationResult.
        With stream=True and on_token=callable, the callback receives (index, token_id, piece)
        and the GenerationResult is returned directly.
        """
        self._check_open()
        threads = self.default_threads if threads is None else int(threads)
        compiled = self.compiled if compiled is None else bool(compiled)
        if threads < 1 or threads > 16:
            raise ValueError('threads must be in 1..16 (pool limit); 6 or 12 recommended')
        gen = self._generate_events(prompt, int(max_new_tokens), threads, compiled, stop_on_eos, add_bos)
        if stream and on_token is None:
            return gen
        result = None
        while True:
            try:
                ev = next(gen)
            except StopIteration as e:
                result = e.value
                break
            if on_token is not None:
                on_token(*ev)
        return result

    # ---- prefill ----------------------------------------------------------
    def prefill(self, prompt, *, threads=None, compiled=None, do_lm_head=True, add_bos=None):
        """Whole-prompt forward. Returns PrefillResult(hidden [S,H], logits [V] of last token)."""
        self._check_open()
        threads = self.default_threads if threads is None else int(threads)
        compiled = self.compiled if compiled is None else bool(compiled)
        ids = self.encode(prompt, add_bos=add_bos)
        S = len(ids)
        eng = self._get_prefill_engine(compiled, S)
        t0 = time.perf_counter()
        h, logits = eng.prefill_ids(ids, threads=threads, do_lm_head=do_lm_head)
        dt = time.perf_counter() - t0
        return PrefillResult(tokens=S, ms=dt * 1000.0, tokens_per_s=S / dt, threads=threads,
                             compiled=compiled, hidden=h, logits=logits)

    # ---- batched generation ----------------------------------------------
    def batch_generate(self, prompts, max_new_tokens=16, *, threads=None, compiled=None,
                       stop_on_eos=True, add_bos=None, use_pool=True):
        """Greedy generation for 1..8 sequences decoded in lockstep (same position).

        All prompts must have the same token length (the batch kernel has a single shared
        position, no per-sequence attention mask). Returns BatchResult.
        """
        self._check_open()
        if not (1 <= len(prompts) <= 8):
            raise ValueError('batch_generate supports 1..8 prompts')
        if max_new_tokens < 1:
            raise ValueError('max_new_tokens must be >= 1')
        threads = self.default_threads if threads is None else int(threads)
        compiled = self.compiled if compiled is None else bool(compiled)
        ids_list = [self.encode(p, add_bos=add_bos) for p in prompts]
        lens = [len(x) for x in ids_list]
        if len(set(lens)) != 1:
            raise ValueError(
                f'batch_generate needs equal prompt token lengths, got {lens}. '
                f'Pad prompts to a common length yourself or call generate() per prompt.')
        P, B = lens[0], len(ids_list)
        eng = self._get_batch_engine(compiled, P + max_new_tokens)
        t_all = time.perf_counter()
        cur = [ids[0] for ids in ids_list]
        for p in range(P - 1):
            eng.step(cur, p, threads=threads, do_lm_head=False, use_pool=use_pool)
            cur = [ids[p + 1] for ids in ids_list]
        lg = eng.step(cur, P - 1, threads=threads, do_lm_head=True, use_pool=use_pool)
        gen = [[int(v) for v in np.argmax(lg, axis=1)]]
        for i in range(1, max_new_tokens):
            cur = [gen[-1][b] for b in range(B)]
            if stop_on_eos and all(tok == EOS for tok in cur):
                break
            lg = eng.step(cur, P - 1 + i, threads=threads, do_lm_head=True, use_pool=use_pool)
            gen.append([int(v) for v in np.argmax(lg, axis=1)])
        gen_by_seq = [[gen[s][b] for s in range(len(gen))] for b in range(B)]
        ms = (time.perf_counter() - t_all) * 1000.0
        nsteps = len(gen)
        results = []
        for b in range(B):
            toks = gen_by_seq[b]
            if stop_on_eos and EOS in toks:
                toks = toks[:toks.index(EOS) + 1]
            results.append({'prompt_ids': ids_list[b], 'token_ids': toks,
                            'text': self.tokenizer.decode(toks, skip_special_tokens=True)})
        total_new = sum(len(r['token_ids']) for r in results)
        return BatchResult(results=results, B=B, threads=threads, compiled=compiled, ms=ms,
                           ms_per_step=ms / nsteps, tokens_per_s=total_new / (ms / 1000.0),
                           peak_rss_mb=mem_info()['peak_working_set_mb'])

    # ---- misc -------------------------------------------------------------
    def rss_mb(self):
        return mem_info()['working_set_mb']

    def close(self):
        if self.closed:
            return
        self._decode_engines.clear()
        self._prefill_engines.clear()
        self._batch_engines.clear()
        self._models.clear()
        self.dll.destroy()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
