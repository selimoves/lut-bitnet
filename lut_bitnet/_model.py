"""BitNet-2B4T constants, safetensors access, tokenizer and LUT code cache (numpy only)."""
import ctypes
import json
import math
import os
import struct
import time

import numpy as np

# Model geometry (BitNet-2B4T, 30 layers, GQA 20/5, ReLU^2).
HIDDEN = 2560
INTER = 6912
N_LAYERS = 30
N_HEADS = 20
N_KV = 5
HEAD_DIM = 128
GQA = N_HEADS // N_KV
VOCAB = 128256
EPS = 1e-5
ROPE_THETA = 500000.0
BOS = 128000
EOS = 128001
MAX_POS = 4096

MAT_KINDS = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
             'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
SHORT = {'self_attn.q_proj': 'q', 'self_attn.k_proj': 'k', 'self_attn.v_proj': 'v',
         'self_attn.o_proj': 'o', 'mlp.gate_proj': 'gate', 'mlp.up_proj': 'up',
         'mlp.down_proj': 'down'}
NORM_NAMES = ['input_layernorm', 'post_attention_layernorm',
              'self_attn.attn_sub_norm', 'mlp.ffn_sub_norm']
SECTIONS = ['embed', 'qkv_lut', 'attn', 'o_lut', 'gate_up_lut', 'norms_relu2', 'down_lut', 'lm_head']
REQUIRED_FILES = ['tokenizer.json', 'model.safetensors']


def default_model_dir():
    env = os.environ.get('LUT_BITNET_MODEL_DIR')
    if env:
        return os.path.abspath(env)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    return os.path.join(root, 'models', '_cache', 'bitnet-2b4t')


def resolve_model_dir(model_dir=None):
    d = os.path.abspath(model_dir or default_model_dir())
    if not os.path.isdir(d):
        raise FileNotFoundError(
            f'model directory not found: {d}\n'
            f'Set LUT_BITNET_MODEL_DIR (or pass model_dir=...) to a directory with '
            f'model.safetensors and tokenizer.json; set LUT_BITNET_CACHE_DIR to a writable '
            f'directory for caches (lut_codes, lm_head_int8.bin) when the model directory is read-only.')
    missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(d, f))]
    if missing:
        raise FileNotFoundError(
            f'{d} is missing {missing}. Run `python -m lut_bitnet build-cache --model-dir {d}` '
            f'after placing model.safetensors and tokenizer.json there; set LUT_BITNET_CACHE_DIR '
            f'to a writable directory for caches (lut_codes, lm_head_int8.bin) if the model '
            f'directory is read-only.')
    return d


class ST:
    """Read-only safetensors accessor (header + memmap data)."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.meta = json.loads(self.f.read(n))
        self.meta.pop('__metadata__', None)
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode='r', offset=self.base)

    def arr(self, name, dtype):
        m = self.meta[name]
        a, b = m['data_offsets']
        return self.mm[a:b].view(dtype).reshape(m['shape'])

    def u8(self, name):
        return self.arr(name, np.uint8)

    def bf16(self, name):
        a = self.arr(name, np.uint16)
        return (a.astype(np.uint32) << 16).view(np.float32).copy()

    def embed_rows(self, ids):
        V = self.meta['model.embed_tokens.weight']['shape'][0]
        arr = self.arr('model.embed_tokens.weight', np.uint16).reshape(V, HIDDEN)
        rows = np.array(arr[np.asarray(ids)], dtype=np.uint16)
        return (rows.astype(np.uint32) << 16).view(np.float32).copy()

    def embed_u16(self):
        """Zero-copy uint16 view of the mmapped tied embedding / lm_head (657 MiB)."""
        if not hasattr(self, '_emb_u16'):
            V = self.meta['model.embed_tokens.weight']['shape'][0]
            self._emb_u16 = self.arr('model.embed_tokens.weight', np.uint16).reshape(V, HIDDEN)
        return self._emb_u16


class Tokenizer:
    """Thin wrapper over tokenizer.json (needs the `tokenizers` package)."""

    def __init__(self, path):
        try:
            from tokenizers import Tokenizer as HFTokenizer
        except ImportError as e:
            raise ImportError('tokenizers is required for text prompts: pip install tokenizers') from e
        self._tk = HFTokenizer.from_file(path)
        if not hasattr(self._tk, 'encode'):
            import tokenizers
            raise RuntimeError(
                f'tokenizers {getattr(tokenizers, "__version__", "?")} has no Tokenizer.encode; '
                'install tokenizers<1: pip install "tokenizers<1"')
        self.bos_token_id = BOS
        self.eos_token_id = EOS

    def encode(self, text, add_special_tokens=False):
        return [int(i) for i in self._tk.encode(text, add_special_tokens=add_special_tokens).ids]

    def decode(self, ids, skip_special_tokens=True):
        return self._tk.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)


def rope_tables(max_pos=512):
    """cos/sin [max_pos, HEAD_DIM] fp32, same layout as round 9 (freqs duplicated)."""
    inv_freq = 1.0 / np.power(np.float32(ROPE_THETA),
                              np.arange(0, HEAD_DIM, 2, dtype=np.float32) / np.float32(HEAD_DIM)).astype(np.float32)
    pos = np.arange(max_pos, dtype=np.float32)
    freqs = np.outer(pos, inv_freq).astype(np.float32)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return (np.ascontiguousarray(np.cos(emb), dtype=np.float32),
            np.ascontiguousarray(np.sin(emb), dtype=np.float32))


def mem_info():
    """Working set / peak working set in MiB (Windows); -1 fields elsewhere."""
    if os.name != 'nt':
        return {'working_set_mb': -1.0, 'peak_working_set_mb': -1.0}
    try:
        class PMC(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return {'working_set_mb': round(pmc.WorkingSetSize / 2 ** 20, 1),
                'peak_working_set_mb': round(pmc.PeakWorkingSetSize / 2 ** 20, 1)}
    except Exception:
        return {'working_set_mb': -1.0, 'peak_working_set_mb': -1.0}


def unpack_trit_i8(u8):
    """U8 [R/4, C] packed ternary -> int8 [R, C] in {-1,0,+1}."""
    R4, C = u8.shape
    out = np.empty((4, R4, C), dtype=np.int8)
    for k in range(4):
        codes = (u8 >> (2 * k)) & 3
        if (codes == 3).any():
            raise ValueError('packed ternary code 3 is invalid')
        np.subtract(codes, 1, out=out[k], casting='unsafe')
    return out.reshape(R4 * 4, C)


def zero_rows_u8(u8):
    """Logical rows (order k*R4+r) that are all-zero trits, straight from packed U8."""
    R4, C = u8.shape
    z = np.empty((4, R4), dtype=bool)
    for k in range(4):
        m = (3 << (2 * k)) & 0xFF
        v = (1 << (2 * k)) & 0xFF
        z[k] = ((u8 & m) == v).all(axis=1)
    return z.reshape(4 * R4)


def cache_root(model_dir):
    """Root for writable caches: LUT_BITNET_CACHE_DIR if set and non-empty, else model_dir."""
    env = os.environ.get('LUT_BITNET_CACHE_DIR')
    if env:
        return os.path.abspath(env)
    return os.path.abspath(model_dir)


def cache_dir_for(model_dir, mode, compiled):
    return os.path.join(cache_root(model_dir), 'lut_codes',
                        f"{mode}_{'comp' if compiled else 'full'}")


def load_layer_codes(dll, st, li, compiled, mode, cache_dir=None):
    """Load (or build and cache) LUT codes for one layer. Cache format = round 9
    (L{li:02d}_{qkv,o,gu,down}.bin = concatenated per-matrix u8 codes in DLL layout)."""
    u8s = {k: st.u8(f'model.layers.{li}.{k}.weight') for k in MAT_KINDS}
    scales = {SHORT[k]: float(st.bf16(f'model.layers.{li}.{k}.weight_scale')[0]) for k in MAT_KINDS}
    norms = {nm: st.bf16(f'model.layers.{li}.{nm}.weight') for nm in NORM_NAMES}
    info = {'layer': li, 'compiled': bool(compiled)}
    K_sel = J_sel = None
    if compiled:
        dead_gu = zero_rows_u8(u8s['mlp.gate_proj']) | zero_rows_u8(u8s['mlp.up_proj'])
        K = np.flatnonzero(~dead_gu)
        J = np.flatnonzero((u8s['mlp.down_proj'] != 0x55).any(axis=0))
        if not np.all(np.isin(J, K)):
            raise AssertionError(f'L{li}: down live column outside gate/up live rows')
        jk = np.searchsorted(K, J).astype(np.int32)
        ffn_norm = np.ascontiguousarray(norms['mlp.ffn_sub_norm'][J], dtype=np.float32)
        info.update({'n_K': int(len(K)), 'n_J': int(len(J)),
                     'dead_gate_up': int(len(dead_gu) - len(K)),
                     'dead_down_cols': int(INTER - len(J))})
        n_out, down_in = len(K), len(J)
        K_sel, J_sel = K, J
    else:
        jk = None
        n_out = down_in = INTER
        ffn_norm = np.ascontiguousarray(norms['mlp.ffn_sub_norm'], dtype=np.float32)
    mode_id = 0 if mode == 'decode' else 1
    k_trits = 5 if mode_id == 0 else 4
    T_tile = 8 if mode_id == 0 else 4
    specs = [
        ('qkv', ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'], HIDDEN, None, None),
        ('o', ['self_attn.o_proj'], HIDDEN, None, None),
        ('gu', ['mlp.gate_proj', 'mlp.up_proj'], HIDDEN, K_sel, None),
        ('down', ['mlp.down_proj'], down_in, None, J_sel),
    ]
    handles = {}
    for gname, names, Kdim, row_sel, col_sel in specs:
        rows = []
        for nm in names:
            R = 4 * u8s[nm].shape[0]
            rows.append(len(row_sel) if row_sel is not None else R)
        ntiles = (math.ceil(Kdim / k_trits) + T_tile - 1) // T_tile
        cache_path = os.path.join(cache_dir, f'L{li:02d}_{gname}.bin') if cache_dir else None
        h = None
        if cache_path and os.path.exists(cache_path):
            data = np.fromfile(cache_path, dtype=np.uint8)
            expect = sum(ntiles * r * T_tile for r in rows)
            if data.size == expect:
                off = 0
                codes = []
                for r in rows:
                    n = ntiles * r * T_tile
                    codes.append(np.ascontiguousarray(data[off:off + n]))
                    off += n
                h = dll.create_group_codes(rows, codes, Kdim, mode_id)
            else:
                raise ValueError(f'corrupt LUT cache {cache_path}: {data.size} bytes, expected {expect}. '
                                 f'Delete it or rerun `python -m lut_bitnet build-cache --force`.')
        if h is None:
            ws = []
            for nm in names:
                tr = unpack_trit_i8(u8s[nm])
                if row_sel is not None:
                    tr = np.ascontiguousarray(tr[row_sel])
                if col_sel is not None:
                    tr = np.ascontiguousarray(tr[:, col_sel])
                ws.append(np.ascontiguousarray(tr))
            M = len(ws)
            rows_c = (ctypes.c_int * M)(*rows)
            ptrs = (ctypes.c_void_p * M)(*[w.ctypes.data for w in ws])
            h = dll.lib.lut_group_create(M, Kdim, rows_c, ptrs, mode_id)
            if not h:
                raise RuntimeError(f'lut_group_create failed for L{li} {gname}')
            dll.handles.append(h)
            if cache_path:
                os.makedirs(cache_dir, exist_ok=True)
                tmp = cache_path + '.tmp'
                with open(tmp, 'wb') as fo:
                    for m, r in enumerate(rows):
                        fo.write(dll.codes_array(h, m, r, mode_id).tobytes())
                os.replace(tmp, cache_path)
        handles[gname] = h
    info['code_bytes'] = sum(dll.code_bytes(h) for h in handles.values())
    info['n_out'] = n_out
    return {
        'in_norm': np.ascontiguousarray(norms['input_layernorm'], dtype=np.float32),
        'post_norm': np.ascontiguousarray(norms['post_attention_layernorm'], dtype=np.float32),
        'attn_norm': np.ascontiguousarray(norms['self_attn.attn_sub_norm'], dtype=np.float32),
        'ffn_norm': ffn_norm,
        'jk': jk, 'n_out': n_out, 'info': info, 'li': li,
        'qkv_h': handles['qkv'], 'o_h': handles['o'], 'gu_h': handles['gu'], 'down_h': handles['down'],
        'sc_np': {
            'qkv': np.array([scales['q'], scales['k'], scales['v']], dtype=np.float32),
            'o': np.array([scales['o']], dtype=np.float32),
            'gu': np.array([scales['gate'], scales['up']], dtype=np.float32),
            'down': np.array([scales['down']], dtype=np.float32),
        },
    }


class LutModel:
    """30 layers of LUT groups in one mode ('decode' k5/T8 or 'prefill' k4/T4)."""

    def __init__(self, dll, st, compiled=False, mode='decode', layers=None, use_cache=True,
                 model_dir=None, verbose=False):
        self.dll = dll
        self.st = st
        self.compiled = bool(compiled)
        self.mode = mode
        self.layer_ids = list(range(N_LAYERS) if layers is None else layers)
        self.layers = {}
        cdir = None
        if use_cache:
            base = model_dir or os.path.dirname(st.path)
            cdir = cache_dir_for(base, mode, self.compiled)
        t0 = time.perf_counter()
        for li in self.layer_ids:
            self.layers[li] = load_layer_codes(dll, st, li, compiled, mode, cache_dir=cdir)
            if verbose:
                print(f'  [{mode}{"_comp" if compiled else "_full"}] L{li:02d} loaded '
                      f'({time.perf_counter() - t0:.1f}s)', flush=True)
        self.final_norm = np.ascontiguousarray(st.bf16('model.norm.weight'), dtype=np.float32)

    def code_bytes(self):
        return int(sum(l['info']['code_bytes'] for l in self.layers.values()))


LM_HEAD_DTYPES = ('bf16', 'int8')
LM_HEAD_INT8_FILE = 'lm_head_int8.bin'
_LM8_MAGIC = b'LMBITQ8\0'
_LM8_HDR = struct.calcsize('<8sIIQQ')  # magic, V, K, source safetensors size, mtime_ns


def resolve_lm_head_dtype(dtype=None):
    """'bf16' (default) or 'int8'; env LUT_BITNET_LM_HEAD is used when dtype is None."""
    v = dtype if dtype is not None else os.environ.get('LUT_BITNET_LM_HEAD', 'bf16')
    v = str(v).strip().lower()
    if v not in LM_HEAD_DTYPES:
        raise ValueError(f'lm_head_dtype must be one of {LM_HEAD_DTYPES}, got {v!r}')
    return v


def lm_head_int8_path(model_dir):
    return os.path.join(cache_root(model_dir), LM_HEAD_INT8_FILE)


def _src_stat(st):
    s = os.stat(st.path)
    return int(s.st_size), int(s.st_mtime_ns)


def _read_lm_head_int8(path, V, K, st):
    if not os.path.exists(path):
        return None
    if os.path.getsize(path) != _LM8_HDR + V * K + V * 4:
        return None
    with open(path, 'rb') as f:
        hdr = f.read(_LM8_HDR)
    if len(hdr) != _LM8_HDR:
        return None
    magic, v, k, ssize, smtime = struct.unpack('<8sIIQQ', hdr)
    if magic != _LM8_MAGIC or v != V or k != K or (ssize, smtime) != _src_stat(st):
        return None
    q = np.memmap(path, dtype=np.int8, mode='r', offset=_LM8_HDR, shape=(V, K))
    sc = np.memmap(path, dtype=np.float32, mode='r', offset=_LM8_HDR + V * K, shape=(V,))
    return {'q': q, 'scales': sc, 'path': path, 'bytes': int(V * K + V * 4), 'built': False}


def _build_lm_head_int8(path, st, V, K, verbose=False):
    """Per-row symmetric int8 quantization of the tied bf16 embedding/lm_head."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = f'{path}.{os.getpid()}.tmp'
    emb = st.embed_u16()
    scales = np.empty(V, dtype=np.float32)
    t0 = time.perf_counter()
    ssize, smtime = _src_stat(st)
    with open(tmp, 'wb') as fo:
        fo.write(struct.pack('<8sIIQQ', _LM8_MAGIC, V, K, ssize, smtime))
        for i0 in range(0, V, 512):
            i1 = min(V, i0 + 512)
            w = (np.asarray(emb[i0:i1]).astype(np.uint32) << 16).view(np.float32)
            amax = np.abs(w).max(axis=1)
            sc = np.where(amax > 0, amax / np.float32(127.0), np.float32(1.0)).astype(np.float32)
            scales[i0:i1] = sc
            q = np.clip(np.rint(w / sc[:, None]), -127.0, 127.0).astype(np.int8)
            fo.write(q.tobytes())
        fo.write(scales.tobytes())
    os.replace(tmp, path)
    if verbose:
        print(f'[lm_head_int8] built {path} ({V * K / 2**20:.1f} MiB q + {V * 4 / 2**20:.2f} MiB scales) '
              f'in {time.perf_counter() - t0:.1f}s', flush=True)
    return _read_lm_head_int8(path, V, K, st)


def load_lm_head_int8(st, model_dir=None, verbose=False):
    """Load (or build + cache in <cache_root>/lm_head_int8.bin, env LUT_BITNET_CACHE_DIR) int8 lm_head weights."""
    model_dir = model_dir or os.path.dirname(st.path)
    path = lm_head_int8_path(model_dir)
    shape = st.meta['model.embed_tokens.weight']['shape']
    V, K = int(shape[0]), int(shape[1])
    res = _read_lm_head_int8(path, V, K, st)
    if res is None:
        res = _build_lm_head_int8(path, st, V, K, verbose=verbose)
    if res is None:
        raise RuntimeError(f'failed to build/read int8 lm_head cache: {path}')
    res['q_ptr'] = int(res['q'].ctypes.data)
    res['scales_ptr'] = int(res['scales'].ctypes.data)
    return res


def get_lm_head_int8(model, verbose=False):
    """Cached per LutModel: q (mmap int8 [V,K]), scales (mmap fp32 [V]), C pointers."""
    if not hasattr(model, '_lm_head_int8'):
        model._lm_head_int8 = load_lm_head_int8(model.st, verbose=verbose)
    return model._lm_head_int8


def build_cache(model_dir, what=('decode_full', 'prefill_full'), force=False, verbose=True):
    """Build LUT code caches. what: decode_full, decode_comp, prefill_full, prefill_comp."""
    from ._dll import LutDLL
    model_dir = os.path.abspath(model_dir or default_model_dir())
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f'model directory not found: {model_dir}')
    st_path = os.path.join(model_dir, 'model.safetensors')
    for req in (st_path, os.path.join(model_dir, 'tokenizer.json')):
        if not os.path.exists(req):
            raise FileNotFoundError(f'missing {req}; place model.safetensors and tokenizer.json in {model_dir}')
    dll = LutDLL()
    st = ST(st_path)
    out = {}
    for tag in what:
        mode, kind = tag.split('_')
        if mode not in ('decode', 'prefill') or kind not in ('full', 'comp'):
            raise ValueError(f'unknown cache kind: {tag} (use decode_full, decode_comp, prefill_full, prefill_comp)')
        compiled = kind == 'comp'
        cdir = cache_dir_for(model_dir, mode, compiled)
        needed = [os.path.join(cdir, f'L{li:02d}_{g}.bin') for li in range(N_LAYERS)
                  for g in ('qkv', 'o', 'gu', 'down')]
        if not force and all(os.path.exists(p) for p in needed):
            out[tag] = {'built': False, 'files': len(needed), 'dir': cdir,
                        'bytes': int(sum(os.path.getsize(p) for p in needed))}
            if verbose:
                print(f'{tag}: cache already present ({out[tag]["bytes"] / 2**20:.1f} MiB) at {cdir}')
            continue
        t0 = time.perf_counter()
        m = LutModel(dll, st, compiled=compiled, mode=mode, model_dir=model_dir)
        dt = time.perf_counter() - t0
        out[tag] = {'built': True, 'seconds': round(dt, 2), 'dir': cdir, 'code_bytes': m.code_bytes(),
                    'code_bytes_mb': round(m.code_bytes() / 2 ** 20, 1), 'mem': mem_info()}
        if verbose:
            print(f'{tag}: built in {dt:.1f}s, codes {m.code_bytes() / 2**20:.1f} MiB -> {cdir}')
    return out
