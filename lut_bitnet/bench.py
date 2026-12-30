"""Reproducible paired benchmark: decode B=1 (unroll vs base pool vs OpenMP),
prefill S=64/128, batched decode B=4/8 (pool vs OpenMP, 4-lane vs 8-lane), NLL smoke.

All A/B timings are paired inside one process with alternating variant order; bit-exact
equality of outputs is verified before timing. JSON + CSV are written next to 03_runtime.
"""
import ctypes
import datetime
import json
import os
import platform
import sys
import time

import numpy as np

from ._dll import find_dll
from ._model import (default_model_dir, resolve_model_dir, mem_info, Tokenizer, HIDDEN, INTER,
                     VOCAB, EPS, N_LAYERS, N_HEADS, N_KV, HEAD_DIM, GQA, SECTIONS)
from .engine import FastEngineC, PrefillEngineC, BatchEngineC, Runtime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
WIKI_VALID = os.path.join(REPO_ROOT, 'data', 'wikitext2', 'raw', 'valid.parquet')
FALLBACK_TEXT = (
    'The city of Paris is the capital of France and one of the oldest cities in Europe. '
    'In the beginning the universe was created and the first stars began to form slowly. '
    'Machine learning models are trained on large amounts of text to predict the next token. '
) * 20


# --------------------------------------------------------------------------- small utilities
def _median(xs):
    return float(np.median(xs))


def _stats(runs_ms):
    a = np.asarray(runs_ms, dtype=np.float64)
    med = float(np.median(a))
    return {'median_ms': med, 'min_ms': float(a.min()), 'max_ms': float(a.max()),
            'mean_ms': float(a.mean()), 'runs_ms': [float(v) for v in a]}


def _rel(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = b - a
    return float(np.linalg.norm(d) / (np.linalg.norm(a) + 1e-30)), float(np.abs(d).max())


def _cpu_times():
    if os.name != 'nt':
        return None
    from ctypes import wintypes

    class FILETIME(ctypes.Structure):
        _fields_ = [('lo', wintypes.DWORD), ('hi', wintypes.DWORD)]

    k32 = ctypes.windll.kernel32
    idle, kern, user = FILETIME(), FILETIME(), FILETIME()

    def val(ft):
        return (ft.hi << 32) | ft.lo
    k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
    return val(idle), val(kern), val(user)


def cpu_load(seconds=0.4):
    """Global CPU utilization (%) over `seconds` (includes this process); None off Windows."""
    t1 = _cpu_times()
    if t1 is None:
        return None
    time.sleep(seconds)
    t2 = _cpu_times()
    didle = t2[0] - t1[0]
    dtot = (t2[1] - t1[1]) + (t2[2] - t1[2])
    return round(100.0 * (1.0 - didle / dtot), 1) if dtot > 0 else None


def set_priority(high=True):
    """Raise the benchmark process priority (Windows HIGH_PRIORITY_CLASS), as in round-10 01_h2h."""
    if os.name != 'nt':
        return False
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass.restype = ctypes.c_int
    return bool(k32.SetPriorityClass(k32.GetCurrentProcess(), 0x80 if high else 0x20))


def make_stream(tokenizer, min_tokens=700, max_chars=30000):
    """First tokens of WikiText-2 valid (same BPE stream as round 9), or fallback text."""
    text = None
    source = 'fallback-text'
    if os.path.exists(WIKI_VALID):
        try:
            import pyarrow.parquet as pq
            rows = pq.read_table(WIKI_VALID).column('text').to_pylist()
            text = ''.join(rows)[:max_chars]
            source = f'wikitext2-valid-prefix-{max_chars}chars'
        except Exception as e:  # pyarrow missing/broken
            source = f'fallback-text (wikitext2 unavailable: {type(e).__name__})'
    if text is None:
        text = FALLBACK_TEXT
    ids = np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int64)
    if len(ids) < min_tokens:
        ids = np.tile(ids, int(np.ceil(min_tokens / max(1, len(ids)))))[:min_tokens]
        source += ' (repeated to reach min_tokens)'
    return ids, source


# --------------------------------------------------------------------------- decode B=1
def bench_decode(rt, stream, threads_list, reps, verbose=True):
    model = rt._get_model('decode', False)
    prompts = [stream[i * 65: i * 65 + 12].copy() for i in range(3)]
    out = {'prompts_tokens': [[int(v) for v in p] for p in prompts],
           'protocol': '3 prompts x 12 tokens (WikiText-2 stream chunks 0..2), G=32 greedy steps; '
                       'single timed step = embed + 30 layers + lm_head; paired alternating order',
           'correctness': {'pool_unroll_vs': []}}
    nt_corr = max(threads_list)
    for pi, ids in enumerate(prompts):
        ens = {'unroll': FastEngineC(model, max_len=64, pool_kernel='unroll'),
               'base': FastEngineC(model, max_len=64, pool_kernel='base'),
               'omp': FastEngineC(model, max_len=64, pool_kernel='unroll')}
        res = {}
        for name in ('unroll', 'base'):
            e = ens[name]
            for p in range(len(ids) - 1):
                e.step_fused(int(ids[p]), p, threads=nt_corr, do_lm_head=False)
            e.step_fused(int(ids[-1]), len(ids) - 1, threads=nt_corr, do_lm_head=True)
            res[name] = (e.h.copy(), e.logits.copy())
        e = ens['omp']
        for p in range(len(ids) - 1):
            e.step_fused(int(ids[p]), p, threads=nt_corr, do_lm_head=False, omp=True)
        e.step_fused(int(ids[-1]), len(ids) - 1, threads=nt_corr, do_lm_head=True, omp=True)
        res['omp'] = (e.h.copy(), e.logits.copy())
        for other in ('base', 'omp'):
            rec = {'prompt': pi, 'vs': other,
                   'hidden_bit_exact': bool(np.array_equal(res['unroll'][0], res[other][0])),
                   'logits_bit_exact': bool(np.array_equal(res['unroll'][1], res[other][1])),
                   'hidden_max_abs': float(np.abs(res['unroll'][0] - res[other][0]).max()),
                   'logits_max_abs': float(np.abs(res['unroll'][1] - res[other][1]).max()),
                   'argmax': int(np.argmax(res['unroll'][1])),
                   'argmax_equal': int(np.argmax(res['unroll'][1])) == int(np.argmax(res[other][1]))}
            out['correctness']['pool_unroll_vs'].append(rec)
            out['correctness']['ok'] = out['correctness'].get('ok', True) and bool(
                rec['hidden_bit_exact'] and rec['logits_bit_exact'] and rec['argmax_equal'])
    out['by_threads'] = {}
    for nt in threads_list:
        eng = FastEngineC(model, max_len=64, pool_kernel='unroll')
        ids = prompts[0]
        for p in range(len(ids) - 1):
            eng.step_fused(int(ids[p]), p, threads=nt, do_lm_head=False)
        pos = len(ids) - 1
        cur = int(ids[-1])
        variants = ['unroll', 'base', 'omp']

        def run(name):
            t0 = time.perf_counter()
            if name == 'omp':
                eng.step_fused(cur, pos, threads=nt, do_lm_head=True, omp=True)
            else:
                eng.step_fused(cur, pos, threads=nt, do_lm_head=True, pool_kernel=name)
            return (time.perf_counter() - t0) * 1000.0

        for _ in range(2):  # warmup
            for name in variants:
                run(name)
            cur = int(np.argmax(eng.logits))
            pos += 1
        runs = {v: [] for v in variants}
        mismatches = 0
        for r in range(reps):
            order = variants if r % 2 == 0 else variants[::-1]
            nxt = []
            for name in order:
                runs[name].append(run(name))
                nxt.append(int(np.argmax(eng.logits)))
            mismatches += int(len(set(nxt)) != 1)
            cur = nxt[0]
            pos += 1
        rec = {v: _stats(runs[v]) for v in variants}
        for v in variants:
            rec[v]['tokens_per_s'] = 1000.0 / rec[v]['median_ms']
        rec['speedup_unroll_vs_base'] = rec['base']['median_ms'] / rec['unroll']['median_ms']
        rec['speedup_unroll_vs_omp'] = rec['omp']['median_ms'] / rec['unroll']['median_ms']
        # paired per-rep ratios (robust to slow load waves that hit all variants of a rep)
        rec['paired_speedup_unroll_vs_base'] = float(np.median(np.array(runs['base']) / np.array(runs['unroll'])))
        rec['paired_speedup_unroll_vs_omp'] = float(np.median(np.array(runs['omp']) / np.array(runs['unroll'])))
        rec['argmax_mismatch_reps'] = mismatches
        out['by_threads'][str(nt)] = rec
        if verbose:
            print(f'[decode] nt={nt}: unroll {rec["unroll"]["median_ms"]:.1f} ms (min {rec["unroll"]["min_ms"]:.1f}) '
                  f'base {rec["base"]["median_ms"]:.1f} omp {rec["omp"]["median_ms"]:.1f} | '
                  f'x{rec["speedup_unroll_vs_base"]:.2f} vs base, x{rec["speedup_unroll_vs_omp"]:.2f} vs omp',
                  flush=True)
    return out


# --------------------------------------------------------------------------- prefill
def bench_prefill(rt, stream, threads_list, reps, verbose=True):
    model = rt._get_model('prefill', False)
    eng = PrefillEngineC(model, max_S=160)
    out = {'protocol': 'prefill(ids[:S]) with final norm + lm_head, median of reps; '
                       'C/OpenMP path unchanged from round 9', 'by_threads': {}}
    for nt in threads_list:
        rec = {}
        for S in (64, 128):
            ids = stream[:S].copy()
            eng.prefill_ids(ids, threads=nt, do_lm_head=True)  # warmup
            runs = []
            argmax = None
            for _ in range(reps):
                t0 = time.perf_counter()
                h, logits = eng.prefill_ids(ids, threads=nt, do_lm_head=True)
                runs.append((time.perf_counter() - t0) * 1000.0)
                a = int(np.argmax(logits))
                argmax = a if argmax is None else argmax
                if a != argmax:
                    raise RuntimeError('non-deterministic prefill argmax')
            prof = np.zeros(8, dtype=np.float64)
            eng.prefill_ids(ids, threads=nt, do_lm_head=True, prof=prof)
            st = _stats(runs)
            st['tokens_per_s'] = S * 1000.0 / st['median_ms']
            st['argmax'] = argmax
            st['sections_ms'] = {k: float(prof[i]) * 1000.0 for i, k in enumerate(SECTIONS)}
            rec[f'S{S}'] = st
            if verbose:
                print(f'[prefill] nt={nt} S={S}: {st["median_ms"]:.1f} ms (min {st["min_ms"]:.1f}) '
                      f'-> {st["tokens_per_s"]:.1f} tok/s', flush=True)
        out['by_threads'][str(nt)] = rec
    return out


# --------------------------------------------------------------------------- batch decode
def bench_batch(rt, stream, threads_list, reps, verbose=True):
    model = rt._get_model('prefill', False)
    P = 16
    prompts = [stream[i * 32: i * 32 + P].copy() for i in range(8)]
    out = {'prompts_tokens': [[int(v) for v in p] for p in prompts],
           'protocol': 'B prompts x 16 tokens, single timed step at pos 15 (embed + 30 layers + lm_head); '
                       'omp = round-9 bitnet_batch_decode_step (8-lane), pool4 = round-10 pool default '
                       '(4-lane LUT for B<=4, 8-lane for B=8), pool8 = pool with forced 8-lane (B=4 attribution)',
           'correctness': {'cases': [], 'ok': True}}
    # ---- bit-exactness: pool vs omp, pool4 vs pool8, B=4 vs B=8 duplicated sequences
    for B in (4, 8):
        seqs = prompts[:B]
        ep = BatchEngineC(model, max_len=64)
        eo = BatchEngineC(model, max_len=64)
        for p in range(P - 1):
            cur = [int(s[p]) for s in seqs]
            ep.step(cur, p, threads=max(threads_list), do_lm_head=False, use_pool=True)
            eo.step(cur, p, threads=max(threads_list), do_lm_head=False, use_pool=False)
        cur = [int(s[P - 1]) for s in seqs]
        lp = ep.step(cur, P - 1, threads=max(threads_list), do_lm_head=True, use_pool=True)
        lo = eo.step(cur, P - 1, threads=max(threads_list), do_lm_head=True, use_pool=False)
        out['correctness']['cases'].append({
            'B': B, 'vs': 'omp',
            'hidden_bit_exact': bool(np.array_equal(ep.h[:B], eo.h[:B])),
            'logits_bit_exact': bool(np.array_equal(lp, lo)),
            'hidden_max_abs': float(np.abs(ep.h[:B] - eo.h[:B]).max()),
            'logits_max_abs': float(np.abs(lp - lo).max()),
            'argmax_equal': bool(np.array_equal(lp.argmax(1), lo.argmax(1)))})
        if B == 4:
            e8 = BatchEngineC(model, max_len=64)
            for p in range(P - 1):
                e8.step([int(s[p]) for s in seqs], p, threads=max(threads_list), do_lm_head=False,
                        use_pool=True, pool_lanes8=True)
            l8 = e8.step(cur, P - 1, threads=max(threads_list), do_lm_head=True, use_pool=True, pool_lanes8=True)
            out['correctness']['cases'].append({
                'B': 4, 'vs': 'pool8',
                'hidden_bit_exact': bool(np.array_equal(ep.h[:4], e8.h[:4])),
                'logits_bit_exact': bool(np.array_equal(lp, l8)),
                'hidden_max_abs': float(np.abs(ep.h[:4] - e8.h[:4]).max()),
                'logits_max_abs': float(np.abs(lp - l8).max()),
                'argmax_equal': bool(np.array_equal(lp.argmax(1), l8.argmax(1)))})
            ed = BatchEngineC(model, max_len=64)
            dup = seqs + seqs
            for p in range(P - 1):
                ed.step([int(s[p]) for s in dup], p, threads=max(threads_list), do_lm_head=False, use_pool=True)
            ld = ed.step([int(s[P - 1]) for s in dup], P - 1, threads=max(threads_list), do_lm_head=True, use_pool=True)
            out['correctness']['cases'].append({
                'B': 4, 'vs': 'B8_8lane_duplicated',
                'hidden_bit_exact': bool(np.array_equal(ep.h[:4], ed.h[:4])),
                'logits_bit_exact': bool(np.array_equal(lp, ld[:4])),
                'hidden_max_abs': float(np.abs(ep.h[:4] - ed.h[:4]).max()),
                'logits_max_abs': float(np.abs(lp - ld[:4]).max()),
                'argmax_equal': bool(np.array_equal(lp.argmax(1), ld[:4].argmax(1)))})
    out['correctness']['ok'] = all(c['hidden_bit_exact'] and c['logits_bit_exact'] and c['argmax_equal']
                                   for c in out['correctness']['cases'])
    out['by_threads'] = {}
    all_tokens = [int(s[P - 1]) for s in prompts]
    for nt in threads_list:
        rec_nt = {}
        for B in (4, 8):
            variants = ['pool', 'omp'] if B == 8 else ['pool4', 'pool8', 'omp']
            engs = {'pool': BatchEngineC(model, max_len=64), 'omp': BatchEngineC(model, max_len=64)}
            if B == 4:
                engs['pool4'] = engs['pool']
                engs['pool8'] = BatchEngineC(model, max_len=64)
            cur = all_tokens[:B]
            for p in range(P - 1):
                c = [int(s[p]) for s in prompts[:B]]
                engs['pool'].step(c, p, threads=nt, do_lm_head=False, use_pool=True)
                engs['omp'].step(c, p, threads=nt, do_lm_head=False, use_pool=False)
                if B == 4:
                    engs['pool8'].step(c, p, threads=nt, do_lm_head=False, use_pool=True, pool_lanes8=True)
            pos = P - 1

            def run(name):
                e = engs[name]
                t0 = time.perf_counter()
                if name == 'omp':
                    lg = e.step(cur, pos, threads=nt, do_lm_head=True, use_pool=False)
                elif name == 'pool8':
                    lg = e.step(cur, pos, threads=nt, do_lm_head=True, use_pool=True, pool_lanes8=True)
                else:
                    lg = e.step(cur, pos, threads=nt, do_lm_head=True, use_pool=True)
                return (time.perf_counter() - t0) * 1000.0, lg

            for _ in range(1):  # warmup
                for name in variants:
                    _, lg = run(name)
                cur = [int(v) for v in np.argmax(lg, axis=1)]
                pos += 1
            runs = {v: [] for v in variants}
            mismatches = 0
            for r in range(reps):
                order = variants if r % 2 == 0 else variants[::-1]
                nxt = []
                for name in order:
                    dt, lg = run(name)
                    runs[name].append(dt)
                    nxt.append(tuple(int(v) for v in np.argmax(lg, axis=1)))
                mismatches += int(len(set(nxt)) != 1)
                cur = list(nxt[0])
                pos += 1
            rec = {v: _stats(runs[v]) for v in variants}
            for v in variants:
                rec[v]['tokens_per_s'] = B * 1000.0 / rec[v]['median_ms']
            profs = []
            for _ in range(3):
                prof = np.zeros(8, dtype=np.float64)
                engs['pool'].step(cur, pos, threads=nt, do_lm_head=True, use_pool=True, prof=prof, do_embed=False)
                profs.append(prof * 1000.0)
            med = np.median(np.stack(profs), axis=0)
            rec['pool_sections_ms'] = {k: float(med[i]) for i, k in enumerate(SECTIONS)}
            rec['argmax_mismatch_reps'] = mismatches
            if B == 8:
                rec['speedup_pool_vs_omp'] = rec['omp']['median_ms'] / rec['pool']['median_ms']
                rec['paired_speedup_pool_vs_omp'] = float(np.median(np.array(runs['omp']) / np.array(runs['pool'])))
            else:
                rec['speedup_pool4_vs_omp'] = rec['omp']['median_ms'] / rec['pool4']['median_ms']
                rec['speedup_pool4_vs_pool8'] = rec['pool8']['median_ms'] / rec['pool4']['median_ms']
                rec['speedup_pool8_vs_omp'] = rec['omp']['median_ms'] / rec['pool8']['median_ms']
                rec['paired_speedup_pool4_vs_omp'] = float(np.median(np.array(runs['omp']) / np.array(runs['pool4'])))
                rec['paired_speedup_pool4_vs_pool8'] = float(np.median(np.array(runs['pool8']) / np.array(runs['pool4'])))
                rec['paired_speedup_pool8_vs_omp'] = float(np.median(np.array(runs['omp']) / np.array(runs['pool8'])))
            rec_nt[f'B{B}'] = rec
            if verbose:
                s = ' | '.join(f'{v} {rec[v]["median_ms"]:.1f} ms' for v in variants)
                rate = B * 1000.0 / rec['pool' if B == 8 else 'pool4']['median_ms']
                print(f'[batch] nt={nt} B={B}: {s} -> {rate:.1f} tok/s', flush=True)
        out['by_threads'][str(nt)] = rec_nt
    return out


# --------------------------------------------------------------------------- NLL smoke (8x64)
def nll_smoke(rt, stream, threads=6):
    """8x64 WikiText-2 valid NLL/PPL exactly as round 9 quality9 (504 targets, rows 0..62)."""
    model = rt._get_model('prefill', False)
    eng = PrefillEngineC(model, max_S=65)
    L = rt.dll.lib
    W = rt.st.embed_u16()
    fn = np.ascontiguousarray(rt.st.bf16('model.norm.weight'), dtype=np.float32)
    N, S = 8, 64
    nlls, top1s = [], []
    t0 = time.perf_counter()
    for i in range(N):
        chunk = stream[i * (S + 1): i * (S + 1) + S + 1]
        inp = chunk[:S].copy()
        tgt = chunk[1:S + 1].copy()
        h, _ = eng.prefill_ids(inp, threads=threads, do_lm_head=False)
        xf = np.empty_like(h)
        L.rmsnorm_rows_f32(h.ctypes.data, fn.ctypes.data, xf.ctypes.data, S, HIDDEN, EPS, 1)
        logits = np.empty((S, VOCAB), dtype=np.float32)
        L.bf16_gemm_f32(W.ctypes.data, xf.ctypes.data, logits.ctypes.data, S, VOCAB, HIDDEN, int(threads))
        mx = logits.max(axis=1, keepdims=True)
        logz = mx[:, 0].astype(np.float64) + np.log(np.exp(logits - mx).sum(axis=1, dtype=np.float64))
        tok = logits[np.arange(S), tgt].astype(np.float64)
        nll = logz - tok
        nlls.append(nll[:S - 1])
        top1s.append(logits.argmax(1)[:S - 1] == tgt[:S - 1])
        del logits, xf, h
    nll = np.concatenate(nlls)
    mean = float(nll.mean())
    per_seq = [float(x.mean()) for x in nlls]
    return {'n_seq': N, 'seq_len': S, 'total_targets': int(nll.size), 'threads': threads,
            'nll_per_token': mean, 'ppl': float(np.exp(mean)), 'nll_per_seq': per_seq,
            'top1_accuracy': float(np.concatenate(top1s).mean()),
            'round9_lut_full_nll': 3.25218013,
            'nll_delta_vs_round9': mean - 3.25218013,
            'seconds': round(time.perf_counter() - t0, 2)}


# --------------------------------------------------------------------------- orchestrator
def _csv_rows(out):
    rows = []
    for nt, rec in out.get('decode', {}).get('by_threads', {}).items():
        for v in ('unroll', 'base', 'omp'):
            s = rec[v]
            rows.append({'stage': 'decode', 'threads': nt, 'variant': v, 'shape': 'B=1',
                         'median_ms': round(s['median_ms'], 2), 'min_ms': round(s['min_ms'], 2),
                         'tokens_per_s': round(s['tokens_per_s'], 2)})
    for nt, rec in out.get('prefill', {}).get('by_threads', {}).items():
        for sk, s in rec.items():
            rows.append({'stage': 'prefill', 'threads': nt, 'variant': 'omp_full', 'shape': sk,
                         'median_ms': round(s['median_ms'], 2), 'min_ms': round(s['min_ms'], 2),
                         'tokens_per_s': round(s['tokens_per_s'], 2)})
    for nt, rec in out.get('batch', {}).get('by_threads', {}).items():
        for bk, recb in rec.items():
            variants = ['pool', 'omp'] if bk == 'B8' else ['pool4', 'pool8', 'omp']
            for v in variants:
                s = recb[v]
                rows.append({'stage': 'batch', 'threads': nt, 'variant': v, 'shape': bk,
                             'median_ms': round(s['median_ms'], 2), 'min_ms': round(s['min_ms'], 2),
                             'tokens_per_s': round(s['tokens_per_s'], 2)})
    return rows


def _write_csv(path, rows):
    cols = ['stage', 'threads', 'variant', 'shape', 'median_ms', 'min_ms', 'tokens_per_s']
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join(str(r.get(c, '')) for c in cols) + '\n')


def benchmark(model_dir=None, threads=(6, 12), reps=None, out=None, csv_path=None, quick=False,
              skip_nll=False, skip_batch=False, skip_decode=False, skip_prefill=False, verbose=True,
              quiet_wait=180, quiet_threshold=15.0, high_priority=True):
    t_start = time.perf_counter()
    prio = set_priority(True) if high_priority else False
    if quick and reps is None:
        reps = 4
    if reps is None:
        reps = 12
    model_dir = resolve_model_dir(model_dir)
    rt = Runtime(model_dir=model_dir, threads=max(threads))
    stream, source = make_stream(rt.tokenizer)
    out_path = out or os.path.abspath(os.path.join(HERE, '..', '..', '03_results.json'))
    if csv_path is None:
        csv_path = os.path.splitext(out_path)[0] + '.csv'
    res = {'meta': {
        'date': datetime.datetime.now().isoformat(timespec='seconds'),
        'round': 'free_lunch_round10/03_runtime', 'platform': platform.platform(),
        'python': sys.version.split()[0], 'numpy': np.__version__,
        'dll': find_dll(), 'model_dir': model_dir, 'threads': list(threads), 'reps': reps,
        'quick': bool(quick), 'stream_source': source, 'stream_tokens_available': int(len(stream)),
        'cpu_count': os.cpu_count(), 'load_pct_before': cpu_load(0.4),
        'quiet_threshold_pct': quiet_threshold, 'quiet_wait_s_max': quiet_wait,
        'high_priority': bool(prio),
        'format': 'median/min over reps; paired alternating variant order inside each block',
    }}
    res['memory'] = {'after_tokenizer_mb': mem_info()}
    res['meta']['load_samples'] = {}
    res['meta']['quiet_wait_s'] = {}

    def wait_quiet(name):
        # On a shared host, wait for a quiet window before starting a block (bounded by quiet_wait).
        t0 = time.perf_counter()
        waited = 0.0
        if quiet_wait > 0:
            while True:
                v = cpu_load(0.3)
                if v is not None and v < quiet_threshold:
                    break
                if time.perf_counter() - t0 >= quiet_wait:
                    break
                time.sleep(1.5)
            waited = time.perf_counter() - t0
        res['meta']['quiet_wait_s'][name] = round(waited, 1)
        if verbose and waited > 0.5:
            print(f'[bench] {name}: waited {waited:.1f}s for load < {quiet_threshold}%', flush=True)

    def stage(name, fn):
        # global CPU load (%) sampled for 0.3 s just before and after each block
        wait_quiet(name)
        res['meta']['load_samples'][name] = {'before': cpu_load(0.3)}
        val = fn()
        res['meta']['load_samples'][name]['after'] = cpu_load(0.3)
        return val

    try:
        if not skip_decode:
            rt._get_model('decode', False)
            res['memory']['after_decode_model_mb'] = mem_info()
            res['decode'] = stage('decode', lambda: bench_decode(rt, stream, list(threads), reps, verbose=verbose))
            res['memory']['after_decode_bench_mb'] = mem_info()
        if not skip_prefill or not skip_batch or not skip_nll:
            rt._get_model('prefill', False)
            res['memory']['after_prefill_model_mb'] = mem_info()
        if not skip_prefill:
            res['prefill'] = stage('prefill', lambda: bench_prefill(
                rt, stream, list(threads), max(2, min(reps, 6)), verbose=verbose))
        if not skip_batch:
            res['batch'] = stage('batch', lambda: bench_batch(
                rt, stream, list(threads), max(2, min(reps, 12)), verbose=verbose))
            res['memory']['after_batch_bench_mb'] = mem_info()
        if not skip_nll:
            res['nll'] = stage('nll', lambda: nll_smoke(rt, stream, threads=min(threads)))
            if verbose:
                n = res['nll']
                print(f'[nll] 8x64: NLL {n["nll_per_token"]:.8f} PPL {n["ppl"]:.4f} '
                      f'top1 {n["top1_accuracy"]:.4f} delta_vs_round9 {n["nll_delta_vs_round9"]:+.2e} '
                      f'({n["seconds"]}s)', flush=True)
        res['meta']['load_pct_after'] = cpu_load(0.4)
        res['meta']['total_seconds'] = round(time.perf_counter() - t_start, 1)
    finally:
        rt.close()
    rows = _csv_rows(res)
    res['csv_rows'] = rows
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    _write_csv(csv_path, rows)
    if verbose:
        print(f'[bench] wrote {out_path} and {csv_path} ({res["meta"]["total_seconds"]}s)', flush=True)
    return res
