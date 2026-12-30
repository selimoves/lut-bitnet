#!/usr/bin/env python3
"""Paired evaluation of the lm_head: BF16 baseline vs experimental INT8 weight-only.

Usage (from repo root, with LUT_BITNET_MODEL_DIR set):
    python -m lut_bitnet.lm_head_eval [--threads 6,12] [--reps 9]
                                      [--wikitext PATH] [--skip-nll] [--out JSON]

Reports isolated GEMV ms/GB/s, paired decode step ms (BF16 / INT8 / no-lm_head),
prefill lm_head section ms, and 8x64 WikiText-2 valid NLL / top-1 / logit error.
"""
import argparse
import datetime
import json
import os
import platform
import sys
import time

import numpy as np

from ._model import (default_model_dir, resolve_model_dir, load_lm_head_int8, get_lm_head_int8,
                     HIDDEN, VOCAB, EPS)
from .engine import Runtime, FastEngineC, PrefillEngineC
from .bench import set_priority, cpu_load, _stats


def find_wikitext(path=None):
    cands = [path, os.environ.get('LUT_BITNET_WIKI_VALID'),
             os.path.join(default_model_dir(), '..', '..', '..', 'data', 'wikitext2', 'raw', 'valid.parquet'),
             os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'wikitext2',
                          'raw', 'valid.parquet')]
    for c in cands:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    raise FileNotFoundError('WikiText-2 valid.parquet not found; pass --wikitext PATH or set LUT_BITNET_WIKI_VALID')


def _paired(fnb, fn8, reps, warm=2):
    for _ in range(warm):
        fnb(); fn8()
    tb, t8 = [], []
    for r in range(reps):
        if r % 2 == 0:
            t0 = time.perf_counter(); fnb(); a = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter(); fn8(); b = (time.perf_counter() - t0) * 1000
        else:
            t0 = time.perf_counter(); fn8(); b = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter(); fnb(); a = (time.perf_counter() - t0) * 1000
        tb.append(a); t8.append(b)
    ab, a8 = np.asarray(tb), np.asarray(t8)
    mb, m8 = float(np.median(ab)), float(np.median(a8))
    return {'bf16': _stats(tb), 'int8': _stats(t8),
            'speedup_median': mb / m8 if m8 else 0.0,
            'speedup_paired': float(np.median(ab / a8))}


def eval_isolated(rt, lm8, threads_list, reps, verbose=True):
    W = rt.st.embed_u16()
    L = rt.dll.lib
    rng = np.random.default_rng(0)
    x = rng.standard_normal(HIDDEN).astype(np.float32)
    yb = np.empty(VOCAB, dtype=np.float32)
    y8 = np.empty(VOCAB, dtype=np.float32)
    gbb = VOCAB * HIDDEN * 2 / 1e9
    gb8 = VOCAB * HIDDEN / 1e9
    out = {'weights_gb': {'bf16': gbb, 'int8': gb8 + VOCAB * 4 / 1e9},
           'note': 'paired alternating order; x random fp32; both paths round x to bf16',
           'by_threads': {}}
    for nt in threads_list:
        rp = max(3, reps // 2) if nt == 1 else reps
        rec = _paired(
            lambda: L.bf16_gemv_f32(W.ctypes.data, x.ctypes.data, yb.ctypes.data, VOCAB, HIDDEN, nt),
            lambda: L.int8_gemv_f32(lm8['q_ptr'], lm8['scales_ptr'], x.ctypes.data, y8.ctypes.data,
                                    VOCAB, HIDDEN, nt), rp)
        for k, gb in (('bf16', gbb), ('int8', gb8)):
            rec[k]['gbs'] = gb / (rec[k]['median_ms'] / 1000.0)
        rec['cpu_load'] = cpu_load(0.2)
        out['by_threads'][str(nt)] = rec
        if verbose:
            print(f'[isolated] nt={nt}: bf16 {rec["bf16"]["median_ms"]:.2f} ms '
                  f'({rec["bf16"]["gbs"]:.1f} GB/s) | int8 {rec["int8"]["median_ms"]:.2f} ms '
                  f'({rec["int8"]["gbs"]:.1f} GB/s) | x{rec["speedup_paired"]:.2f} | load {rec["cpu_load"]}%',
                  flush=True)
    return out


def eval_decode(rt, threads_list, reps, verbose=True):
    model = rt._get_model('decode', False)
    prompt = rt.encode('In the beginning God created the heaven and the earth.', add_bos=False)[:12]
    out = {'prompt_tokens': len(prompt),
           'protocol': '12-token prompt, paired alternating single-token steps at pos 11..; '
                       'argmax fed from BF16 path; no_lm = do_lm_head=False',
           'by_threads': {}}
    for nt in threads_list:
        eb = FastEngineC(model, max_len=64, lm_head_dtype='bf16')
        e8 = FastEngineC(model, max_len=64, lm_head_dtype='int8')
        en = FastEngineC(model, max_len=64, lm_head_dtype='bf16')
        for p in range(len(prompt) - 1):
            eb.step_fused(prompt[p], p, threads=nt, do_lm_head=False)
            e8.step_fused(prompt[p], p, threads=nt, do_lm_head=False)
            en.step_fused(prompt[p], p, threads=nt, do_lm_head=False)
        pos, cur = len(prompt) - 1, prompt[-1]
        for _ in range(2):
            eb.step_fused(cur, pos, threads=nt, do_lm_head=True)
            e8.step_fused(cur, pos, threads=nt, do_lm_head=True)
            en.step_fused(cur, pos, threads=nt, do_lm_head=False)
            pos += 1; cur = int(np.argmax(eb.logits))
        runs = {'bf16': [], 'int8': [], 'no_lm': []}
        agree = 0
        for r in range(reps):
            order = ('bf16', 'int8', 'no_lm') if r % 2 == 0 else ('no_lm', 'int8', 'bf16')
            amax = {}
            for k in order:
                t0 = time.perf_counter()
                if k == 'bf16':
                    eb.step_fused(cur, pos, threads=nt, do_lm_head=True); amax[k] = int(eb.logits.argmax())
                elif k == 'int8':
                    e8.step_fused(cur, pos, threads=nt, do_lm_head=True); amax[k] = int(e8.logits.argmax())
                else:
                    en.step_fused(cur, pos, threads=nt, do_lm_head=False)
                runs[k].append((time.perf_counter() - t0) * 1000)
            agree += int(amax['bf16'] == amax['int8'])
            pos += 1; cur = amax['bf16']
        rec = {k: _stats(v) for k, v in runs.items()}
        rec['speedup_decode'] = rec['bf16']['median_ms'] / rec['int8']['median_ms']
        rec['lm_head_share_bf16_pct'] = 100.0 * (rec['bf16']['median_ms'] - rec['no_lm']['median_ms']) / rec['bf16']['median_ms']
        rec['lm_head_share_int8_pct'] = 100.0 * (rec['int8']['median_ms'] - rec['no_lm']['median_ms']) / rec['int8']['median_ms']
        rec['lm_head_ms_bf16_est'] = rec['bf16']['median_ms'] - rec['no_lm']['median_ms']
        rec['lm_head_ms_int8_est'] = rec['int8']['median_ms'] - rec['no_lm']['median_ms']
        rec['argmax_agree'] = agree
        rec['reps'] = reps
        rec['cpu_load'] = cpu_load(0.2)
        out['by_threads'][str(nt)] = rec
        if verbose:
            print(f'[decode] nt={nt}: bf16 {rec["bf16"]["median_ms"]:.2f} ms | int8 {rec["int8"]["median_ms"]:.2f} ms | '
                  f'no_lm {rec["no_lm"]["median_ms"]:.2f} ms | lm_head ~{rec["lm_head_ms_bf16_est"]:.2f}/'
                  f'{rec["lm_head_ms_int8_est"]:.2f} ms ({rec["lm_head_share_bf16_pct"]:.1f}%/'
                  f'{rec["lm_head_share_int8_pct"]:.1f}%) | x{rec["speedup_decode"]:.3f} | '
                  f'argmax {agree}/{reps} | load {rec["cpu_load"]}%', flush=True)
    return out


def eval_prefill(rt, threads_list, reps, verbose=True):
    model = rt._get_model('prefill', False)
    prompt = rt.encode('The city of Paris is the capital of France and one of the oldest cities in Europe. '
                       'In the beginning the universe was created and the first stars began to form slowly. '
                       'Machine learning models are trained on large amounts of text to predict the next token. ',
                       add_bos=False)
    out = {'protocol': 'PrefillEngineC S=64/128, prof section lm_head (ms, median of reps); '
                       'paired BF16/INT8 engines', 'by_threads': {}}
    for nt in threads_list:
        rec = {}
        for S in (64, 128):
            ids = (prompt + [13] * max(0, S - len(prompt)))[:S]
            eb = PrefillEngineC(model, max_S=160, lm_head_dtype='bf16')
            e8 = PrefillEngineC(model, max_S=160, lm_head_dtype='int8')
            for _ in range(2):
                eb.prefill_ids(ids, threads=nt, do_lm_head=True)
                e8.prefill_ids(ids, threads=nt, do_lm_head=True)
            pb, p8 = [], []
            for r in range(max(2, reps // 2)):
                for eng, acc in ((eb, pb), (e8, p8)):
                    prof = np.zeros(8, dtype=np.float64)
                    eng.prefill_ids(ids, threads=nt, do_lm_head=True, prof=prof)
                    acc.append(float(prof[7]) * 1000.0)
            rec[f'S{S}'] = {'bf16_lm_head_ms': float(np.median(pb)), 'int8_lm_head_ms': float(np.median(p8)),
                            'speedup': float(np.median(pb) / np.median(p8))}
            if verbose:
                print(f'[prefill] nt={nt} S={S}: lm_head bf16 {rec[f"S{S}"]["bf16_lm_head_ms"]:.1f} ms | '
                      f'int8 {rec[f"S{S}"]["int8_lm_head_ms"]:.1f} ms | x{rec[f"S{S}"]["speedup"]:.2f}', flush=True)
        out['by_threads'][str(nt)] = rec
    return out


def eval_nll(rt, lm8, wikitext, threads=6, n_seq=8, seq_len=64, verbose=True):
    import pyarrow.parquet as pq
    text = ''.join(pq.read_table(wikitext).column('text').to_pylist())[:30000]
    ids = np.asarray(rt.tokenizer.encode(text, add_special_tokens=False), dtype=np.int64)
    model = rt._get_model('prefill', False)
    eng = PrefillEngineC(model, max_S=seq_len + 1, lm_head_dtype='bf16')
    W = rt.st.embed_u16()
    L = rt.dll.lib
    fn = np.ascontiguousarray(rt.st.bf16('model.norm.weight'), dtype=np.float32)
    nllb, nll8, topb, top8, agree = [], [], [], [], []
    max_abs = 0.0
    rels = []
    hidden_eq = True
    t0 = time.perf_counter()
    for i in range(n_seq):
        chunk = ids[i * (seq_len + 1): i * (seq_len + 1) + seq_len + 1]
        inp, tgt = chunk[:seq_len].copy(), chunk[1:seq_len + 1].copy()
        hb, _ = eng.prefill_ids(inp, threads=threads, do_lm_head=False)
        xf = np.empty_like(hb)
        L.rmsnorm_rows_f32(hb.ctypes.data, fn.ctypes.data, xf.ctypes.data, seq_len, HIDDEN, EPS, 1)
        lb = np.empty((seq_len, VOCAB), dtype=np.float32)
        l8 = np.empty((seq_len, VOCAB), dtype=np.float32)
        L.bf16_gemm_f32(W.ctypes.data, xf.ctypes.data, lb.ctypes.data, seq_len, VOCAB, HIDDEN, threads)
        L.int8_gemm_f32(lm8['q_ptr'], lm8['scales_ptr'], xf.ctypes.data, l8.ctypes.data,
                        seq_len, VOCAB, HIDDEN, threads)
        max_abs = max(max_abs, float(np.abs(lb - l8).max()))
        rels.append(float(np.linalg.norm((l8 - lb).astype(np.float64)) / np.linalg.norm(lb.astype(np.float64))))
        def nll_of(lg):
            mx = lg.max(axis=1, keepdims=True)
            logz = mx[:, 0].astype(np.float64) + np.log(np.exp(lg - mx).sum(axis=1, dtype=np.float64))
            return logz - lg[np.arange(seq_len), tgt].astype(np.float64)
        nllb.append(nll_of(lb)[:seq_len - 1])
        nll8.append(nll_of(l8)[:seq_len - 1])
        topb.append(lb.argmax(1)[:seq_len - 1] == tgt[:seq_len - 1])
        top8.append(l8.argmax(1)[:seq_len - 1] == tgt[:seq_len - 1])
        agree.append(lb.argmax(1)[:seq_len - 1] == l8.argmax(1)[:seq_len - 1])
        del lb, l8, xf, hb
    nb, n8 = np.concatenate(nllb), np.concatenate(nll8)
    out = {
        'protocol': f'{n_seq}x{seq_len} WikiText-2 valid tokens (504 targets), same hidden from bf16 prefill; '
                    'logits via bf16_gemm_f32 vs int8_gemm_f32',
        'threads': threads, 'wikitext': wikitext,
        'nll_bf16': float(nb.mean()), 'ppl_bf16': float(np.exp(nb.mean())),
        'nll_int8': float(n8.mean()), 'ppl_int8': float(np.exp(n8.mean())),
        'nll_delta': float(n8.mean() - nb.mean()),
        'top1_target_bf16': float(np.concatenate(topb).mean()),
        'top1_target_int8': float(np.concatenate(top8).mean()),
        'argmax_agreement_int8_vs_bf16': float(np.concatenate(agree).mean()),
        'logits_max_abs_err': max_abs,
        'logits_rel_l2_err_mean': float(np.mean(rels)),
        'logits_rel_l2_err_max': float(np.max(rels)),
        'seconds': round(time.perf_counter() - t0, 2),
    }
    if verbose:
        print(f'[nll] bf16 NLL {out["nll_bf16"]:.8f} PPL {out["ppl_bf16"]:.4f} top1 {out["top1_target_bf16"]:.4f} | '
              f'int8 NLL {out["nll_int8"]:.8f} PPL {out["ppl_int8"]:.4f} top1 {out["top1_target_int8"]:.4f} | '
              f'delta {out["nll_delta"]:+.6f} | argmax agree {out["argmax_agreement_int8_vs_bf16"]:.4f} | '
              f'maxabs {max_abs:.4f} rel {out["logits_rel_l2_err_mean"]:.5f} ({out["seconds"]}s)', flush=True)
    return out


def evaluate(model_dir=None, threads=(6, 12), reps=9, wikitext=None, skip_nll=False, verbose=True):
    set_priority(True)
    rt = Runtime(model_dir=model_dir, threads=max(threads))
    try:
        lm8 = get_lm_head_int8(rt._get_model('decode', False), verbose=verbose)
        res = {
            'meta': {'date': datetime.datetime.now().isoformat(timespec='seconds'),
                     'platform': platform.platform(), 'python': sys.version.split()[0],
                     'threads': list(threads), 'reps': reps,
                     'lm_head_bf16_bytes': int(VOCAB * HIDDEN * 2),
                     'lm_head_int8_bytes': int(lm8['bytes']),
                     'lm_head_int8_cache': lm8['path']},
            'isolated': eval_isolated(rt, lm8, list(threads), reps, verbose=verbose),
            'decode': eval_decode(rt, list(threads), reps, verbose=verbose),
            'prefill': eval_prefill(rt, list(threads), reps, verbose=verbose),
        }
        res['memory'] = rt.rss_mb()
        if not skip_nll:
            res['nll'] = eval_nll(rt, lm8, find_wikitext(wikitext), threads=min(threads), verbose=verbose)
        return res
    finally:
        rt.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--threads', default='6,12')
    ap.add_argument('--reps', type=int, default=9)
    ap.add_argument('--wikitext', default=None)
    ap.add_argument('--skip-nll', action='store_true')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    res = evaluate(a.model_dir, [int(v) for v in a.threads.split(',')], a.reps, a.wikitext,
                   a.skip_nll, verbose=True)
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print(f'wrote {a.out}')
    return res


if __name__ == '__main__':
    main()
