"""Self-tests: exact-int LUT kernels, MT bit-exactness, pool/batch bit-exactness,
argmax/top-5 vs fp32 torch reference, and generation/prefill/batch smoke tests.

Used by `python -m lut_bitnet selftest` and by tests/.
"""
import time

import numpy as np

from ._dll import LutDLL
from ._model import (ST, LutModel, rope_tables, unpack_trit_i8, resolve_model_dir,
                     HIDDEN, INTER, N_LAYERS, N_HEADS, N_KV, HEAD_DIM, GQA, EPS, VOCAB,
                     MAT_KINDS, SHORT, NORM_NAMES)
from .engine import Runtime, FastEngineC, BatchEngineC


def _rel(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = b - a
    return float(np.linalg.norm(d) / (np.linalg.norm(a) + 1e-30)), float(np.abs(d).max())


def _y_view(dll, h, m, shape):
    import ctypes
    ptr = dll.lib.lut_group_y(h, m)
    return np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)), shape=shape).copy()


def test_kernel_exact_int(threads=(2, 6, 12)):
    """Synthetic exact-integer checks of the LUT kernels (modes 0 and 1) and MT == serial."""
    rng = np.random.default_rng(7)
    dll = LutDLL()
    out = {'ok': True, 'checks': []}
    try:
        for mode in (0, 1):
            K = 37
            rows = [17, 9, 5]
            ws = [np.ascontiguousarray(rng.integers(-1, 2, size=(r, K), dtype=np.int8)) for r in rows]
            M = len(ws)
            h = dll.create_group(ws, K, mode)
            if mode == 0:
                x = rng.integers(-3, 4, size=K).astype(np.float32)
                ref = [(ws[m].astype(np.int64) @ x.astype(np.int64)).astype(np.float32) for m in range(M)]
                dll.lib.lut_group_fwd_b1(h, x.ctypes.data)
                y = [_y_view(dll, h, m, (rows[m],)) for m in range(M)]
                exact = all(np.array_equal(y[m], ref[m]) for m in range(M))
                out['checks'].append({'name': f'mode{mode}_b1_exact_int', 'ok': bool(exact)})
                out['ok'] &= bool(exact)
                for nt in threads:
                    sc = np.asarray([0.5, 0.25, 0.125], dtype=np.float32)
                    dll.lib.lut_group_fwd_b1_mt(h, x.ctypes.data, sc.ctypes.data, int(nt))
                    ym = [_y_view(dll, h, m, (rows[m],)) for m in range(M)]
                    eq = all(np.array_equal(ym[m], ref[m] * sc[m]) for m in range(M))
                    out['checks'].append({'name': f'mode{mode}_b1_mt{nt}_bit_exact', 'ok': bool(eq)})
                    out['ok'] &= bool(eq)
            else:
                for S in (4, 8, 16):
                    X = rng.integers(-3, 4, size=(S, K)).astype(np.float32)
                    ref = [(X.astype(np.int64) @ ws[m].astype(np.int64).T).astype(np.float32) for m in range(M)]
                    dll.lib.lut_group_fwd_b8(h, X.ctypes.data, S)
                    y = [_y_view(dll, h, m, (S, rows[m])) for m in range(M)]
                    exact = all(np.array_equal(y[m], ref[m]) for m in range(M))
                    out['checks'].append({'name': f'mode{mode}_b8_S{S}_exact_int', 'ok': bool(exact)})
                    out['ok'] &= bool(exact)
                    for nt in threads:
                        dll.lib.lut_group_fwd_b8_mt(h, X.ctypes.data, S, None, int(nt))
                        yc = [_y_view(dll, h, m, (S, rows[m])) for m in range(M)]
                        dll.lib.lut_group_fwd_b8_rows_mt(h, X.ctypes.data, S, None, int(nt))
                        yr = [_y_view(dll, h, m, (S, rows[m])) for m in range(M)]
                        eq = all(np.array_equal(yc[m], yr[m]) and np.array_equal(yr[m], y[m]) for m in range(M))
                        out['checks'].append({'name': f'mode{mode}_b8_S{S}_mt{nt}_bit_exact', 'ok': bool(eq)})
                        out['ok'] &= bool(eq)
    finally:
        dll.destroy()
    return out


def test_decode_pool_bit_exact(rt, threads=6, prompts=None, max_len=64):
    """30-layer decode: unroll pool vs base pool vs OpenMP, bit-for-bit on hidden and logits."""
    model = rt._get_model('decode', False)
    if prompts is None:
        prompts = [rt.encode('The capital of France is', add_bos=True)]
    engs = {'unroll': FastEngineC(model, max_len=max_len, pool_kernel='unroll'),
            'base': FastEngineC(model, max_len=max_len, pool_kernel='base'),
            'omp': FastEngineC(model, max_len=max_len, pool_kernel='unroll')}
    out = {'ok': True, 'prompts': len(prompts), 'threads': threads, 'prompt_results': []}
    for ids in prompts:
        P = len(ids)
        res = {}
        for name in ('unroll', 'base'):
            e = engs[name]
            for p in range(P - 1):
                e.step_fused(ids[p], p, threads=threads, do_lm_head=False)
            e.step_fused(ids[-1], P - 1, threads=threads, do_lm_head=True)
            res[name] = (e.h.copy(), e.logits.copy())
        e = engs['omp']
        for p in range(P - 1):
            e.step_fused(ids[p], p, threads=threads, do_lm_head=False, omp=True)
        e.step_fused(ids[-1], P - 1, threads=threads, do_lm_head=True, omp=True)
        res['omp'] = (e.h.copy(), e.logits.copy())
        for other in ('base', 'omp'):
            h_eq = np.array_equal(res['unroll'][0], res[other][0])
            l_eq = np.array_equal(res['unroll'][1], res[other][1])
            hmax = float(np.abs(res['unroll'][0] - res[other][0]).max())
            lmax = float(np.abs(res['unroll'][1] - res[other][1]).max())
            item = {'vs': other, 'hidden_bit_exact': bool(h_eq), 'logits_bit_exact': bool(l_eq),
                    'hidden_max_abs': hmax, 'logits_max_abs': lmax,
                    'argmax': int(np.argmax(res['unroll'][1])),
                    'argmax_equal': int(np.argmax(res['unroll'][1])) == int(np.argmax(res[other][1]))}
            out['prompt_results'].append(item)
            out['ok'] &= bool(h_eq and l_eq and item['argmax_equal'])
    return out


def test_batch_pool_bit_exact(model_prefill, ids_list, threads=6, max_len=64):
    """Batch decode: pool (4-lane for B<=4) vs OpenMP (8-lane) vs pool8, all bit-exact;
    B=4 4-lane vs B=8 8-lane on duplicated sequences."""
    out = {'ok': True, 'threads': threads, 'cases': []}
    P = len(ids_list[0])
    for B in (4, 8):
        if len(ids_list) < B:
            continue
        seqs = ids_list[:B]
        ep = BatchEngineC(model_prefill, max_len=max_len)
        eo = BatchEngineC(model_prefill, max_len=max_len)
        e8 = BatchEngineC(model_prefill, max_len=max_len)
        for p in range(P - 1):
            cur = [s[p] for s in seqs]
            ep.step(cur, p, threads=threads, do_lm_head=False, use_pool=True)
            eo.step(cur, p, threads=threads, do_lm_head=False, use_pool=False)
            if B == 4:
                e8.step(cur + cur, p, threads=threads, do_lm_head=False, use_pool=True)
        cur = [s[P - 1] for s in seqs]
        lp = ep.step(cur, P - 1, threads=threads, do_lm_head=True, use_pool=True)
        lo = eo.step(cur, P - 1, threads=threads, do_lm_head=True, use_pool=False)
        h_eq = np.array_equal(ep.h[:B], eo.h[:B])
        l_eq = np.array_equal(lp, lo)
        out['cases'].append({'B': B, 'vs': 'omp', 'hidden_bit_exact': bool(h_eq),
                             'logits_bit_exact': bool(l_eq),
                             'hidden_max_abs': float(np.abs(ep.h[:B] - eo.h[:B]).max()),
                             'logits_max_abs': float(np.abs(lp - lo).max()),
                             'argmax_equal': bool(np.array_equal(lp.argmax(1), lo.argmax(1)))})
        out['ok'] &= bool(h_eq and l_eq)
        if B == 4:
            eo8 = BatchEngineC(model_prefill, max_len=max_len)
            for p in range(P - 1):
                eo8.step(cur if p == P - 1 else [s[p] for s in seqs], p, threads=threads,
                         do_lm_head=False, use_pool=True, pool_lanes8=True)
            lp8 = eo8.step(cur, P - 1, threads=threads, do_lm_head=True, use_pool=True, pool_lanes8=True)
            eq8 = np.array_equal(lp, lp8) and np.array_equal(ep.h[:B], eo8.h[:B])
            out['cases'].append({'B': 4, 'vs': 'pool8', 'hidden_bit_exact': bool(np.array_equal(ep.h[:B], eo8.h[:B])),
                                 'logits_bit_exact': bool(np.array_equal(lp, lp8)),
                                 'hidden_max_abs': float(np.abs(ep.h[:B] - eo8.h[:B]).max()),
                                 'logits_max_abs': float(np.abs(lp - lp8).max()),
                                 'argmax_equal': bool(np.array_equal(lp.argmax(1), lp8.argmax(1)))})
            out['ok'] &= bool(eq8)
            l8 = e8.step(cur + cur, P - 1, threads=threads, do_lm_head=True, use_pool=True)
            eqdup = np.array_equal(ep.h[:4], e8.h[:4]) and np.array_equal(lp, l8[:4])
            out['cases'].append({'B': 4, 'vs': 'B8_8lane_duplicated', 'hidden_bit_exact': bool(np.array_equal(ep.h[:4], e8.h[:4])),
                                 'logits_bit_exact': bool(np.array_equal(lp, l8[:4])),
                                 'hidden_max_abs': float(np.abs(ep.h[:4] - e8.h[:4]).max()),
                                 'logits_max_abs': float(np.abs(lp - l8[:4]).max()),
                                 'argmax_equal': bool(np.array_equal(lp.argmax(1), l8[:4].argmax(1)))})
            out['ok'] &= bool(eqdup)
    return out


def torch_ref_logits(st, ids, torch_threads=6):
    """Independent fp32 torch reference (dense dequantized layer weights, BF16 tied lm_head).
    Streams one layer at a time; needs torch (lazy import)."""
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(int(torch_threads))
    ids = [int(i) for i in ids]
    S = len(ids)
    cos_np, sin_np = rope_tables(S)
    cos = torch.from_numpy(cos_np)[:, None, :]
    sin = torch.from_numpy(sin_np)[:, None, :]
    h = torch.from_numpy(st.embed_rows(ids))

    def rms(x, w):
        v = x.pow(2).mean(-1, keepdim=True)
        return w * (x * torch.rsqrt(v + EPS))

    def rot(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1) if S > 1 else None
    for li in range(N_LAYERS):
        ws = {}
        for k in MAT_KINDS:
            tr = unpack_trit_i8(st.u8(f'model.layers.{li}.{k}.weight'))
            w = tr.astype(np.float32)
            w *= np.float32(float(st.bf16(f'model.layers.{li}.{k}.weight_scale')[0]))
            ws[SHORT[k]] = torch.from_numpy(w)
        norms = {nm: torch.from_numpy(st.bf16(f'model.layers.{li}.{nm}.weight')) for nm in NORM_NAMES}
        xn = rms(h, norms['input_layernorm'])
        q = F.linear(xn, ws['q']).view(S, N_HEADS, HEAD_DIM)
        k = F.linear(xn, ws['k']).view(S, N_KV, HEAD_DIM)
        v = F.linear(xn, ws['v']).view(S, N_KV, HEAD_DIM)
        q = q * cos + rot(q) * sin
        k = k * cos + rot(k) * sin
        k_rep = k.permute(1, 0, 2).repeat_interleave(GQA, dim=0)
        v_rep = v.permute(1, 0, 2).repeat_interleave(GQA, dim=0)
        scores = torch.bmm(q.permute(1, 0, 2), k_rep.transpose(1, 2)) * (HEAD_DIM ** -0.5)
        if mask is not None:
            scores = scores.masked_fill(mask[None], float('-inf'))
        probs = torch.softmax(scores, dim=-1)
        out = torch.bmm(probs, v_rep).permute(1, 0, 2).reshape(S, HIDDEN)
        an = rms(out, norms['self_attn.attn_sub_norm'])
        h = h + F.linear(an, ws['o'])
        mn = rms(h, norms['post_attention_layernorm'])
        gate = F.linear(mn, ws['gate'])
        up = F.linear(mn, ws['up'])
        act = torch.clamp_min(gate, 0.0)
        act = act * act * up
        normed = rms(act, norms['mlp.ffn_sub_norm'])
        h = h + F.linear(normed, ws['down'])
        del ws, norms, xn, q, k, v, k_rep, v_rep, scores, probs, out, an, mn, gate, up, act, normed
    hn = rms(h, torch.from_numpy(st.bf16('model.norm.weight')))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        emb = torch.from_numpy(st.embed_u16()).view(torch.bfloat16)
    logits = F.linear(hn.to(torch.bfloat16), emb).float()
    return h.numpy(), logits.numpy()


def test_reference(rt, prompts, threads=6):
    """Argmax / top-5 / top-5 set of our decode logits vs fp32 torch reference."""
    model = rt._get_model('decode', False)
    eng = FastEngineC(model, max_len=64)
    out = {'ok': True, 'threads': threads, 'prompts': []}
    for prompt in prompts:
        ids = rt.encode(prompt, add_bos=False)
        for p in range(len(ids) - 1):
            eng.step_fused(ids[p], p, threads=threads, do_lm_head=False)
        logits = eng.step_fused(ids[-1], len(ids) - 1, threads=threads, do_lm_head=True).copy()
        h_ours = eng.h.copy()
        t0 = time.perf_counter()
        h_ref, l_ref = torch_ref_logits(rt.st, ids, torch_threads=max(1, threads))
        l_ref = l_ref[-1]
        dt = time.perf_counter() - t0
        top5_ours = [int(i) for i in np.argsort(-logits)[:5]]
        top5_ref = [int(i) for i in np.argsort(-l_ref)[:5]]
        h_rel, h_max = _rel(h_ref[-1], h_ours)
        l_rel, l_max = _rel(l_ref, logits)
        rec = {
            'prompt': prompt, 'tokens': len(ids), 'ref_seconds': round(dt, 2),
            'argmax_ours': int(logits.argmax()), 'argmax_ref': int(l_ref.argmax()),
            'argmax_equal': bool(int(logits.argmax()) == int(l_ref.argmax())),
            'top5_ours': top5_ours, 'top5_ref': top5_ref,
            'top5_order_equal': top5_ours == top5_ref,
            'top5_set_equal': set(top5_ours) == set(top5_ref),
            'hidden_last_rel_l2': h_rel, 'hidden_last_max_abs': h_max,
            'logits_rel_l2': l_rel, 'logits_max_abs': l_max,
        }
        out['prompts'].append(rec)
        out['ok'] &= bool(rec['argmax_equal'] and rec['top5_set_equal'] and l_rel < 5e-3)
    return out


def test_generate_smoke(rt, prompt='The capital of France is', threads=6):
    """generate / stream / prefill / batch_generate smoke + cross-path consistency."""
    out = {'ok': True}
    g = rt.generate(prompt, max_new_tokens=6, threads=threads, add_bos=False)
    g2 = rt.generate(prompt, max_new_tokens=6, threads=threads, add_bos=False)
    events = list(rt.generate(prompt, max_new_tokens=6, threads=threads, add_bos=False,
                              stream=True, stop_on_eos=False))
    stream_ids = [e[1] for e in events]
    pieces = []
    r_cb = rt.generate(prompt, max_new_tokens=6, threads=threads, add_bos=False, stream=True,
                       on_token=lambda i, t, p: pieces.append(p), stop_on_eos=False)
    out['tokens'] = g.token_ids
    out['text'] = g.text
    out['deterministic'] = g.token_ids == g2.token_ids
    out['stream_equal'] = stream_ids == g.token_ids
    out['callback_equal'] = r_cb.token_ids == g.token_ids and ''.join(pieces) == g.text
    out['ms_per_token'] = round(g.ms_per_token, 2)
    out['tokens_per_s'] = round(g.tokens_per_s, 2)
    # decode-based logits for first token vs prefill (mode-1 codes vs mode-0 codes)
    pr = rt.prefill(rt.encode(prompt, add_bos=False), threads=threads, do_lm_head=True)
    top5_pre = [int(i) for i in np.argsort(-pr.logits)[:5]]
    out['prefill_lms'] = round(pr.ms, 1)
    out['prefill_tokens_per_s'] = round(pr.tokens_per_s, 2)
    out['prefill_argmax'] = int(pr.logits.argmax())
    out['prefill_first_token_equal'] = bool(int(pr.logits.argmax()) == g.token_ids[0])
    out['prefill_top5'] = top5_pre
    out['first_token'] = int(g.token_ids[0])
    # batch_generate: equal-length prompts
    prompts = [prompt, 'A quick brown fox jumps over', 'In the beginning God created the']
    ids_b = [rt.encode(p, add_bos=False) for p in prompts]
    mlen = min(len(x) for x in ids_b)
    ids_b = [x[:mlen] for x in ids_b]
    single = [rt.generate(x, max_new_tokens=4, threads=threads, stop_on_eos=False) for x in ids_b]
    br = rt.batch_generate(ids_b, max_new_tokens=4, threads=threads, stop_on_eos=False)
    out['batch'] = {
        'B': br.B, 'ms_per_step': round(br.ms_per_step, 1), 'tokens_per_s': round(br.tokens_per_s, 2),
        'first_tokens_single': [int(s.token_ids[0]) for s in single],
        'first_tokens_batch': [int(r['token_ids'][0]) for r in br.results],
        'first_token_match': [int(s.token_ids[0]) == int(r['token_ids'][0])
                              for s, r in zip(single, br.results)],
        'texts': [r['text'] for r in br.results],
    }
    out['batch_first_token_all_match'] = all(out['batch']['first_token_match'])
    # batch differs from single only by k4/T4 vs k5/T8 summation order; argmax must agree
    out['ok'] = bool(out['deterministic'] and out['stream_equal'] and out['callback_equal']
                     and out['prefill_first_token_equal'] and out['batch_first_token_all_match'])
    return out


def run_selftest(model_dir=None, threads=6, reference=True, verbose=True):
    rt = Runtime(model_dir=model_dir, threads=threads)
    report = {'threads': threads, 'ok': True}
    try:
        def say(section, res):
            ok = bool(res.get('ok', True))
            report['ok'] &= ok
            report[section] = res
            if verbose:
                print(f'[selftest] {section}: {"OK" if ok else "FAIL"}', flush=True)
                if section == 'kernels':
                    print(f'  {sum(c["ok"] for c in res["checks"])}/{len(res["checks"])} exact-int / MT checks passed')
                elif section == 'pool_unroll':
                    for r in res['prompt_results']:
                        print(f'  vs {r["vs"]}: hidden_bit_exact={r["hidden_bit_exact"]} '
                              f'logits_bit_exact={r["logits_bit_exact"]} argmax={r["argmax"]}')
                elif section == 'batch_pool':
                    for c in res['cases']:
                        print(f'  B={c["B"]} vs {c["vs"]}: hidden_bit_exact={c["hidden_bit_exact"]} '
                              f'logits_bit_exact={c["logits_bit_exact"]}')
                elif section == 'reference':
                    for p in res['prompts']:
                        print(f'  "{p["prompt"][:40]}": argmax {p["argmax_ours"]} vs {p["argmax_ref"]} '
                              f'equal={p["argmax_equal"]} top5_set_equal={p["top5_set_equal"]} '
                              f'hidden_rel={p["hidden_last_rel_l2"]:.2e} logits_rel={p["logits_rel_l2"]:.2e} '
                              f'({p["ref_seconds"]}s)')
                elif section == 'generate':
                    print(f'  tokens={res["tokens"]} text={res["text"]!r} {res["ms_per_token"]} ms/tok '
                          f'prefill={res["prefill_lms"]} ms batch_match={res["batch_first_token_all_match"]}')

        say('kernels', test_kernel_exact_int(threads=(2, 6, 12)))
        say('pool_unroll', test_decode_pool_bit_exact(rt, threads=threads, prompts=[
            rt.encode('The capital of France is', add_bos=True),
            rt.encode('In the beginning God created the heaven and the earth.', add_bos=True)[:12],
        ]))
        pre_model = rt._get_model('prefill', False)
        bprompts = ['The capital of France is', 'A quick brown fox jumps over',
                    'In the beginning God created the', 'Quantum mechanics is a theory',
                    'The quick brown fox jumps over', 'Once upon a time there was a',
                    'Machine learning models are trained', 'The weather today is very nice']
        ids_list = []
        for p in bprompts:
            x = rt.encode(p, add_bos=False)
            x = (x + [13] * 6)[:6]
            ids_list.append(x)
        say('batch_pool', test_batch_pool_bit_exact(pre_model, ids_list, threads=threads, max_len=32))
        if reference:
            say('reference', test_reference(rt, ['The capital of France is',
                                                 'In the beginning God created the heaven'], threads=threads))
        say('generate', test_generate_smoke(rt, threads=threads))
    finally:
        rt.close()
    report['ok'] = bool(report['ok'])
    return report
