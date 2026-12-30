#!/usr/bin/env python3
"""bf16 KV cache tests + accuracy / memory / speed comparison vs fp32 (service layer).

Usage:
  python service/test_bf16.py                  # all (pack + accuracy + speed + memory)
  python service/test_bf16.py --what pack      # fast checks only (pack/unpack, KV layout)
  python service/test_bf16.py --threads 6 --out service/bf16_results.json
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import service as sv
import compat as r9


def log(*a):
    print(*a, flush=True)


def wiki_valid_stream(tok):
    """WikiText-2 valid token stream (env LUT_BITNET_WIKI_VALID, then the ai-research
    parquet sitting next to this repo), falling back to service.wiki_stream."""
    cands = []
    if os.environ.get("LUT_BITNET_WIKI_VALID"):
        cands.append(os.environ["LUT_BITNET_WIKI_VALID"])
    cands += [os.path.join(os.path.dirname(ROOT), "ai-research", "data", "wikitext2",
                           "raw", "valid.parquet"),
              os.path.join(ROOT, "data", "wikitext2", "raw", "valid.parquet")]
    for p in cands:
        if os.path.exists(p):
            try:
                import pyarrow.parquet as pq
                text = "".join(pq.read_table(p).column("text").to_pylist())
                ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.int64)
                if len(ids) > 5000:
                    return ids
            except Exception as e:
                log("[wiki_valid] fallback:", e)
    return sv.wiki_stream(tok)


def child_mem(dtype):
    """Fresh-process RSS delta of building a SvcEngine (KV pool allocated)."""
    mem0 = r9.mem_info()
    t0 = time.perf_counter()
    eng = sv.SvcEngine(kv_dtype=dtype)
    load_s = time.perf_counter() - t0
    mem1 = r9.mem_info()
    # commit the KV pool pages so RSS reflects the actual KV allocation
    eng.kv[:] = 1
    memk = r9.mem_info()
    ids = [int(x) for x in sv.wiki_stream(r9.get_tokenizer())[:64]]
    eng.prefill(0, ids, 0, 6)
    mem2 = r9.mem_info()
    blk = eng.extract_block(0, 0)
    log(json.dumps({
        "dtype": dtype, "load_s": load_s, "kv_pool_bytes": eng.kv_pool_bytes,
        "kv_bytes_per_token": eng.kv_bytes_per_token,
        "kv_bytes_per_block": eng.kv_bytes_per_block,
        "payload_nbytes": int(blk.nbytes), "payload_dtype": str(blk.dtype),
        "rss_start_mb": mem0["working_set_mb"], "rss_after_load_mb": mem1["working_set_mb"],
        "rss_after_kv_commit_mb": memk["working_set_mb"],
        "rss_after_prefill_mb": mem2["working_set_mb"],
        "rss_delta_load_mb": round(mem1["working_set_mb"] - mem0["working_set_mb"], 1),
        "rss_delta_kv_commit_mb": round(memk["working_set_mb"] - mem1["working_set_mb"], 1),
        "rss_peak_mb": mem2["peak_working_set_mb"],
        "kv_pool_mib": round(eng.kv_pool_bytes / 2 ** 20, 2),
    }))


def run_pack():
    """pack/unpack RNE units, memory ratios, C-vs-numpy exact packing of layer-0 KV."""
    unit = sv.check_bf16_unit()
    # RNE tie cases against Python round-to-nearest-even reference on raw bits
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2 ** 31, size=4096, dtype=np.uint32)  # finite positive floats
    f = bits.view(np.float32)
    u = sv.bf16_pack_np(f)
    ref = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    assert np.array_equal(u, ref)

    # C packer: fp32 prefill layer-0 K/V -> numpy RNE pack == bf16 engine layer-0 K/V
    stream = wiki_valid_stream(r9.get_tokenizer())
    ids = [int(x) for x in stream[:64]]
    e32 = sv.SvcEngine(kv_dtype="fp32")
    e32.prefill(0, ids, 0, 6)
    blk32 = e32.extract_block(0, 0)[0].copy()  # layer 0 [2, 16, 640] fp32
    del e32
    import gc
    gc.collect()
    e16 = sv.SvcEngine(kv_dtype="bf16")
    e16.prefill(0, ids, 0, 6)
    blk16 = e16.extract_block(0, 0)[0].copy()
    packed = sv.bf16_pack_np(blk32)
    c_pack_exact = bool(np.array_equal(packed, blk16))
    assert c_pack_exact
    assert e16.kv_pool_bytes * 2 == int(8 * 30 * 2 * 224 * 640 * 4)
    assert e16.kv_bytes_per_token * 2 == sv.KV_BYTES_PER_TOKEN
    assert e16.kv_bytes_per_block * 2 == sv.KV_BYTES_PER_BLOCK
    # 16-token prefix block payloads are exactly 2x smaller
    payload16 = [e16.extract_block(0, b) for b in range(4)]
    log("[pack] C==numpy RNE exact, layer-0 K/V exact; bf16 block", payload16[0].nbytes,
        "fp32 block", sv.KV_BYTES_PER_BLOCK)
    return {"unit": unit, "c_vs_numpy_pack_exact": c_pack_exact,
            "prefix_block_bytes_bf16": sv.KV_BYTES_PER_BLOCK_BF16,
            "prefix_block_bytes_fp32": sv.KV_BYTES_PER_BLOCK}


def run_memory():
    out = {}
    for dt in ("fp32", "bf16"):
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--mem-child", dt],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stdout + r.stderr)
        line = [l for l in r.stdout.splitlines() if l.startswith("{")][-1]
        out[dt] = json.loads(line)
        log("[mem]", dt, out[dt])
    out["kv_pool_ratio_fp32_over_bf16"] = out["fp32"]["kv_pool_bytes"] / out["bf16"]["kv_pool_bytes"]
    out["rss_saved_mb_after_kv_commit"] = round(
        out["fp32"]["rss_after_kv_commit_mb"] - out["bf16"]["rss_after_kv_commit_mb"], 1)
    out["rss_saved_mb_after_prefill"] = round(
        out["fp32"]["rss_after_prefill_mb"] - out["bf16"]["rss_after_prefill_mb"], 1)
    return out


def _greedy_logits(eng, prompt, G, nt, slot=0):
    lg = eng.prefill(slot, prompt, 0, nt, do_lm_head=True)
    h = eng.h[:len(prompt)].copy()
    toks = [int(lg.argmax())]
    logits = [lg.copy()]
    pos = len(prompt)
    while len(toks) < G and toks[-1] != sv.EOS:
        lg = eng.decode_batch([slot], [pos], [toks[-1]], nt, do_lm_head=True)[0]
        logits.append(lg.copy())
        toks.append(int(lg.argmax()))
        pos += 1
    return toks[:G], logits, h


def _accuracy_one(dtype, prompts, G, nt):
    eng = sv.SvcEngine(kv_dtype=dtype)
    res = []
    for p in prompts:
        toks, logits, h = _greedy_logits(eng, p, G, nt, slot=0)
        res.append({"toks": toks, "logits": np.stack(logits), "h": h})
    del eng
    import gc
    gc.collect()
    return res


def _nll_steps(dtype, windows, nt):
    """Teacher-forced NLL on 8x64 token windows via service prefill + decode_batch."""
    eng = sv.SvcEngine(kv_dtype=dtype)
    nlls, preds = [], []
    for wi, w in enumerate(windows):
        toks = [int(x) for x in w]
        lg = eng.prefill(0, [toks[0]], 0, nt, do_lm_head=True)
        for i in range(1, len(toks)):
            x = lg.astype(np.float64)
            mx = x.max()
            lse = mx + np.log(np.exp(x - mx).sum())
            nlls.append(float(lse - x[toks[i]]))
            preds.append(int(lg.argmax()))
            if i < len(toks) - 1:
                lg = eng.decode_batch([0], [i], [toks[i]], nt, do_lm_head=True)[0]
    del eng
    import gc
    gc.collect()
    return np.asarray(nlls), preds


def run_accuracy(nt):
    tok = r9.get_tokenizer()
    stream = wiki_valid_stream(tok)
    prefix48 = sv.chat_prefix_ids(tok)
    prompts = []
    for i in range(4):
        off = 2000 + i * 393
        prompts.append(list(prefix48[:32]) + [int(x) for x in stream[off:off + 40]])
    for i in range(2):
        off = 6000 + i * 511
        prompts.append([int(x) for x in stream[off + 24:off + 72]])
    G = 12
    r32 = _accuracy_one("fp32", prompts, G, nt)
    r16 = _accuracy_one("bf16", prompts, G, nt)

    gen_equal, tok_match, tok_total = 0, 0, 0
    arg_agree, arg_total = 0, 0
    max_abs, max_rel, h_max_rel, h_max_abs = 0.0, 0.0, 0.0, 0.0
    per_prompt = []
    for i, (a, b) in enumerate(zip(r32, r16)):
        eq = a["toks"] == b["toks"]
        gen_equal += int(eq)
        tok_total += len(a["toks"])
        tok_match += sum(int(x == y) for x, y in zip(a["toks"], b["toks"]))
        n = min(len(a["logits"]), len(b["logits"]))
        for s in range(n):
            d = np.abs(a["logits"][s] - b["logits"][s])
            ma = float(d.max())
            mr = float(ma / max(1e-12, float(np.abs(a["logits"][s]).max())))
            max_abs, max_rel = max(max_abs, ma), max(max_rel, mr)
            arg_agree += int(int(a["logits"][s].argmax()) == int(b["logits"][s].argmax()))
            arg_total += 1
        dh = np.abs(a["h"] - b["h"])
        h_max_abs = max(h_max_abs, float(dh.max()))
        h_max_rel = max(h_max_rel, float(dh.max() / max(1e-12, float(np.abs(a["h"]).max()))))
        per_prompt.append({"i": i, "prompt_len": len(prompts[i]), "gen_equal": bool(eq),
                           "tokens_equal": int(sum(int(x == y) for x, y in zip(a["toks"], b["toks"]))),
                           "gen_len": len(a["toks"])})
    out = {
        "threads": nt, "prompts": len(prompts), "G": G,
        "greedy_sequences_identical": f"{gen_equal}/{len(prompts)}",
        "greedy_tokens_identical": f"{tok_match}/{tok_total}",
        "argmax_agree_prefill_plus_decode": f"{arg_agree}/{arg_total}",
        "logits_max_abs_diff": max_abs, "logits_max_rel_diff": max_rel,
        "hidden_max_abs_diff": h_max_abs, "hidden_max_rel_diff": h_max_rel,
        "per_prompt": per_prompt,
    }
    log("[acc-gen]", {k: v for k, v in out.items() if k != "per_prompt"})

    # 8 x 64 WikiText-2 valid windows, teacher-forced NLL
    w0 = 10000
    windows = [stream[w0 + i * 64:w0 + (i + 1) * 64] for i in range(8)]
    n32, p32 = _nll_steps("fp32", windows, nt)
    n16, p16 = _nll_steps("bf16", windows, nt)
    nll32, nll16 = float(n32.mean()), float(n16.mean())
    pp32, pp16 = float(np.exp(nll32)), float(np.exp(nll16))
    agree = sum(int(a == b) for a, b in zip(p32, p16))
    out["nll"] = {
        "windows": 8, "window_tokens": 64, "scored_tokens": int(len(n32)),
        "fp32_nll": nll32, "bf16_nll": nll16, "delta_nll": nll16 - nll32,
        "fp32_ppl": pp32, "bf16_ppl": pp16,
        "ppl_relative_change_pct": (pp16 / pp32 - 1.0) * 100.0,
        "max_abs_nll_diff_per_token": float(np.max(np.abs(n16 - n32))),
        "argmax_agree": f"{agree}/{len(p32)}",
    }
    log("[acc-nll]", out["nll"])
    return out


def run_speed(nt):
    """Paired interleaved timings with both engines loaded (fp32 first, reversed order
    on odd rounds)."""
    e32 = sv.SvcEngine(kv_dtype="fp32")
    e16 = sv.SvcEngine(kv_dtype="bf16")
    eng = {"fp32": e32, "bf16": e16}
    tok = r9.get_tokenizer()
    stream = wiki_valid_stream(tok)
    p128 = [int(x) for x in stream[:128]]
    # warmup
    for dt in ("fp32", "bf16"):
        eng[dt].prefill(0, p128, 0, nt)
        eng[dt].decode_batch([0], [128], [int(p128[-1])], nt)
    t_pre = {"fp32": [], "bf16": []}
    t_dec1 = {"fp32": [], "bf16": []}
    t_dec8 = {"fp32": [], "bf16": []}
    for rd in range(4):
        order = ("fp32", "bf16") if rd % 2 == 0 else ("bf16", "fp32")
        for dt in order:
            e = eng[dt]
            t0 = time.perf_counter()
            e.prefill(0, p128, 0, nt)
            t_pre[dt].append(time.perf_counter() - t0)
            # B=1 decode, 8 steps from pos 128
            toks = [int(p128[-1])]
            pos = 128
            t0 = time.perf_counter()
            for _ in range(8):
                lg = e.decode_batch([0], [pos], [toks[-1]], nt)
                toks.append(int(lg.argmax()))
                pos += 1
            t_dec1[dt].append((time.perf_counter() - t0) / 8.0)
        # B=8 batch decode: prefilled slots 0..7 with varied lengths (same prompts both)
        prompts = []
        off = 3000
        for i in range(8):
            n = 48 + (i % 4) * 16
            prompts.append([int(x) for x in stream[off:off + n]])
            off += 97
        for dt in order:
            e = eng[dt]
            for i, p in enumerate(prompts):
                e.prefill(i, p, 0, nt, do_lm_head=False)
            toks = [int(p[-1]) for p in prompts]
            positions = [len(p) for p in prompts]
            t0 = time.perf_counter()
            for _ in range(8):
                lg = e.decode_batch(list(range(8)), positions, toks, nt)
                toks = [int(x.argmax()) for x in lg]
                positions = [x + 1 for x in positions]
            t_dec8[dt].append((time.perf_counter() - t0) / 8.0)
    out = {"threads": nt, "reps": 4,
           "prefill_S128_ms_mean": {dt: float(np.mean(t_pre[dt]) * 1000) for dt in t_pre},
           "decode_B1_ms_mean": {dt: float(np.mean(t_dec1[dt]) * 1000) for dt in t_dec1},
           "decode_B8_ms_mean": {dt: float(np.mean(t_dec8[dt]) * 1000) for dt in t_dec8}}
    for k in ("prefill_S128_ms_mean", "decode_B1_ms_mean", "decode_B8_ms_mean"):
        out[k]["bf16_over_fp32"] = out[k]["bf16"] / out[k]["fp32"]
        out[k]["fp32_over_bf16_speed"] = out[k]["fp32"] / out[k]["bf16"]
    log("[speed]", json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--what", choices=["all", "pack", "accuracy", "speed", "memory"], default="all")
    ap.add_argument("--out", default=os.path.join(HERE, "bf16_results.json"))
    ap.add_argument("--mem-child", choices=["fp32", "bf16"], default=None)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    if args.mem_child:
        child_mem(args.mem_child)
        return
    res = {"threads": args.threads}
    if args.what in ("all", "pack"):
        res["pack"] = run_pack()
    if args.what in ("all", "memory"):
        res["memory"] = run_memory()
    if args.what in ("all", "accuracy"):
        res["accuracy"] = run_accuracy(args.threads)
    if args.what in ("all", "speed"):
        res["speed"] = run_speed(args.threads)
    if not args.no_save:
        old = sv.read_json(args.out) if os.path.exists(args.out) else {}
        old.update(res)
        sv.write_json(args.out, old)
        log("[test_bf16] wrote", args.out)
    log("[test_bf16] OK")


if __name__ == "__main__":
    main()
