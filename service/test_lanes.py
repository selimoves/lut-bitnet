#!/usr/bin/env python3
"""4-lane (B<=4) vs forced 8-lane service decode: bit-exactness + paired timing.

Usage:
  python service/test_lanes.py --threads 6 --reps 5
  python service/test_lanes.py --threads 6,12 --kv-dtype bf16 --skip-bench
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import service as sv

r9 = sv.r9


def check_bit_exact(eng, tok, stream, nt):
    prefix48 = sv.chat_prefix_ids(tok)
    lens = [12, 17, 23, 29, 34]
    out = {}
    for B in (1, 2, 3, 4):
        pr = [list(prefix48[:8]) + [int(x) for x in stream[3000 + i * 71:
                                                             3000 + i * 71 + lens[i] - 8]]
              for i in range(B)]
        lg0 = [eng.prefill(i, pr[i], 0, nt, do_lm_head=True) for i in range(B)]
        for i in range(B):
            eng.prefill(B + i, pr[i], 0, nt, do_lm_head=True)
        t4 = [int(x.argmax()) for x in lg0]
        t8 = list(t4)
        p4 = [len(p) for p in pr]
        p8 = list(p4)
        g4, g8 = [[t] for t in t4], [[t] for t in t8]
        lg_eq = h_eq = True
        for _ in range(5):
            lg4 = eng.decode_batch(list(range(B)), p4, t4, nt, do_lm_head=True)
            h4 = eng.h[:B].copy()
            lg8 = eng.decode_batch([B + i for i in range(B)], p8, t8, nt, do_lm_head=True,
                                   force8=True)
            h8 = eng.h[:B].copy()
            lg_eq = lg_eq and bool(np.array_equal(lg4, lg8))
            h_eq = h_eq and bool(np.array_equal(h4, h8))
            t4 = [int(x.argmax()) for x in lg4]
            t8 = [int(x.argmax()) for x in lg8]
            for i in range(B):
                g4[i].append(t4[i]); g8[i].append(t8[i])
            p4 = [x + 1 for x in p4]
            p8 = [x + 1 for x in p8]
        out[f"B{B}"] = {"logits_bit_exact": lg_eq, "hidden_bit_exact": h_eq,
                        "greedy_equal": bool(g4 == g8), "steps": 5}
    return out


def bench(eng, prompt, nt, reps):
    Bs = (1, 2, 3, 4, 8)
    P = len(prompt)
    for i in range(8):
        eng.prefill(i, prompt, 0, nt, do_lm_head=False)
    tokens = [int(prompt[P - 1 - (b % 4)]) for b in range(8)]
    times = {B: {"4lane": [], "b8": []} for B in Bs}
    # warmup
    for B in Bs:
        eng.decode_batch(list(range(B)), [P] * B, tokens[:B], nt, do_lm_head=True)
    ls = sv.LoadSampler(0.2)
    ls.start()
    for _ in range(reps):
        for B in Bs:
            slots, pos, tk = list(range(B)), [P] * B, tokens[:B]
            order = ("4lane", "b8") if B <= 4 else ("b8", "4lane")
            for tag in order:
                t0 = time.perf_counter()
                eng.decode_batch(slots, pos, tk, nt, do_lm_head=True, force8=(tag == "b8"))
                dt = time.perf_counter() - t0
                times[B][tag].append(dt * 1000.0)
    ls.stop()
    res = {}
    for B in Bs:
        a8 = float(np.median(times[B]["b8"]))
        if B <= 4:
            a4 = float(np.median(times[B]["4lane"]))
            res[f"B{B}"] = {
                "b8_ms": a8, "b4lane_ms": a4, "speedup": a8 / a4,
                "b8_tok_s": B * 1000.0 / a8, "b4lane_tok_s": B * 1000.0 / a4,
                "b8_runs_ms": [round(x, 1) for x in times[B]["b8"]],
                "b4lane_runs_ms": [round(x, 1) for x in times[B]["4lane"]]}
        else:
            a4 = float(np.median(times[B]["4lane"]))
            res[f"B{B}"] = {
                "default_ms": a8, "force8_ms": a4, "ratio": a4 / a8,
                "default_tok_s": B * 1000.0 / a8,
                "default_runs_ms": [round(x, 1) for x in times[B]["b8"]]}
    res["load"] = ls.stats()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="6")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--kv-dtype", choices=list(sv.KV_DTYPES), default="fp32")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    nt_first = int(args.threads.split(",")[0])
    eng = sv.SvcEngine(kv_dtype=args.kv_dtype)
    tok = r9.get_tokenizer()
    stream = sv.wiki_stream(tok)
    out = {"kv_dtype": args.kv_dtype, "bit_exact": check_bit_exact(eng, tok, stream, nt_first),
           "bench": {}}
    out["all_bit_exact"] = all(v["logits_bit_exact"] and v["hidden_bit_exact"]
                               and v["greedy_equal"] for v in out["bit_exact"].values())
    b1a = sv.B1FastStream(eng)
    b1b = sv.B1FastStream(eng)
    out["dec_model_reused"] = bool(b1a.dec_model is b1b.dec_model
                                   and getattr(eng, "_dec_model", None) is b1a.dec_model)
    b1a.free()
    b1b.free()
    print("[lanes] bit_exact", json.dumps(out["bit_exact"]), "all:", out["all_bit_exact"],
          "dec_model_reused:", out["dec_model_reused"])
    if not args.skip_bench:
        prompt = [int(x) for x in stream[100:164]]
        for nt in (int(x) for x in args.threads.split(",")):
            out["bench"][str(nt)] = bench(eng, prompt, nt, args.reps)
            print(f"[lanes] threads={nt} load={out['bench'][str(nt)]['load']['load_mean']:.0f}%")
            for B in (1, 2, 3, 4, 8):
                r = out["bench"][str(nt)][f"B{B}"]
                if B <= 4:
                    print(f"  B={B}: b8={r['b8_ms']:.1f}ms ({r['b8_tok_s']:.2f} tok/s) "
                          f"4lane={r['b4lane_ms']:.1f}ms ({r['b4lane_tok_s']:.2f} tok/s) "
                          f"x{r['speedup']:.2f}")
                else:
                    print(f"  B=8: default={r['default_ms']:.1f}ms "
                          f"({r['default_tok_s']:.2f} tok/s) force8/default={r['ratio']:.3f}")
    if args.json:
        sv.write_json(args.json, out)
    sys.exit(0 if (out["all_bit_exact"] and out["dec_model_reused"]) else 1)


if __name__ == "__main__":
    main()
