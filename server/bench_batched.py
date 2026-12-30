"""Benchmark batched_server.py vs sequential http_server.py (8 concurrent requests).

Starts each server in a subprocess (clean process memory), sends N concurrent requests
(threads), records wall time, throughput, per-request latency, TTFT and process RSS/peak.
Also runs a paired refill-vs-static comparison on the batched server (R > B).

Run from repo root (env LUT_BITNET_MODEL_DIR or --model-dir):
  python server/bench_batched.py --threads 6,12 --reps 2 --out server/bench_results.json
  python server/bench_batched.py --skip-refill --reps 1
"""
import argparse
import ctypes
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS = [
    'What is the capital of France?',
    'Explain in one or two sentences why the sky looks blue during the day and red at sunset.',
    'List three prime numbers between ten and thirty.',
    'Write a short sentence about a robot learning to paint.',
    'What are the main differences between a list and a dictionary in Python?',
    'Name two oceans and one river.',
    'Summarize the story of Romeo and Juliet in two sentences.',
    'Why does ice float on water?',
    'Describe the water cycle in one short paragraph.',
    'What is the difference between weather and climate?',
    'Name three planets in the solar system and one fact about each.',
    'Why do seasons change on Earth?',
    'What is photosynthesis and why is it important for life on Earth?',
    'Give one example of a renewable energy source and explain how it works.',
    'What is the largest ocean on Earth?',
    'Explain what a prime number is in one sentence.',
]
GS16 = [16, 24, 20, 18, 22, 16, 24, 20, 18, 22, 16, 24, 20, 18, 16, 22]
LOG = lambda *a: print(*a, flush=True)


def proc_mem_mb(pid):
    """(working_set_mb, peak_working_set_mb) of another process, or (-1, -1)."""
    if os.name == 'nt':
        class PMC(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                        ('PeakWorkingSetSize', ctypes.c_size_t),
                        ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t),
                        ('PeakPagefileUsage', ctypes.c_size_t)]
        k32 = ctypes.windll.kernel32
        for access in (0x0400 | 0x0010, 0x1000):
            h = k32.OpenProcess(access, False, int(pid))
            if h:
                try:
                    pmc = PMC()
                    pmc.cb = ctypes.sizeof(PMC)
                    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                        h, ctypes.byref(pmc), pmc.cb)
                    if ok:
                        return (pmc.WorkingSetSize / 2 ** 20,
                                pmc.PeakWorkingSetSize / 2 ** 20)
                finally:
                    k32.CloseHandle(h)
        return (-1.0, -1.0)
    try:
        vals = {}
        with open('/proc/%d/status' % int(pid)) as f:
            for line in f:
                if line.startswith(('VmRSS:', 'VmHWM:')):
                    k, v = line.split(':', 1)
                    vals[k] = float(v.split()[0]) / 1024.0
        return (vals.get('VmRSS', -1.0), vals.get('VmHWM', -1.0))
    except OSError:
        return (-1.0, -1.0)


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http_json(base, method, path, obj=None, timeout=180):
    data = json.dumps(obj).encode('utf-8') if obj is not None else None
    headers = {'Content-Type': 'application/json'} if obj is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def start_server(kind, args, threads, batch_size=8, policy='refill', admit_order='longest',
                 prefix_len=0, cache_blocks=64):
    port = free_port()
    env = dict(os.environ)
    if args.model_dir:
        env['LUT_BITNET_MODEL_DIR'] = os.path.abspath(args.model_dir)
    md = ['--model-dir', os.path.abspath(args.model_dir)] if args.model_dir else []
    if kind == 'sequential':
        cmd = [sys.executable, os.path.join(ROOT, 'server', 'http_server.py'),
               '--host', '127.0.0.1', '--port', str(port), '--threads', str(threads)] + md
    else:
        cmd = [sys.executable, os.path.join(ROOT, 'server', 'batched_server.py'),
               '--host', '127.0.0.1', '--port', str(port), '--threads', str(threads),
               '--batch-size', str(batch_size), '--max-wait-ms', str(args.max_wait_ms),
               '--kv-dtype', args.kv_dtype, '--cache-blocks', str(cache_blocks),
               '--prefix-len', str(prefix_len), '--policy', policy,
               '--admit-order', admit_order, '--max-queue', '128'] + md
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    base = 'http://127.0.0.1:%d' % port
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read().decode('utf-8', 'replace')
            raise RuntimeError('%s server exited (%s): %s' % (kind, proc.returncode, err[-2000:]))
        try:
            if http_json(base, 'GET', '/health', timeout=2).get('status') == 'ok':
                break
        except Exception:
            time.sleep(0.1)
    else:
        proc.kill()
        raise RuntimeError('%s server did not become healthy' % kind)
    return proc, base, time.perf_counter() - t0


def stop_server(proc):
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
    try:
        proc.stderr.close()
    except Exception:
        pass


def stream_request(base, prompt, g, timeout=180):
    """Sequential http_server SSE request: client-side TTFT and latency."""
    t0 = time.perf_counter()
    body = json.dumps({'prompt': prompt, 'max_new_tokens': g, 'stream': True}).encode('utf-8')
    req = urllib.request.Request(base + '/generate', data=body,
                                 headers={'Content-Type': 'application/json'}, method='POST')
    ttft = None
    done = None
    event = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode('utf-8').rstrip('\r\n')
            if line.startswith('event: '):
                event = line[7:]
            elif line.startswith('data: '):
                data = json.loads(line[6:])
                if event == 'token' and ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                elif event == 'done':
                    done = data
    t_end = time.perf_counter()
    return {'t_start': t0, 't_end': t_end, 'ttft_ms': ttft,
            'latency_ms': (t_end - t0) * 1000.0,
            'gen_tokens': len(done['token_ids']) if done else 0,
            'stop_reason': done.get('stop_reason') if done else None}


def batched_request(base, prompt, g, timeout=180):
    """Batched server non-stream request: client latency + server-reported TTFT."""
    t0 = time.perf_counter()
    d = http_json(base, 'POST', '/generate', {'prompt': prompt, 'max_new_tokens': g},
                  timeout=timeout)
    t_end = time.perf_counter()
    return {'t_start': t0, 't_end': t_end, 'ttft_ms': d.get('ttft_ms'),
            'latency_ms': (t_end - t0) * 1000.0,
            'gen_tokens': len(d.get('token_ids', [])),
            'stop_reason': d.get('stop_reason'), 'batch_size': d.get('batch_size'),
            'server_ms': d.get('ms')}


def run_workload(base, prompts, gs, stream, sv):
    n = len(prompts)
    out = [None] * n
    start = threading.Event()
    barrier = threading.Barrier(n)

    def call(i):
        barrier.wait(30)
        start.wait(30)
        fn = stream_request if stream else batched_request
        out[i] = fn(base, prompts[i], gs[i])

    ths = [threading.Thread(target=call, args=(i,)) for i in range(n)]
    for t in ths:
        t.start()
    time.sleep(0.05)  # let all threads reach the barrier
    ls = sv.LoadSampler(0.1)
    ls.start()
    t_wall0 = time.perf_counter()
    start.set()
    for t in ths:
        t.join(240)
    t_wall1 = time.perf_counter()
    ls.stop()
    assert all(r is not None for r in out), 'some requests did not finish'
    wall = max(r['t_end'] for r in out) - t_wall0
    total_gen = sum(r['gen_tokens'] for r in out)
    lat = [r['latency_ms'] for r in out]
    ttft = [r['ttft_ms'] for r in out if r['ttft_ms'] is not None]
    res = {
        'wall_s': round(wall, 3),
        'total_gen_tokens': total_gen,
        'throughput_gen_tok_s': round(total_gen / wall, 3),
        'latency_ms_mean': round(float(sum(lat) / len(lat)), 1),
        'latency_ms_p50': round(sv.pct(lat, 50), 1),
        'latency_ms_p90': round(sv.pct(lat, 90), 1),
        'ttft_ms_mean': round(float(sum(ttft) / len(ttft)), 1) if ttft else None,
        'ttft_ms_p50': round(sv.pct(ttft, 50), 1) if ttft else None,
        'ttft_ms_p90': round(sv.pct(ttft, 90), 1) if ttft else None,
        'gen_tokens_per_req': [r['gen_tokens'] for r in out],
        'load': ls.stats(),
    }
    if not stream:
        res['batch_sizes'] = [r.get('batch_size') for r in out]
    return res


def run_once(kind, prompts, gs, threads, args, tag, policy='refill', admit_order='longest',
             batch_size=8, prefix_len=0, cache_blocks=64):
    proc, base, load_s = start_server(kind, args, threads, batch_size=batch_size,
                                      policy=policy, admit_order=admit_order,
                                      prefix_len=prefix_len, cache_blocks=cache_blocks)
    try:
        http_json(base, 'POST', '/generate',
                  {'prompt': 'The capital of France is', 'max_new_tokens': 2})
        rss0 = proc_mem_mb(proc.pid)
        res = run_workload(base, prompts, gs, stream=(kind == 'sequential'), sv=SV)
        rss1 = proc_mem_mb(proc.pid)
    finally:
        stop_server(proc)
    res.update({'tag': tag, 'kind': kind, 'threads': threads, 'policy': policy,
                'admit_order': admit_order, 'batch_size': batch_size,
                'prefix_len': prefix_len, 'load_s': round(load_s, 2),
                'rss_mb': round(rss1[0], 1), 'rss_peak_mb': round(rss1[1], 1),
                'rss_after_load_mb': round(rss0[0], 1)})
    LOG('[bench] %-28s wall=%6.2fs gen/s=%6.2f lat50=%7.0f ttft50=%7.0f '
        'rss_peak=%6.0fMB load=%2.0f%%' %
        (tag, res['wall_s'], res['throughput_gen_tok_s'], res['latency_ms_p50'],
         res['ttft_ms_p50'] or 0.0, res['rss_peak_mb'], res['load']['load_mean']))
    return res


def build_workloads(tok, sv):
    pref = sv.chat_prefix_ids(tok)
    pref_text = tok.decode(pref[:31], skip_special_tokens=False)
    prefix_prompts = [pref_text + '\n' + q for q in QUESTIONS]
    for p in prefix_prompts:
        got = tok.encode(p, add_special_tokens=True).ids[:32]
        assert got == [128000] + pref[:31], 'ChatML prefix does not round-trip'
    noprefix_prompts = list(QUESTIONS)
    return {'prefix': prefix_prompts, 'noprefix': noprefix_prompts}


def main(argv=None):
    global SV
    ap = argparse.ArgumentParser(description='Benchmark batched vs sequential HTTP server')
    ap.add_argument('--threads', default='6,12')
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--max-wait-ms', type=float, default=40.0)
    ap.add_argument('--kv-dtype', choices=('fp32', 'bf16'), default='fp32')
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'bench_results.json'))
    ap.add_argument('--skip-refill', action='store_true')
    args = ap.parse_args(argv)
    if args.model_dir:
        os.environ['LUT_BITNET_MODEL_DIR'] = os.path.abspath(args.model_dir)
    service_dir = os.path.join(ROOT, 'service')
    if service_dir not in sys.path:
        sys.path.insert(0, service_dir)
    import compat as r9
    import service as sv
    SV = sv
    tok = r9.get_tokenizer()
    workloads = build_workloads(tok, sv)
    threads_list = [int(x) for x in str(args.threads).split(',') if x.strip()]
    out = {
        'definition': {
            'requests': 8, 'max_new_tokens': GS16[:8],
            'prompts_prefix': '31-token ChatML prefix text (decoded) + question; with BOS = 32 '
                              'shared tokens, warmed in PrefixKVCache (--prefix-len 32)',
            'prompts_noprefix': 'distinct questions without common prefix (cache on, no warm)',
            'sequential': 'server/http_server.py (Runtime.generate B=1, serialized); workload sent '
                          'concurrently, each request stream=true for client-side TTFT',
            'batched': 'server/batched_server.py --policy refill --admit-order longest '
                       '--batch-size 8 --max-wait-ms %g; non-stream; TTFT from server response'
                       % args.max_wait_ms,
            'throughput': 'generated tokens / wall time (from release of all requests to last done)',
            'rss': 'whole server process working set / peak working set after workload (MB)',
            'load': 'host busy % sampled at 0.1 s during the workload (LoadSampler)',
            'kv_dtype': args.kv_dtype, 'reps': args.reps,
        },
        'runs': [],
    }

    def log_run(r):
        out['runs'].append(r)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=1)

    for scenario in ('prefix', 'noprefix'):
        prompts = workloads[scenario][:8]
        gs = GS16[:8]
        for threads in threads_list:
            for rep in range(args.reps):
                order = ['sequential', 'batched'] if rep % 2 == 0 else ['batched', 'sequential']
                for kind in order:
                    tag = '%s_%s_t%d_r%d' % (kind, scenario, threads, rep)
                    r = run_once(kind, prompts, gs, threads, args, tag,
                                 prefix_len=32 if scenario == 'prefix' else 0,
                                 cache_blocks=64)
                    r['scenario'] = scenario
                    r['rep'] = rep
                    log_run(r)

    if not args.skip_refill:
        for tag, nreq, bsz in (('r8_b4', 8, 4), ('r16_b8', 16, 8)):
            prompts = workloads['prefix'][:nreq]
            gs = GS16[:nreq]
            for rep in range(args.reps):
                order = ['static', 'refill'] if rep % 2 == 0 else ['refill', 'static']
                for policy in order:
                    tag_full = '%s_%s_t12_r%d' % (policy, tag, rep)
                    admit = 'fifo' if policy == 'static' else 'longest'
                    r = run_once('batched', prompts, gs, 12, args, tag_full,
                                 policy=policy, admit_order=admit, batch_size=bsz,
                                 prefix_len=32, cache_blocks=64)
                    r.update({'scenario': tag, 'rep': rep})
                    log_run(r)
    LOG('[bench] wrote', args.out)
    return 0


SV = None

if __name__ == '__main__':
    sys.exit(main())
