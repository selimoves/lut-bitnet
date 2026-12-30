"""Command line interface: python -m lut_bitnet {generate,prefill,bench,selftest,build-cache,info}."""
import argparse
import json
import os
import sys

from . import __version__


def _add_common(p):
    p.add_argument('--model-dir', default=None, help='dir with model.safetensors, tokenizer.json, lut_codes/')
    p.add_argument('--threads', '-t', type=int, default=6, help='worker threads (default 6; 12 for 6C/12T)')
    p.add_argument('--compiled', action='store_true', help='use compiled (dead-channel) codes')


def cmd_generate(args):
    from .engine import Runtime
    rt = Runtime(model_dir=args.model_dir, threads=args.threads, compiled=args.compiled,
                 add_bos=not args.no_bos)
    try:
        if args.json:
            res = rt.generate(args.prompt, max_new_tokens=args.max_new_tokens, threads=args.threads,
                              compiled=args.compiled or None, stop_on_eos=not args.no_eos_stop)
            print(json.dumps(res.as_dict(), ensure_ascii=False))
            return 0
        sys.stdout.write(args.prompt if not args.no_echo else '')
        sys.stdout.flush()
        last = [-1]

        def on_token(i, tok, piece):
            last[0] = i
            sys.stdout.write(piece)
            sys.stdout.flush()
        res = rt.generate(args.prompt, max_new_tokens=args.max_new_tokens, threads=args.threads,
                          compiled=args.compiled or None, stream=True, on_token=on_token,
                          stop_on_eos=not args.no_eos_stop)
        if not args.no_echo:
            sys.stdout.write('\n')
        else:
            sys.stdout.write('\n')
        sys.stdout.flush()
        if not args.quiet:
            sys.stderr.write(
                f'[{len(res.token_ids)} tokens, {res.ms_per_token:.1f} ms/token, {res.tokens_per_s:.2f} tok/s, '
                f'{res.threads} threads, compiled={res.compiled}, stop={res.stop_reason}]\n')
        return 0
    finally:
        rt.close()


def cmd_prefill(args):
    from .engine import Runtime
    rt = Runtime(model_dir=args.model_dir, threads=args.threads, compiled=args.compiled,
                 add_bos=not args.no_bos)
    try:
        res = rt.prefill(args.prompt, threads=args.threads, compiled=args.compiled or None,
                         do_lm_head=True)
        top5 = res.last_token_top5()
        if args.json:
            d = {'tokens': res.tokens, 'ms': res.ms, 'tokens_per_s': res.tokens_per_s,
                 'threads': res.threads, 'compiled': res.compiled, 'top5': top5}
            print(json.dumps(d, ensure_ascii=False))
        else:
            print(f'prefill: {res.tokens} tokens in {res.ms:.1f} ms ({res.tokens_per_s:.1f} tok/s), '
                  f'{res.threads} threads, compiled={res.compiled}')
            print('last-token top-5:', ', '.join(f'{t}:{p:.3f}' for t, p in top5))
        return 0
    finally:
        rt.close()


def cmd_bench(args):
    from .bench import benchmark
    out = benchmark(model_dir=args.model_dir, threads=tuple(int(x) for x in args.threads.split(',')),
                    reps=args.reps, out=args.out, csv_path=args.csv, quick=args.quick,
                    skip_nll=args.skip_nll, skip_batch=args.skip_batch,
                    skip_decode=args.skip_decode, skip_prefill=args.skip_prefill,
                    verbose=not args.quiet, quiet_wait=args.quiet_wait,
                    quiet_threshold=args.quiet_threshold, high_priority=not args.normal_priority)
    return 0 if out else 1


def cmd_selftest(args):
    from .selftest import run_selftest
    report = run_selftest(model_dir=args.model_dir, threads=args.threads,
                          reference=not args.no_reference, verbose=True)
    if args.json_out:
        with open(args.json_out, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    print('SELFTEST', 'PASS' if report['ok'] else 'FAIL')
    return 0 if report['ok'] else 1


def cmd_build_cache(args):
    from ._model import build_cache, default_model_dir
    out = build_cache(model_dir=args.model_dir or default_model_dir(),
                      what=tuple(x.strip() for x in args.what.split(',') if x.strip()),
                      force=args.force)
    if args.json_out:
        with open(args.json_out, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    return 0


def cmd_info(args):
    from ._dll import find_dll
    from ._model import default_model_dir, mem_info, cache_dir_for
    d = args.model_dir or default_model_dir()
    info = {'lut_bitnet_version': __version__, 'dll': find_dll(), 'model_dir': os.path.abspath(d),
            'model_dir_exists': os.path.isdir(d), 'mem': mem_info()}
    for mode in ('decode', 'prefill'):
        for kind in ('full', 'comp'):
            cdir = cache_dir_for(d, mode, kind == 'comp')
            n = len([f for f in os.listdir(cdir) if f.endswith('.bin')]) if os.path.isdir(cdir) else 0
            nbytes = sum(os.path.getsize(os.path.join(cdir, f)) for f in os.listdir(cdir)) if n else 0
            info[f'cache_{mode}_{kind}'] = {'files': n, 'mib': round(nbytes / 2 ** 20, 1)}
    print(json.dumps(info, ensure_ascii=False, indent=1))
    return 0


def build_parser():
    prog = 'lut-bitnet' if os.path.basename(sys.argv[0]).lower().startswith('lut-bitnet') else 'python -m lut_bitnet'
    p = argparse.ArgumentParser(prog=prog,
                                description='BitNet-2B4T exact FP32-LUT CPU runtime')
    p.add_argument('--version', action='version', version=__version__)
    sub = p.add_subparsers(dest='cmd', required=True)

    g = sub.add_parser('generate', help='greedy generation with streaming tokens')
    g.add_argument('prompt')
    g.add_argument('-n', '--max-new-tokens', type=int, default=32)
    _add_common(g)
    g.add_argument('--no-bos', action='store_true', help='do not prepend <|begin_of_text|> for text prompts')
    g.add_argument('--no-eos-stop', action='store_true')
    g.add_argument('--no-echo', action='store_true', help='print only generated text')
    g.add_argument('--json', action='store_true')
    g.add_argument('--quiet', action='store_true')
    g.set_defaults(fn=cmd_generate)

    pr = sub.add_parser('prefill', help='whole-prompt forward, print last-token top-5')
    pr.add_argument('prompt')
    _add_common(pr)
    pr.add_argument('--no-bos', action='store_true')
    pr.add_argument('--json', action='store_true')
    pr.set_defaults(fn=cmd_prefill)

    b = sub.add_parser('bench', help='reproducible paired benchmark (decode/prefill/batch/NLL)')
    b.add_argument('--threads', default='6,12')
    b.add_argument('--reps', type=int, default=None)
    b.add_argument('--model-dir', default=None)
    b.add_argument('--out', default=None, help='JSON path (default ../03_results.json next to 03_runtime)')
    b.add_argument('--csv', default=None, help='CSV path (default next to JSON)')
    b.add_argument('--quick', action='store_true', help='fewer reps, skip NLL')
    b.add_argument('--skip-nll', action='store_true')
    b.add_argument('--skip-batch', action='store_true')
    b.add_argument('--skip-decode', action='store_true')
    b.add_argument('--skip-prefill', action='store_true')
    b.add_argument('--quiet', action='store_true')
    b.add_argument('--quiet-wait', type=float, default=180.0,
                   help='max seconds to wait for CPU load < threshold before each block (0 = no waiting)')
    b.add_argument('--quiet-threshold', type=float, default=15.0, help='CPU load %% threshold for waiting')
    b.add_argument('--normal-priority', action='store_true', help='do not raise to HIGH_PRIORITY_CLASS')
    b.set_defaults(fn=cmd_bench)

    s = sub.add_parser('selftest', help='kernels, bit-exactness, torch reference, smoke tests')
    s.add_argument('--model-dir', default=None)
    s.add_argument('--threads', type=int, default=6)
    s.add_argument('--no-reference', action='store_true', help='skip the slow fp32 torch reference')
    s.add_argument('--json-out', default=None)
    s.set_defaults(fn=cmd_selftest)

    c = sub.add_parser('build-cache', help='build lut_codes caches from model.safetensors')
    c.add_argument('--model-dir', default=None)
    c.add_argument('--what', default='decode_full,prefill_full',
                   help='comma list of decode_full,decode_comp,prefill_full,prefill_comp')
    c.add_argument('--force', action='store_true')
    c.add_argument('--json-out', default=None)
    c.set_defaults(fn=cmd_build_cache)

    i = sub.add_parser('info', help='show DLL and cache status')
    i.add_argument('--model-dir', default=None)
    i.set_defaults(fn=cmd_info)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (FileNotFoundError, ValueError, ImportError) as e:
        sys.stderr.write(f'error: {e}\n')
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
