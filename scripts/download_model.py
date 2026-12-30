#!/usr/bin/env python3
"""Download BitNet-2B4T weights + tokenizer into models/_cache/bitnet-2b4t.

Weights are large (~1.2 GB) and are not part of this repository. By default the
script fetches `model.safetensors`, `tokenizer.json` and `config.json` from
microsoft/bitnet-b1.58-2B-4T on Hugging Face. Pass --repo/--out to override.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --out D:/models/bitnet-2b4t
Then:
    python -m lut_bitnet build-cache
"""
import argparse
import os
import sys
import urllib.request

DEFAULT_REPO = 'microsoft/bitnet-b1.58-2B-4T'
FILES = ['model.safetensors', 'tokenizer.json', 'config.json']


def default_out():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, 'models', '_cache', 'bitnet-2b4t')


def fetch(repo, filename, out_dir, force=False):
    dst = os.path.join(out_dir, filename)
    if os.path.exists(dst) and not force:
        print(f'[skip] {filename} already exists ({os.path.getsize(dst) / 2**20:.1f} MiB)')
        return dst
    os.makedirs(out_dir, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=repo, filename=filename, local_dir=out_dir)
        print(f'[ok] {filename} -> {path}')
        return path
    except Exception as e:
        print(f'[info] huggingface_hub unavailable/failed ({e}); using direct download')
    url = f'https://huggingface.co/{repo}/resolve/main/{filename}?download=true'
    tmp = dst + '.part'
    print(f'[get] {url}')
    with urllib.request.urlopen(url) as r, open(tmp, 'wb') as f:
        total = int(r.headers.get('Content-Length') or 0)
        done = 0
        while True:
            chunk = r.read(8 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f'\r  {filename}: {done / 2**20:.1f}/{total / 2**20:.1f} MiB ({100 * done / total:.0f}%)', end='', flush=True)
    print()
    os.replace(tmp, dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=os.environ.get('LUT_BITNET_HF_REPO', DEFAULT_REPO))
    ap.add_argument('--out', default=default_out())
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    print(f'repo={args.repo} out={out}')
    for fn in FILES:
        fetch(args.repo, fn, out, force=args.force)
    print('done. Next: python -m lut_bitnet build-cache --model-dir', out)


if __name__ == '__main__':
    sys.exit(main())
