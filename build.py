#!/usr/bin/env python3
"""Build the BitNet LUT C core (lut_bitnet/csrc/bitnet_lut.c) into build/bitnet_lut.dll.

Windows + MSYS2 UCRT64 GCC is the tested toolchain. libgomp and winpthread are linked
statically so the DLL has no MinGW runtime dependencies beyond the UCRT.
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'lut_bitnet', 'csrc', 'bitnet_lut.c')
INC = os.path.join(HERE, 'lut_bitnet', 'csrc')
OUT_DIR = os.path.join(HERE, 'build')
OUT = os.path.join(OUT_DIR, 'bitnet_lut.dll')

CFLAGS = ['-O3', '-march=native', '-funroll-loops', '-fopenmp', '-static-libgcc', '-shared']
LDFLAGS = ['-lm', '-Wl,-Bstatic', '-lgomp', '-lwinpthread', '-Wl,-Bdynamic']


def find_gcc():
    cand = os.environ.get('CC')
    if cand and os.path.exists(cand):
        return cand
    for name in ('gcc', 'gcc.exe'):
        p = shutil.which(name)
        if p:
            return p
    for p in (r'C:\msys64\ucrt64\bin\gcc.exe', r'C:\msys64\mingw64\bin\gcc.exe'):
        if os.path.exists(p):
            return p
    return None


def build(out=OUT, verbose=True):
    if sys.platform != 'win32':
        raise SystemExit('build.py: this runtime is tested on Windows (MSYS2 UCRT64 GCC) only; '
                         'the spin pool uses Win32 threads, so Linux needs a port.')
    gcc = find_gcc()
    if not gcc:
        raise SystemExit('gcc not found. Install MSYS2 UCRT64 (pacman -S mingw-w64-ucrt-x86_64-gcc) '
                         'or set CC=C:\\msys64\\ucrt64\\bin\\gcc.exe')
    for f in (SRC, os.path.join(INC, 'bitnet_lut.h')):
        if not os.path.exists(f):
            raise SystemExit(f'missing source file: {f}')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = [gcc, *CFLAGS, '-I', INC, '-o', out, SRC, *LDFLAGS]
    if verbose:
        print(' '.join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit(f'gcc failed (exit {r.returncode}); command: {" ".join(cmd)}')
    if r.stderr.strip():
        sys.stderr.write(r.stderr)
    if verbose:
        print(f'built {out} ({os.path.getsize(out) / 1024:.0f} KiB)')
    return out


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    build(out)
