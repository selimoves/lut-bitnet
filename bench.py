#!/usr/bin/env python3
"""Reproducible benchmark entry point (see lut_bitnet/bench.py).

Usage (from 03_runtime/):
    python bench.py                       # full run, writes ../03_results.json + .csv
    python bench.py --quick               # 4 reps, skips NLL
    python bench.py --threads 6,12 --reps 12 --out ../03_results.json
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from lut_bitnet.cli import main  # noqa: E402

if __name__ == '__main__':
    # Reuse the CLI parser for bench-specific flags but default to `bench` with no subcommand.
    argv = sys.argv[1:]
    if not argv or argv[0].startswith('-'):
        argv = ['bench'] + argv
    sys.exit(main(argv))
