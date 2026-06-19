"""Reproduce the speed numbers: per-stage + end-to-end latency, exact vs fast.
  python -m ppocrv6_fast.benchmark <image> [<image> ...]
"""
import argparse
import sys
import time

import numpy as np

from .pipeline import OCR


def bench(ocr, images, iters=8):
    for im in images:
        ocr(im)  # warm all shapes
    per = []
    for _ in range(iters):
        for im in images:
            t0 = time.perf_counter()
            ocr(im)
            per.append(time.perf_counter() - t0)
    return np.median(per) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--tier", choices=["small","medium"], default="medium")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    print(f"{'mode':10s} {'ms/page (median)':>18s} {'pages/s':>10s}")
    for mode in ("exact", "fast"):
        ocr = OCR(tier=args.tier, mode=mode, threads=args.threads)
        ms = bench(ocr, args.images)
        print(f"{mode:10s} {ms:18.0f} {1000/ms:10.2f}", flush=True)
    print("\nexact = fp32 (lossless). fast = bf16 (needs AVX512-BF16 CPU; rare errors on hardest chars).")


if __name__ == "__main__":
    main()
