"""CLI: run OCR on an image.  python -m ppocrv6_fast.ocr <image> [--mode exact|fast]"""
import argparse
import time

from .pipeline import OCR


def main():
    ap = argparse.ArgumentParser(description="PP-OCRv6 fast CPU OCR")
    ap.add_argument("image")
    ap.add_argument("--tier", choices=["small","medium"], default="medium")
    ap.add_argument("--mode", choices=["exact", "fast"], default="exact")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    ocr = OCR(tier=args.tier, mode=args.mode, threads=args.threads)
    ocr(args.image)  # warm
    t0 = time.perf_counter()
    results = ocr(args.image)
    dt = (time.perf_counter() - t0) * 1000

    print(f"# {len(results)} text regions  |  mode={args.mode}  |  {dt:.0f} ms")
    for r in results:
        print(f"  [{r['score']:.2f}] {r['text']}")


if __name__ == "__main__":
    main()
