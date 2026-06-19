"""Draw OCR results (boxes + recognized text) onto an image.
  python -m ppocrv6_fast.visualize <image> [--out demo.png] [--mode exact|fast]
"""
import argparse

import cv2
import numpy as np

from .pipeline import OCR


def draw(img_bgr, results):
    out = img_bgr.copy()
    for r in results:
        box = np.array(r["box"], dtype=np.int32)
        cv2.polylines(out, [box], isClosed=True, color=(0, 200, 0), thickness=2)
        x, y = int(box[:, 0].min()), int(box[:, 1].min())
        label = r["text"][:40]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x, y - th - 6), (x + tw + 4, y), (0, 200, 0), -1)
        cv2.putText(out, label, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="ocr_result.png")
    ap.add_argument("--tier", choices=["small","medium"], default="medium")
    ap.add_argument("--mode", choices=["exact", "fast"], default="exact")
    args = ap.parse_args()
    ocr = OCR(tier=args.tier, mode=args.mode)
    results = ocr(args.image)
    cv2.imwrite(args.out, draw(cv2.imread(args.image), results))
    print(f"{len(results)} regions -> {args.out}")


if __name__ == "__main__":
    main()
