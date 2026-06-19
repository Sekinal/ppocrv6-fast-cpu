"""Download a PP-OCRv6 tier from HuggingFace and export optimized ONNX:
  - detector:   reparameterization (lossless; no-op for tiers without IntraclassBlocks) -> dynamic H/W
  - recognizer: dynamic-WIDTH ONNX (each crop runs at its natural width)
Run: `python -m ppocrv6_fast.export --tier medium`  (or small)
"""
import argparse
import os

import torch

from .common import model_ids, onnx_paths, DEFAULT_TIER
from .reparam import reparameterize


class _Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values):
        return self.m(pixel_values=pixel_values).last_hidden_state


def _slim(path):
    try:
        import onnxslim
        onnxslim.slim(path, output_model=path)
    except Exception as e:
        print(f"  (onnxslim skipped: {e})")


def export_tier(tier):
    from transformers import AutoModelForObjectDetection, AutoModelForTextRecognition
    det_id, rec_id = model_ids(tier)
    det_onnx, rec_onnx = onnx_paths(tier)
    os.makedirs(os.path.dirname(det_onnx), exist_ok=True)

    print(f"[{tier}/det] loading {det_id} ...")
    det = reparameterize(AutoModelForObjectDetection.from_pretrained(det_id).eval())
    with torch.inference_mode():
        torch.onnx.export(
            _Wrap(det).eval(), (torch.randn(1, 3, 960, 608),), det_onnx,
            input_names=["pixel_values"], output_names=["prob"],
            dynamic_axes={"pixel_values": {0: "N", 2: "H", 3: "W"}, "prob": {0: "N", 2: "H", 3: "W"}},
            opset_version=17, do_constant_folding=True)
    _slim(det_onnx)
    print(f"[{tier}/det] -> {det_onnx}")

    print(f"[{tier}/rec] loading {rec_id} ...")
    rec = AutoModelForTextRecognition.from_pretrained(rec_id).eval()
    with torch.inference_mode():
        torch.onnx.export(
            _Wrap(rec).eval(), (torch.randn(1, 3, 48, 320),), rec_onnx,
            input_names=["pixel_values"], output_names=["logits"],
            dynamic_axes={"pixel_values": {0: "N", 3: "W"}, "logits": {0: "N", 1: "T"}},
            opset_version=17, do_constant_folding=True)
    _slim(rec_onnx)
    print(f"[{tier}/rec] -> {rec_onnx}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["small", "medium"], default=DEFAULT_TIER)
    args = ap.parse_args()
    export_tier(args.tier)
    print(f"Done. Run:  python -m ppocrv6_fast.ocr <image> --tier {args.tier}")


if __name__ == "__main__":
    main()
