"""Download PP-OCRv6 det+rec from HuggingFace and export optimized ONNX:
  - detector: structural reparameterization (lossless) -> dynamic H/W ONNX
  - recognizer: dynamic-WIDTH ONNX (so each crop runs at its natural width)
Run once: `python -m ppocrv6_fast.export`
"""
import os

import torch

from .common import DET_ID, REC_ID, MODELS_DIR, DET_ONNX, REC_ONNX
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


def export_detector():
    from transformers import AutoModelForObjectDetection
    print(f"[det] loading {DET_ID} ...")
    m = AutoModelForObjectDetection.from_pretrained(DET_ID).eval()
    m = reparameterize(m)  # lossless conv fusion
    wrap = _Wrap(m).eval()
    print("[det] exporting ONNX (dynamic H/W) ...")
    with torch.inference_mode():
        torch.onnx.export(
            wrap, (torch.randn(1, 3, 960, 608),), DET_ONNX,
            input_names=["pixel_values"], output_names=["prob"],
            dynamic_axes={"pixel_values": {0: "N", 2: "H", 3: "W"},
                          "prob": {0: "N", 2: "H", 3: "W"}},
            opset_version=17, do_constant_folding=True)
    _slim(DET_ONNX)
    print(f"[det] -> {DET_ONNX}")


def export_recognizer():
    from transformers import AutoModelForTextRecognition
    print(f"[rec] loading {REC_ID} ...")
    m = AutoModelForTextRecognition.from_pretrained(REC_ID).eval()
    wrap = _Wrap(m).eval()
    print("[rec] exporting ONNX (dynamic width) ...")
    with torch.inference_mode():
        torch.onnx.export(
            wrap, (torch.randn(1, 3, 48, 320),), REC_ONNX,
            input_names=["pixel_values"], output_names=["logits"],
            dynamic_axes={"pixel_values": {0: "N", 3: "W"}, "logits": {0: "N", 1: "T"}},
            opset_version=17, do_constant_folding=True)
    _slim(REC_ONNX)
    print(f"[rec] -> {REC_ONNX}")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    export_detector()
    export_recognizer()
    print("Done. Run:  python -m ppocrv6_fast.ocr <image>")


if __name__ == "__main__":
    main()
