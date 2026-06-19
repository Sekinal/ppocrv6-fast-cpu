"""Optimized PP-OCRv6 OCR on CPU: OpenVINO detection -> crop -> OpenVINO recognition.

Modes:
  "exact" : fp32 everywhere. Detection bit-equivalent to native; recognition text-identical.
  "fast"  : bf16. ~2x faster; detections identical, recognition near-identical (rare errors
            on the hardest characters — stylized fonts, some CJK punctuation).

Two correctness details that matter (both match native PP-OCRv6):
  * crops use cv2.warpPerspective(..., INTER_CUBIC, BORDER_REPLICATE)
  * recognition runs each crop at its natural width (width-bucketed to a multiple of 64 so
    OpenVINO caches a handful of shapes). Padding every crop to a global/batch-max width
    corrupts the CTC decode — process per-crop.
"""
import os

import cv2
import numpy as np
import openvino as ov

from .common import (processor, model_ids, onnx_paths, DEFAULT_TIER,
                     LIMIT_SIDE_LEN, LIMIT_TYPE, MAX_SIDE_LIMIT, THRESH, BOX_THRESH, UNCLIP_RATIO)

_REC_WMULT = 64


def crop_box(img_bgr, box):
    """Native PP-OCRv6 get_rotate_crop_image (INTER_CUBIC + BORDER_REPLICATE) -> RGB crop."""
    box = np.array(box, dtype=np.float32)
    w = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
    h = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    crop = cv2.warpPerspective(img_bgr, cv2.getPerspectiveTransform(box, dst), (w, h),
                               borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if crop.shape[0] * 1.0 / crop.shape[1] >= 1.5:
        crop = np.rot90(crop)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


class OCR:
    def __init__(self, tier=DEFAULT_TIER, mode="exact", threads=None):
        assert mode in ("exact", "fast")
        prec = "f32" if mode == "exact" else "bf16"
        if threads is None:
            threads = os.cpu_count() // 2 or 1  # physical cores
        det_id, rec_id = model_ids(tier)
        det_onnx, rec_onnx = onnx_paths(tier)
        if not (os.path.exists(det_onnx) and os.path.exists(rec_onnx)):
            raise FileNotFoundError(
                f"ONNX models for tier '{tier}' not found. Run:  python -m ppocrv6_fast.export --tier {tier}")
        core = ov.Core()
        cfg = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": threads,
               "INFERENCE_PRECISION_HINT": prec}
        self._det = core.compile_model(core.read_model(det_onnx), "CPU", cfg)
        self._det_o = self._det.outputs[0]
        self._rec = core.compile_model(core.read_model(rec_onnx), "CPU", cfg)
        self._rec_o = self._rec.outputs[0]
        self._det_ip = processor(det_id)
        self._rec_ip = processor(rec_id)
        self.tier = tier
        self.mode = mode
        self.threads = threads

    # ---- detection ----
    def detect(self, image):
        """image: path or RGB/BGR ndarray. Returns boxes [N,4,2] int32."""
        from PIL import Image
        if isinstance(image, str):
            pil = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil = Image.fromarray(image[..., ::-1] if image.ndim == 3 else image).convert("RGB")
        else:
            pil = image.convert("RGB")
        mi = self._det_ip(images=[pil], return_tensors="pt", limit_side_len=LIMIT_SIDE_LEN,
                          limit_type=LIMIT_TYPE, max_side_limit=MAX_SIDE_LIMIT)
        pv = mi["pixel_values"].numpy().astype(np.float32)
        prob = self._det(pv)[self._det_o]
        return self._db_postprocess(prob, mi["target_sizes"])

    def _db_postprocess(self, prob, target_sizes):
        import torch
        from transformers.modeling_outputs import BaseModelOutputWithNoAttention
        out = BaseModelOutputWithNoAttention(last_hidden_state=torch.from_numpy(np.ascontiguousarray(prob)))
        preds = self._det_ip.post_process_object_detection(
            out, threshold=THRESH, target_sizes=torch.as_tensor(np.asarray(target_sizes)),
            box_threshold=BOX_THRESH, unclip_ratio=UNCLIP_RATIO)
        return preds[0]["boxes"].numpy().astype(np.int32)

    # ---- recognition ----
    def recognize(self, crops_rgb):
        """crops_rgb: list of RGB ndarrays -> list of (text, score)."""
        from PIL import Image
        results = []
        for c in crops_rgb:
            mi = self._rec_ip(images=[Image.fromarray(c)], return_tensors="pt")
            pv = mi["pixel_values"].numpy().astype(np.float32)
            w = pv.shape[3]
            wb = ((w + _REC_WMULT - 1) // _REC_WMULT) * _REC_WMULT
            if wb > w:
                pv = np.pad(pv, ((0, 0), (0, 0), (0, 0), (0, wb - w)))
            logits = self._rec(pv)[self._rec_o]
            results.append(self._ctc_decode(logits))
        return results

    def _ctc_decode(self, logits):
        import torch
        from transformers.modeling_outputs import BaseModelOutputWithNoAttention
        out = BaseModelOutputWithNoAttention(last_hidden_state=torch.from_numpy(np.ascontiguousarray(logits)))
        r = self._rec_ip.post_process_text_recognition(out)[0]
        return r["text"], float(r["score"])

    # ---- full OCR ----
    def __call__(self, image):
        """Run full OCR. Returns list of {box, text, score}."""
        if isinstance(image, str):
            img_bgr = cv2.imread(image)
        elif isinstance(image, np.ndarray):
            img_bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        boxes = self.detect(image)
        crops = [crop_box(img_bgr, b) for b in boxes]
        texts = self.recognize(crops)
        return [{"box": b.tolist(), "text": t, "score": s} for b, (t, s) in zip(boxes, texts)]
