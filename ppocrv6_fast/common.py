"""Shared config: model tiers, ONNX paths, and the HuggingFace image processors
(reused verbatim from PP-OCRv6 so pre/post-processing is identical to native)."""
import os

# PP-OCRv6 tiers (detection + recognition HF repos)
TIERS = {
    "small":  ("PaddlePaddle/PP-OCRv6_small_det_safetensors",  "PaddlePaddle/PP-OCRv6_small_rec_safetensors"),
    "medium": ("PaddlePaddle/PP-OCRv6_medium_det_safetensors", "PaddlePaddle/PP-OCRv6_medium_rec_safetensors"),
}
DEFAULT_TIER = os.environ.get("PPOCR_TIER", "medium")

MODELS_DIR = os.environ.get("PPOCR_MODELS_DIR",
                            os.path.join(os.path.dirname(os.path.dirname(__file__)), "models"))

# detector pre/post defaults (from PP-OCRv6 inference.yml)
LIMIT_SIDE_LEN, LIMIT_TYPE, MAX_SIDE_LIMIT = 960, "max", 4000
THRESH, BOX_THRESH, UNCLIP_RATIO = 0.2, 0.45, 1.4


def model_ids(tier):
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; choose from {list(TIERS)}")
    det, rec = TIERS[tier]
    # optional override for custom / fine-tuned models
    return os.environ.get("PPOCR_DET_ID", det), os.environ.get("PPOCR_REC_ID", rec)


def onnx_paths(tier):
    d = os.path.join(MODELS_DIR, tier)
    return os.path.join(d, "det.onnx"), os.path.join(d, "rec.onnx")


_proc_cache = {}


def processor(model_id):
    if model_id not in _proc_cache:
        from transformers import AutoImageProcessor
        _proc_cache[model_id] = AutoImageProcessor.from_pretrained(model_id)
    return _proc_cache[model_id]
