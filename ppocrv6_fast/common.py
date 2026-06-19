"""Shared config + the HuggingFace image processors (preprocess + post-process),
reused verbatim from PP-OCRv6 so the pipeline is identical to native apart from the
core conv math running on OpenVINO."""
import os

DET_ID = os.environ.get("PPOCR_DET_ID", "PaddlePaddle/PP-OCRv6_medium_det_safetensors")
REC_ID = os.environ.get("PPOCR_REC_ID", "PaddlePaddle/PP-OCRv6_medium_rec_safetensors")

MODELS_DIR = os.environ.get("PPOCR_MODELS_DIR",
                            os.path.join(os.path.dirname(os.path.dirname(__file__)), "models"))
DET_ONNX = os.path.join(MODELS_DIR, "ppocrv6_det.onnx")
REC_ONNX = os.path.join(MODELS_DIR, "ppocrv6_rec.onnx")

# detector pre/post defaults (from PP-OCRv6_medium_det inference.yml)
LIMIT_SIDE_LEN, LIMIT_TYPE, MAX_SIDE_LIMIT = 960, "max", 4000
THRESH, BOX_THRESH, UNCLIP_RATIO = 0.2, 0.45, 1.4

_det_ip = None
_rec_ip = None


def det_processor():
    global _det_ip
    if _det_ip is None:
        from transformers import AutoImageProcessor
        _det_ip = AutoImageProcessor.from_pretrained(DET_ID)
    return _det_ip


def rec_processor():
    global _rec_ip
    if _rec_ip is None:
        from transformers import AutoImageProcessor
        _rec_ip = AutoImageProcessor.from_pretrained(REC_ID)
    return _rec_ip
