"""Fast CPU inference for PP-OCRv6 (detection + recognition) via OpenVINO."""
from .pipeline import OCR, crop_box

__all__ = ["OCR", "crop_box"]
__version__ = "0.1.0"
