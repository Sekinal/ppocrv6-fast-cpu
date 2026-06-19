# ⚡ ppocrv6-fast-cpu

**Fast, lossless CPU inference for [PP-OCRv6](https://huggingface.co/PaddlePaddle) (text detection + recognition) — 2–4× faster than native PyTorch, with the *same output*.**

No GPU. No accuracy loss in `exact` mode. Runs on commodity CPUs via [OpenVINO](https://github.com/openvinotoolkit/openvino). Plug-and-play: two commands and you're doing full-page OCR.

```bash
uv sync
python -m ppocrv6_fast.export                       # downloads PP-OCRv6 + builds optimized ONNX (once)
python -m ppocrv6_fast.ocr examples/sample.jpg      # full OCR (detect + recognize)
python -m ppocrv6_fast.visualize examples/sample.jpg --out result.png
```

> **Two model tiers, first-class.** Add `--tier small` to any command for the lightweight tier (~5× faster, near-identical on clean documents); `--tier medium` (default) is the most accurate. Export builds whichever tier you ask for: `python -m ppocrv6_fast.export --tier small`. See [BENCHMARK.md](BENCHMARK.md) for the full statistical comparison.

![PP-OCRv6 fast CPU OCR — detected text lines + recognition](docs/demo.png)

*Full-page OCR on a CPU: detection boxes + recognized text, produced by `ppocrv6_fast.visualize` on the bundled `examples/sample.jpg`.*

---

## Results

Measured on an **AMD Ryzen 7 8845HS (Zen 4, 8 cores, AVX-512-BF16)**, 8 threads, validated **text-for-text against native PP-OCRv6**.

### Per-stage speedup (vs native PyTorch on CPU)

| Stage | Native (PyTorch) | `exact` (fp32) | `fast` (bf16) |
|---|---|---|---|
| **Detection** (model) | 529 ms | **268 ms · 2.0×** | **131 ms · 4.0×** |
| **Recognition** (per text line) | 119 ms | **33 ms · 3.6×** | **19 ms · 6.3×** |

### Full-page OCR (dense document, 11 text lines)

| Config | Detection | Recognition | **Total** | Speedup | Accuracy vs native |
|---|---|---|---|---|---|
| Native (PyTorch) | ~600 ms | ~1300 ms | **~2000 ms** | 1× | — |
| **`exact`** (fp32) | ~280 ms | ~700 ms | **~980 ms** | **~2.0×** | **100% text-identical** |
| **`fast`** (bf16) | ~150 ms | ~330 ms | **~460 ms** | **~4.3×** | identical boxes; rare 1-char diffs on stylized/CJK glyphs |

> Lighter pages (few text lines) hit **~7×** because recognition (the dominant cost) scales with line count.

### How it compares to hosted OCR (why self-host)

| | This repo (self-host) | Mistral OCR 3 | AWS Textract / Google / Azure |
|---|---|---|---|
| Cost / 1k pages | **your compute (~$0.01–0.03)** | $1–2 | $1.50 (basic) → $15–50 (forms/tables) |
| Data leaves your network | **no** | yes (cloud API) | yes (cloud API) |
| On-prem / air-gapped | **yes** | no | no |
| GPU required | **no** | n/a | n/a |
| Throughput | ~3 pages/s per 8-core box, scales linearly w/ cores | API limits | API limits |

Self-hosting wins on **cost at volume, privacy/sovereignty, and on-prem** — at the price of running it yourself.

---

## Install

```bash
git clone https://github.com/Sekinal/ppocrv6-fast-cpu
cd ppocrv6-fast-cpu
uv sync            # or: pip install -e .  (Torch CPU wheels: see pyproject)
```

## Usage

**CLI**
```bash
python -m ppocrv6_fast.export                          # one-time: build ONNX (medium); add --tier small for the small tier
python -m ppocrv6_fast.ocr page.jpg --mode exact       # exact (lossless) | fast (bf16)
python -m ppocrv6_fast.ocr page.jpg --tier small       # lightweight tier (~5× faster)
python -m ppocrv6_fast.benchmark page.jpg              # reproduce the speed numbers
```

**Python**
```python
from ppocrv6_fast import OCR

ocr = OCR(tier="medium", mode="exact")   # tier: "small" | "medium"   mode: "exact" | "fast"
for r in ocr("page.jpg"):
    print(r["text"], r["score"], r["box"])
```

---

## How it works

The pipeline is `image → detect (DB) → crop text lines → recognize (CTC) → text`. All the heavy compute (convolutions) runs on **OpenVINO/oneDNN AVX-512 kernels**; pre/post-processing reuses the **exact HuggingFace PP-OCRv6 processors**, so the only thing that changes vs native is *how the convs are executed*.

Key optimizations:

1. **bf16 inference** (`fast` mode) — ~2× on AVX-512-BF16 CPUs; detection boxes stay identical (DB post-process is robust to the rounding).
2. **Lossless structural reparameterization** (`reparam.py`) — RepLKFPN's IntraclassBlocks sum 3 parallel convs per group; these fuse *exactly* into one conv (9 → 3 convs/block). Plus Conv+BN folding (OpenVINO).
3. **Per-crop dynamic-width recognition** — text crops vary wildly in width. Padding them all to a common width *corrupts the CTC decode*; instead each crop runs at its **natural width**, bucketed to a multiple of 64 so OpenVINO caches a handful of shapes (no recompile thrash). This was a real ~1.4× + accuracy fix.
4. **Native-matched cropping** — `cv2.warpPerspective(INTER_CUBIC, BORDER_REPLICATE)`, bit-identical to PP-OCRv6, so text matches exactly.

## Modes

| Mode | Precision | Accuracy | Use when |
|---|---|---|---|
| `exact` | fp32 | **100% text-identical to native** | you need guaranteed parity |
| `fast` | bf16 | identical boxes; ~99%+ char-identical (rare misses on the *hardest* glyphs — stylized fonts, some CJK punctuation) | latency/cost matters and tiny CER is acceptable |

## CPU compatibility

| Technique | Needs | Notes |
|---|---|---|
| `exact` (fp32) + reparam | any x86 (AVX2+) / ARM | works everywhere, fastest with AVX-512 |
| `fast` (bf16 2× speedup) | **AVX-512-BF16** | AMD Zen 4 (Genoa/Ryzen 7000+), Intel Cooper Lake / Sapphire Rapids+. On older CPUs bf16 falls back to fp32 speed. |

8 threads (= physical cores) is optimal; hyperthreading / oversubscription does **not** help (compute-bound). For throughput, run one process per ~8-core group — concurrency on a fixed core count only costs RAM.

## Reproduce

```bash
python -m ppocrv6_fast.export
python -m ppocrv6_fast.benchmark your_pages/*.jpg
```

## Caveats (honest)

- Numbers above are on Zen 4; **absolute latency depends on your CPU** (cores, AVX-512-BF16, memory bandwidth).
- `fast`/bf16 is **near-lossless, not bit-lossless** — it can flip ~1 character on the hardest glyphs. Use `exact` if you need guaranteed parity.
- This wraps the **public** PP-OCRv6 model (Apache-2.0). It does not include a custom-trained model — the speed comes from the inference path, not a new model.

## About PP-OCRv6 (the model this accelerates)

This repo runs the official **[PP-OCRv6](https://huggingface.co/PaddlePaddle)** models unchanged — it only optimizes *how* they execute on CPU. Details from the model cards ([detection](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors), [recognition](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors)):

| | PP-OCRv6 (medium) |
|---|---|
| **Detection** | LCNetV4 backbone + RepLKFPN neck · 15.5M params |
| **Recognition** | SVTR-based CTC head |
| **Languages** | **48** — incl. Chinese, English, Japanese, Traditional Chinese, ancient text; handwritten + printed |
| **Text types** | printed, handwritten, rotated, curved, artistic, emoji, dot-matrix / industrial |
| **Accuracy** | 86.2% detection Hmean, 83.2% recognition accuracy (medium tier; +4.6% / +5.1% over PP-OCRv5_server) |
| **Paper** | *[PP-OCRv6: From 1.5M to 34.5M Parameters, Surpassing Billion-Scale VLMs on OCR Tasks](https://arxiv.org/abs/2606.13108)* (arXiv 2606.13108) |
| **License** | Apache-2.0 |

> Default models here are the **`medium`** tier. The **`small`** tier (det 2.46M / rec 5.28M params) is a first-class option via `--tier small` — ~5× faster and near-identical on clean documents (see [BENCHMARK.md](BENCHMARK.md)). The lossless `exact`-mode optimizations apply to both tiers.

## License & credits

Apache-2.0. Built on **[PaddleOCR / PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR)** by the PaddlePaddle team (Apache-2.0) and **[OpenVINO](https://github.com/openvinotoolkit/openvino)**. This repo is an independent, optimized CPU inference path — not affiliated with PaddlePaddle. The bundled `examples/sample.jpg` is from the PaddleOCR repository (Apache-2.0).
