# ⚡ ppocrv6-fast-cpu

**Fast, near-lossless CPU inference for [PP-OCRv6](https://huggingface.co/PaddlePaddle) (text detection + recognition) — 1.4× faster than native PyTorch in `exact`, up to 2.7× in `fast` (bf16).**

No GPU. `exact` mode is **>99.6% character-identical** to native PyTorch (vs ~1.04–1.11× and no real speedup from plain ONNX Runtime). Runs on commodity CPUs via [OpenVINO](https://github.com/openvinotoolkit/openvino). Plug-and-play: two commands and you're doing full-page OCR.

> 📊 **[Full statistical benchmark → BENCHMARK.md](BENCHMARK.md)** — 143 documents, two tiers × two modes, vs PyTorch / ONNX Runtime / RapidOCR, with 95% CIs and significance tests.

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

Measured on an **AMD Ryzen 7 8845HS (Zen 4, 8 cores, AVX-512-BF16)**, 8 threads, over a
**143-document benchmark** (131 dense arXiv pages + 12 scene/multilingual images), validated
against native PP-OCRv6. Full methodology, distributions, CIs and significance tests in
**[BENCHMARK.md](BENCHMARK.md)**.

### Speed: same model, different CPU engine (median latency, speedup vs PyTorch)

| Engine | small tier | medium tier |
|---|---|---|
| PyTorch (transformers) | 2038 ms · 1.00× | 7385 ms · 1.00× |
| ONNX Runtime (CPU) | 1965 ms · 1.04× | 6675 ms · 1.11× |
| **OpenVINO `exact`** (fp32) | **1458 ms · 1.40×** | **5126 ms · 1.44×** |
| **OpenVINO `fast`** (bf16) | **1026 ms · 1.99×** | **2779 ms · 2.66×** |

![Engine comparison](docs/benchmark/05_engine_comparison.png)

Plain ONNX Runtime barely beats PyTorch on CPU — **OpenVINO's AVX-512 kernels are the actual win**. bf16 (`fast`) helps the medium tier most (2.7×).

### Accuracy: how lossless is `exact`?

| Tier · mode | Mean CER vs native | Whole-page exact-match |
|---|---|---|
| small · exact  | **0.095%** | 37% |
| medium · exact | **0.356%** | 59% |
| small · fast   | 0.53% | 27% |
| medium · fast  | 0.54% | 38% |

`exact` is **>99.6% character-identical** to native (OpenVINO fp32 is in fact *bit-identical*
to PyTorch on identical input — 34/34 docs). The sub-0.4% residual comes from the
width-bucketing speed optimization, not the engine; whole-page exact-match looks low only
because a single flipped char on a 50-line page fails the *entire* page. See
[BENCHMARK.md §2](BENCHMARK.md#2-accuracy-how-lossless-is-it-really).

> **Latency depends on text density, not page count.** These dense research-paper pages
> average ~50 text lines; on sparse pages the same `medium · exact` runs in ~450 ms. Plan by
> characters-per-page. ([latency-vs-density](docs/benchmark/02_latency_vs_density.png))

### Benchmark corpus (dataset citation)

The 143-document corpus is built from **open, reproducible sources**:

- **131 dense pages** rendered at 150 DPI from **10 open-access arXiv papers** (compression /
  large-kernel / OCR literature): [1412.6553](https://arxiv.org/abs/1412.6553),
  [1511.06530](https://arxiv.org/abs/1511.06530), [1710.09282](https://arxiv.org/abs/1710.09282),
  [2002.00552](https://arxiv.org/abs/2002.00552), [2101.09671](https://arxiv.org/abs/2101.09671),
  [2401.12736](https://arxiv.org/abs/2401.12736), [2403.07589](https://arxiv.org/abs/2403.07589),
  [2411.15858](https://arxiv.org/abs/2411.15858), [2510.14528](https://arxiv.org/abs/2510.14528),
  [2606.13108](https://arxiv.org/abs/2606.13108) (PP-OCRv6). Titles in [BENCHMARK.md](BENCHMARK.md#benchmark-corpus-143-documents).
- **12 scene / multilingual sample images** for detection stress on non-document layouts.

Accuracy is measured vs native PP-OCRv6 (faithful-reproduction), not human ground truth.

### How it compares to hosted OCR (why self-host)

| | This repo (self-host) | Mistral OCR 3 | AWS Textract / Google / Azure |
|---|---|---|---|
| Cost / 1k pages | **your compute (~$0.01–0.03)** | $1–2 | $1.50 (basic) → $15–50 (forms/tables) |
| Data leaves your network | **no** | yes (cloud API) | yes (cloud API) |
| On-prem / air-gapped | **yes** | no | no |
| GPU required | **no** | n/a | n/a |
| Throughput | density-dependent (≈0.2–3 pages/s per 8-core box; dense pages slower), scales ~linearly w/ cores | API limits | API limits |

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
| `exact` | fp32 | **>99.6% char-identical to native** (0.09–0.36% CER). The OpenVINO engine is bit-identical to PyTorch; the residual is the width-bucketing speed knob. For true bit-parity, disable bucketing (slower). | you want the most accurate fast path |
| `fast` | bf16 | identical boxes; ~99.5% char-identical (rare misses on the *hardest* glyphs — stylized fonts, some CJK punctuation) | latency/cost matters and tiny CER is acceptable |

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
- Both modes are **near-lossless, not bit-lossless** by default: `exact` is >99.6% char-identical (residual from width-bucketing), `fast`/bf16 ~99.5%. OpenVINO fp32 itself is bit-identical to PyTorch — for guaranteed parity, run recognition at natural width (no bucketing; slower). See [BENCHMARK.md](BENCHMARK.md).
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
