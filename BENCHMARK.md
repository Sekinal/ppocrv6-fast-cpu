# Benchmark: PP-OCRv6 fast-cpu

A thorough, statistically-grounded benchmark of this repo across **two model tiers**
(`small`, `medium`) × **two precision modes** (`exact`, `fast`), measured against
native PyTorch, plain ONNX Runtime, and off-the-shelf RapidOCR.

All numbers are measured on one machine and are reproducible with the scripts noted
at the end. Every figure was produced with R/ggplot2 (tidyverse). Point estimates are
reported with **95% confidence intervals**; engine/mode contrasts are tested for
**statistical significance**.

> **Headline, honestly stated.** On CPU, OpenVINO runs the *unchanged* PP-OCRv6 model
> **1.4× faster than PyTorch in `exact` and up to 2.7× in `fast` (bf16)**, while plain
> ONNX Runtime barely moves the needle (1.04–1.11×). `exact` is **near-lossless
> (>99.6% of characters identical to native; 0.09–0.36% CER)** — not bit-identical on
> dense multi-line pages, and the residual difference comes from a width-bucketing
> speed optimization, *not* from OpenVINO (which is bit-identical to PyTorch on
> identical input). Absolute latency is dominated by **how much text is on the page**.

---

## Setup

**Hardware.** AMD Ryzen 7 8845HS (Zen 4, 8 physical cores / 16 threads, AVX-512-BF16),
14 GB RAM. 8 inference threads. Single process (this workload is compute-bound; see the
[main README](README.md#cpu-compatibility)).

**Software.** PyTorch 2.12 (CPU), OpenVINO 2026.2, ONNX Runtime 1.27, transformers 5.12,
RapidOCR 3.8 (in an isolated venv). Models: the official PP-OCRv6 `small`/`medium`
safetensors from [PaddlePaddle on Hugging Face](https://huggingface.co/PaddlePaddle),
run unchanged.

**Methodology.**
- **Latency** is per-document full-page OCR (detect → crop → recognize), reported as the
  **minimum of 2 timed runs** per document (the second run is fully warm, so the min
  rejects shape-compilation and OS/scheduler spikes).
- **Accuracy** is measured against each tier's **own native PyTorch output** computed with
  the *identical* pre/post-processing — so the only thing that differs is the inference
  engine (and, for `exact`, the width-bucketing). We report **character error rate (CER,
  Levenshtein / reference length)** and a strict **whole-page exact-match rate**.
- **Uncertainty:** 95% CIs — t-based for means, **bootstrap** (5 000 resamples) for medians
  and CER, **Clopper–Pearson** (exact) for the page-match proportion.
- **Significance:** paired **Wilcoxon signed-rank** tests across the same documents (latency
  is right-skewed, so a non-parametric paired test is appropriate).

### Benchmark corpus (143 documents)

The corpus is built from **open, citeable sources** so it can be reproduced:

**131 dense document pages** rendered at 150 DPI (`pdftoppm`) from the first ~15 pages of
**10 open-access arXiv papers** — text-dense, multi-column, formula-heavy pages that stress
recognition (≈40–250 text lines each):

| arXiv ID | Title |
|---|---|
| [1412.6553](https://arxiv.org/abs/1412.6553) | Speeding-up Convolutional Neural Networks Using Fine-tuned CP-Decomposition |
| [1511.06530](https://arxiv.org/abs/1511.06530) | Compression of Deep Convolutional Neural Networks for Fast and Low Power Mobile Applications |
| [1710.09282](https://arxiv.org/abs/1710.09282) | A Survey of Model Compression and Acceleration for Deep Neural Networks |
| [2002.00552](https://arxiv.org/abs/2002.00552) | DWM: A Decomposable Winograd Method for Convolution Acceleration |
| [2101.09671](https://arxiv.org/abs/2101.09671) | Pruning and Quantization for Deep Neural Network Acceleration: A Survey |
| [2401.12736](https://arxiv.org/abs/2401.12736) | ShiftwiseConv: Small Convolutional Kernel with Large Kernel Effect |
| [2403.07589](https://arxiv.org/abs/2403.07589) | PeLK: Parameter-efficient Large Kernel ConvNets with Peripheral Convolution |
| [2411.15858](https://arxiv.org/abs/2411.15858) | SVTRv2: CTC Beats Encoder-Decoder Models in Scene Text Recognition |
| [2510.14528](https://arxiv.org/abs/2510.14528) | PaddleOCR-VL: Boosting Multilingual Document Parsing via a 0.9B Ultra-Compact VLM |
| [2606.13108](https://arxiv.org/abs/2606.13108) | PP-OCRv6: From 1.5M to 34.5M Parameters, Surpassing Billion-Scale VLMs on OCR Tasks |

**12 scene / multilingual sample images** — short, sparse text (signage, photos, mixed
scripts) that stress *detection* on non-document layouts rather than recognition throughput.
(Two of these, `t4`/`v3`, are byte-identical duplicates; they are kept as-is and noted here
for full transparency.)

This mix is deliberately **recognition-heavy** — most pages are far denser than a typical
business document — so the absolute latencies below are an upper bound for everyday use.

---

## 1. Latency

End-to-end full-page latency over all 143 documents. Medians with 95% CI.

| Tier · mode | Median | p90 | p99 | Mean | Pages/s |
|---|---|---|---|---|---|
| small · exact  | **1727 ms** | 2719 | 4376 | 1733 | 0.58 |
| small · fast   | **1473 ms** | 2229 | 3802 | 1445 | 0.68 |
| medium · exact | **6055 ms** | 8804 | 12160 | 5867 | 0.17 |
| medium · fast  | **3371 ms** | 5021 | 7147 | 3316 | 0.30 |

![Latency distribution by tier and mode](docs/benchmark/01_latency_distribution.png)

The distribution is **bimodal**: the 12 sparse scene images sit at ~50–450 ms while the 131
dense pages sit at ~1–6 s. Latency is driven almost entirely by **text density**, because
recognition runs once per detected text line:

![Latency scales with characters per page](docs/benchmark/02_latency_vs_density.png)

For context, on the scene images alone, `medium · exact` has a **457 ms median** — the same
engine, just less text to read. Plan capacity by characters-per-page, not pages-per-second.

All four configurations differ significantly in latency (paired Wilcoxon, same documents):

| Contrast | Median ratio | Speedup | p |
|---|---|---|---|
| `fast` vs `exact` (small)  | 0.83 [0.82, 0.85] | 1.17× | 1.2e-23 |
| `fast` vs `exact` (medium) | 0.56 [0.56, 0.57] | **1.80×** | 3.3e-25 |
| small vs medium (exact)    | 0.28 [0.28, 0.29] | **3.51×** | 3.3e-25 |
| small vs medium (fast)     | 0.42 [0.40, 0.44] | 2.29× | 3.3e-25 |

bf16 (`fast`) helps the **medium** tier a lot (1.8×) but the **small** tier only a little
(1.17×) — the small model is light enough that fixed overheads dominate the compute it saves.

---

## 2. Accuracy (how lossless is it, really?)

Measured against each tier's own native PyTorch output. **CER is the meaningful metric**;
whole-page exact-match is shown too but is *strict* — a single flipped character anywhere on
a 50-line page fails the whole page.

| Tier · mode | Mean CER vs native (95% CI) | Whole-page exact-match (95% CI) |
|---|---|---|
| small · exact  | **0.095%** [0.06, 0.14] | 37.1% [29, 45] |
| small · fast   | 0.530% [0.27, 0.92] | 26.6% [20, 35] |
| medium · exact | **0.356%** [0.06, 0.92] | 58.7% [50, 67] |
| medium · fast  | 0.543% [0.21, 1.09] | 37.8% [30, 46] |

![Losslessness: exact-match rate and CER](docs/benchmark/03_losslessness.png)

**Is `exact` lossless?** Almost — **>99.6% of characters are identical to native**, and on
the engine comparison below OpenVINO-`exact` is **bit-identical to PyTorch (34/34 documents)**
when both are fed the same input. The small residual CER you see here comes from the
pipeline's **width-bucketing** (recognition crops are padded to a multiple of 64 so OpenVINO
caches a handful of shapes instead of recompiling per width) — the "native" reference runs
each crop at its exact natural width. So:

- The **engine** (OpenVINO fp32) is lossless vs PyTorch fp32.
- The **pipeline** trades ~0.1–0.36% CER for a large speed/throughput win via width-bucketing.
- `fast` (bf16) adds a bit more (~0.5% CER) — rare flips on the hardest glyphs.

If you need *bit-exact* parity, run recognition at natural width (no bucketing) — slower, but
zero residual. For essentially every real use, `exact` at 99.9% is the right default.

---

## 3. Engine comparison (same model, swap the engine)

Identical PP-OCRv6 model and identical pre/post-processing; only the CPU inference engine
changes. Stratified 34-document subset (22 pages + 12 scene images). Median latency, speedup
vs PyTorch.

| Engine | small | speedup | medium | speedup |
|---|---|---|---|---|
| PyTorch (transformers) | 2038 ms | 1.00× | 7385 ms | 1.00× |
| ONNX Runtime (CPU EP)  | 1965 ms | 1.04× | 6675 ms | 1.11× |
| **OpenVINO `exact`** (fp32) | **1458 ms** | **1.40×** | **5126 ms** | **1.44×** |
| **OpenVINO `fast`** (bf16)  | **1026 ms** | **1.99×** | **2779 ms** | **2.66×** |

![Engine comparison](docs/benchmark/05_engine_comparison.png)

The key result: **just exporting to ONNX and running ONNX Runtime barely beats PyTorch on
CPU** for these models. OpenVINO's oneDNN AVX-512 kernels are where the speed actually comes
from. OpenVINO-`exact` matches PyTorch's output exactly (34/34) — confirming the speed is
free of accuracy cost at the engine level.

**What about HPI (PaddleX High-Performance Inference)?** Not applicable on this stack, and
documented honestly: HPI requires the heavyweight `ultra-infer` runtime (not installed), and
Paddle's *native* CPU path for PP-OCRv6 fails outright here with a known compiler bug
(`ConvertPirAttribute2RuntimeAttribute ... pir::ArrayAttribute` in the oneDNN PIR executor).
On CPU, HPI is a **backend selector** that dispatches to ONNX Runtime / OpenVINO anyway — the
very engines benchmarked directly above — so this table already captures HPI's CPU ceiling.

---

## 4. vs off-the-shelf RapidOCR

[RapidOCR](https://github.com/RapidAI/RapidOCR) is the popular plug-and-play CPU OCR tool.
Honest caveat: **RapidOCR ships PP-OCRv4/v5 models (not v6)** and runs on ONNX Runtime, so
this is a *tool* comparison, not a same-model engine swap. Same 34-document subset.

| System | Model | Engine | Median latency |
|---|---|---|---|
| RapidOCR | PP-OCRv4-mobile | ONNX Runtime | 4207 ms |
| **PP-OCRv6 small · fast** | v6 (newer) | OpenVINO | **1026 ms — 4.1× faster** |
| PP-OCRv6 small · exact | v6 | OpenVINO | 1458 ms — 2.9× faster |
| PP-OCRv6 medium · fast | v6 | OpenVINO | 2779 ms — 1.5× faster |
| PP-OCRv6 medium · exact | v6 | OpenVINO | 5126 ms — 1.2× slower |

![vs RapidOCR](docs/benchmark/06_vs_rapidocr.png)

Our **small tier is 3–4× faster than RapidOCR while running the newer PP-OCRv6**, and even
`medium · fast` is faster. RapidOCR also under-detects on several scene images (e.g. 1 vs 5
text regions on `t4`/`v5`, 32 vs 55 on `v4`), and its transcription differs from PP-OCRv6 by
a median ~10% CER — expected, given the older/smaller model. If you want maximum accuracy *and*
speed on CPU, PP-OCRv6-on-OpenVINO is the better tool.

---

## 5. small vs medium (which tier to ship?)

How far does the lightweight `small` tier drift from `medium` (the more accurate tier)?
Per-document CER of the two tiers' native outputs, split by document type.

| Document type | n | Mean CER (small vs medium) | 95% CI | p (>0) |
|---|---|---|---|---|
| Dense documents | 131 | 3.17% | [2.42, 4.03] | 7e-23 |
| Scene / multilingual | 12 | 14.1% | [2.36, 29.6] | 0.007 |

![small vs medium quality gap](docs/benchmark/04_small_vs_medium.png)

On clean dense documents, `small` is within **~3% CER** of `medium` — often good enough, at
**3.5× the speed**. On scene/multilingual images the gap widens to ~14% (and the small
detector under-detects on hard layouts), so prefer `medium` there. Rule of thumb: **`small`
for high-volume clean documents, `medium` when accuracy on hard inputs matters.**

---

## Reproduce

```bash
# 1. export both tiers
python -m ppocrv6_fast.export --tier small
python -m ppocrv6_fast.export --tier medium

# 2. benchmark your own pages
python -m ppocrv6_fast.benchmark your_pages/*.jpg --tier medium
```

The full statistical harness (corpus build, per-document CSV, R/ggplot2 figures) lives in the
research repo, not here — this doc reports its output. Numbers are hardware-dependent;
**absolute latency will differ on your CPU** (cores, AVX-512-BF16, memory bandwidth), but the
*relative* engine/mode/tier results are stable.

*Caveats:* single-machine measurements; corpus is intentionally recognition-heavy; `fast`
(bf16) needs an AVX-512-BF16 CPU (Zen 4+, Cooper Lake / Sapphire Rapids+) or it falls back to
fp32 speed; accuracy is measured vs native PyTorch (a faithful-reproduction metric), not vs
human ground truth.
