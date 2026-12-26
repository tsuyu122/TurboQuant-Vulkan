# TurboQuant-Vulkan

> **Archived / Deprecated** — This repository is preserved as a historical prototype and is no longer actively developed. It is an experimental prototype, **not** production-validated software.

An early attempt to port Google's **TurboQuant** KV-cache compression work (**Zandieh et al.**, [arXiv:2504.19874](https://arxiv.org/abs/2504.19874), ICLR 2026) to **AMD GPUs via Vulkan/GLSL** in the first days after the paper's release, when there was not yet a good AMD-compatible alternative to CUDA/vLLM implementations.

It was built as a patch on top of [`llama.cpp`](https://github.com/ggml-org/llama.cpp)'s Vulkan backend (tested on an **AMD Radeon RX 6750 XT 12 GB**). The fused QK dot product and PV accumulation operate directly on packed 3-bit and 2-bit quantized KV blocks without materializing intermediate FP16 vectors.

---

## Build

The patch applies to [`llama.cpp`](https://github.com/ggml-org/llama.cpp) tag `b8778`
(commit `aa00911`). CI applies it, builds, and runs
`test-backend-ops` on the TQ types, comparing the Vulkan shaders with the CPU code on a software Vulkan
device (729 of 729 cases pass). That checks the arithmetic, not the quality of a model (see the measurements below).
Select the types with `-ctk` / `-ctv`: `tq3_0`, `tq3_2` or `tq2_kv`.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout b8778
git apply ../patch/turboquant.patch
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target llama-server
```

## Measurements on a Real Model

Taken after the fixes: Qwen2.5-1.5B-Instruct (`Q4_K_M`), perplexity on the WikiText-2 test split.
Lower is better.

**Only V quantized (K stays `f16`)**, context 512, which is the usable setup:

| V format | RX 6750 XT, 16 chunks | Tesla T4, 32 chunks |
|---|---|---|
| `f16` | 12.34 | 9.25 |
| `q8_0` | not run | 9.26 |
| `q4_0` | 12.35 | 9.28 |
| `tq3_0` | 12.53 | 9.44 |
| `tq3_2` / `tq2_kv` | 13.80 | 10.35 (`tq3_2`) |

The two columns use different numbers of chunks, so compare rows, not columns. At equal or smaller
size than `q4_0`, the TQ formats here are **not better** than it. `tq2_kv` uses the same quantizer as
`tq3_2` and gives identical results.

**K quantized breaks this model.** At context 512 on the RX 6750 XT, perplexity with only K quantized
was 3231 (`q4_0`), 9804 (`tq3_0`) and 16250 (`tq3_2`). Unpatched llama.cpp on the CPU with `q4_0` for K
and V also breaks it (1990, against 9.97 for `f16`), so this is not specific to the patch. The K + V
compression in the table below is therefore storage arithmetic, not a usable setting for this model.

**Rotation.** llama.cpp `b8778` already applies a Walsh-Hadamard rotation to quantized K and V when
the head size is a multiple of 64 (`LLAMA_ATTN_ROT_DISABLE=1` turns it off). A short run on the T4
(4 chunks) with it on and off gave broken results for quantized K either way.

**Speed** (RX 6750 XT, prompt processing): quantizing V drops llama.cpp from about 3200 to 530 t/s
with `q4_0`, with or without this patch. The TQ types reached 410 to 420 t/s, against 532 for `q4_0`,
in the perplexity runs.

## Known Limitations

- **Not the full TurboQuant of the paper:** the rotation is llama.cpp's deterministic Hadamard, without
  the random part.
- **Own 2-bit type:** the KV-cache format is `tq2_kv`; ggml's ternary `TQ2_0` is left as upstream has it.
  The recorded benchmarks below call it `tq2_0`.
- **The recorded benchmarks below predate fixes** found by `test-backend-ops`: copying a 2-bit cache out
  to f32 applied the scale twice, `tq2_kv` was decoded there with the old three-level table, `tq3_2` could
  not be quantized through `ggml_quantize_chunk`, and its CPU attention used a routine for another block
  size. The 2-bit scale is now searched over 8 candidates, and the `tq3_2` attention "corrections" are
  off, so it decodes exactly what was stored.
- **Not measured:** long context with the TQ formats, random-sign rotation, and any model other than the
  one above.

---

## KV-Cache Storage Density

Theoretical storage per token per head (`d = 256`, K + V combined), calculated directly from the GGML block sizes (`TQ3_0`: 14 B per 32 values; `TQ2_0` / `TQ3_2`: 10 B per 32 values):

![Theoretical KV-Cache Storage Density](results/kv_storage_density.png)

| Configuration | K Format | V Format | Bytes / Token / Head (`d=256`) | Compression vs FP16 |
|---|---|---|---|---|
| **F16** | `f16` | `f16` | `1024` | `1.0×` |
| **Q8_0** | `q8_0` | `q8_0` | `544` | `1.9×` |
| **Q4_0** | `q4_0` | `q4_0` | `288` | `3.6×` |
| **TQ3_0** | `tq3_0` | `tq3_0` | `224` | `4.6×` |
| **TQ3_1** | `tq3_0` | `tq2_0` | `192` | `5.3×` |
| **TQ3_2** | `tq3_0` | `tq3_2` | `192` | `5.3×` |
| **TQ2_0** | `tq2_0` | `tq2_0` | `160` | `6.4×` |

> The `TQ2_0` rows are the run of what is now `tq2_kv`.
>
> **Note on `TQ3_2`:** `TQ3_2` uses the same 10 B / 32-value V-cache storage layout as `TQ2_0` (paired with `TQ3_0` keys, so **5.3×** total compression, not 6.4×). The recorded runs had experimental per-quad adjustments in the shader, never shown to improve quality and now off.

---

## Recorded Benchmark (`raw.baseline.json`)

All charts and summary rows below are computed directly from [`bench_suite/results/raw.baseline.json`](bench_suite/results/raw.baseline.json) (regenerable with `python gen_charts.py`):

- **Model:** `google_gemma-4-26B-A4B-it-Q4_K_M.gguf`
- **Hardware / backend:** AMD Radeon RX 6750 XT 12 GB, Vulkan, `ngl = 24`
- **Prompts:** 100 prompts (20 each in `math`, `logic`, `reasoning`, `coding`, `knowledge`) across 5 context tiers (`128`, `256`, `512`, `1M`, `2M`)

| Config | Loaded Ctx | OK / 100 | Clean Stop | Length Limit | HTTP Err | OOM Skip | Mean tok/s | Median tok/s |
|---|---|---|---|---|---|---|---|---|
| **F16** | `524,288` | 60 | 44 | 16 | 0 | 40 | `22.19` | `22.19` |
| **TQ3_0** | `2,000,000` | 100 | 66 | 34 | 0 | 0 | `19.28` | `19.42` |
| **TQ3_1** | `2,000,000` | 100 | 64 | 36 | 0 | 0 | `19.29` | `19.48` |
| **TQ3_2** | `2,000,000` | 100 | 60 | 40 | 0 | 0 | `19.14` | `19.41` |
| **TQ2_0** | `2,000,000` | 83 | 9 | 74 | 17 | 0 | `20.43` | `20.41` |

### Key Caveats (Honest Reading of the Data)

- **`F16` is faster where it fits:** on all three context tiers where `F16` ran (`128`: `23.11` vs `21.42–21.49 t/s`; `256`: `22.14` vs `20.16–20.34 t/s`; `512`: `21.33` vs `19.36–19.52 t/s`), `TQ3_*` is **7%–9% slower**, not faster. Earlier README claims of a "+27% speedup" mixed numbers from different test runs and have been removed.
- **No validated quality score:** `TQ3_1` and `TQ3_2` were never independently scored for quality, and those runs have no perplexity or standard benchmark score (later measurements are above). The outcomes chart below shows completion behavior only.
- **`2M` context means *loaded*, not *verified*:** reaching `loaded_ctx = 2,000,000` shows the server allocated the KV cache without OOM — not that retrieval/reasoning quality holds at 2M tokens.
- **Separate newer run (`raw.json`):** [`bench_suite/results/raw.json`](bench_suite/results/raw.json) contains a later partial run of `tq3_2` only (`75` prompts, mean `13.81 tok/s`, median `12.66 tok/s`, `36` clean stops, `39` length limits). That slowdown vs `raw.baseline.json` (`19.14 tok/s`) is not explained by the stored metadata.

### Throughput by Context Tier

![Generation Throughput by Context Tier](results/throughput_by_context.png)

### Per-Prompt Throughput Distribution

![Per-Prompt Throughput Distribution](results/throughput_distribution.png)

### 100-Prompt Completion Outcomes

![100-Prompt Benchmark Outcomes](results/completion_and_outcomes.png)

`TQ2_0` loads 2M context and decodes slightly faster than `TQ3_*`, but collapses on generation stability (only `9/100` clean stops, `74` length limits, `17` server errors). `TQ3_0`, `TQ3_1`, and `TQ3_2` complete all `100/100` prompts up to `2M` context at `~19.1–19.3 tok/s` mean (`~16.8–17.1 tok/s` at 2M).

---

## Repository Structure

This repository was cleaned up to remove the vendored upstream `llama.cpp` source tree, duplicated sub-repositories, and local automation scratch files:

```text
TurboQuant-Vulkan/
├── patch/
│   ├── src/                   # Only the 22 latest modified llama.cpp C/C++/GLSL files (incl. TQ3_2/TQ3_3)
│   └── turboquant.patch       # The same changes as one patch against llama.cpp b8778
├── scripts/
│   └── gen_codebook.py        # Lloyd-Max Gaussian codebook generator
├── turboquant/                # Experimental TQ3_3 reference math, tests & results JSON
├── bench_suite/               # Benchmark runner, prompts, report builder & raw JSON logs
├── results/                   # Clean charts regenerated by gen_charts.py
├── gen_charts.py              # Reproducible matplotlib chart generator
├── requirements.txt
└── LICENSE                    # AGPL-3.0
```

## Regenerating the Charts

```bash
pip install -r requirements.txt
python gen_charts.py
```

## Credits & Licensing

- **Paper:** Zandieh et al., *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate* ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874), ICLR 2026).
- **This repository's patches, shaders, scripts, and benchmarks:** AGPL-3.0 ([LICENSE](LICENSE)).
- **Modified upstream files under `patch/src/`:** based on [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT License).
- **Reference implementation (removed from this repo):** [`0xSero/turboquant`](https://github.com/0xSero/turboquant) (GPL-3.0).
