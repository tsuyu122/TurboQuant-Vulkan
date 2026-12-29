# TQ3_3 cold V-cache: design notes

These notes describe a design that was **not implemented**. Only the first step exists: a NumPy
reference of the cold block format, its tests and a study on synthetic data. The project is archived
and there are no plans to continue it.

The `GGML_TYPE_TQ3_3` type that appears in `patch/turboquant.patch` is a different, earlier
experiment: it uses the `tq3_2` storage layout and changes only the computation. Its selector is
commented out in `common/arg.cpp`. It did not reduce the number of bytes stored or read, which is why
this separate cold format was designed.

`TQ2_0` below means the 2-bit, four-level format of the study (10 B per 32 values), which the patch
now calls `tq2_kv`. It is not ggml's ternary `TQ2_0`.

## Idea

Split the V cache in two regions:

- a **hot** window with the most recent tokens, in an existing format (`tq2_kv` or `tq3_2`);
- a **cold** region with older tokens, in a smaller format that shares one scale over 64 values.

## Cold block layout

| Field | Size | Role |
|-------|------|------|
| `d`   | 2 B (`ggml_half`) | fp16 scale shared by 64 values |
| `qs`  | 16 B | 64 × 2-bit codes, little-endian within each byte |
| total | 18 B per 64 values | 2.25 bits per value |

The centroids are `{-1, -1/3, +1/3, +1} * d`, the same as the 2-bit format, so an attention kernel
could reuse that dot product with a different stride.

```c
typedef struct {
    ggml_half d;        // 2 B
    uint8_t   qs[16];   // 16 B: 64 x 2-bit codes
} block_tq3_3_cold;
static_assert(sizeof(block_tq3_3_cold) == 18, "tq3_3_cold layout");
```

## Fallback gate

A block goes to the cold format only if its round-trip error is low enough. Otherwise it is stored
as two 2-bit blocks (20 B per 64 values). The measure is mean squared error divided by the block's
mean square, so zeroing a block scores 1.0.

`MSE_GATE` is 0.5. An earlier value of 1.0844 (the 99th percentile of the 2-bit error over all
distributions) let through blocks that were worse than zeroing them.

## What was measured

From [`turboquant/tq3_3_study_results.json`](../turboquant/tq3_3_study_results.json), produced by
[`tq3_3_study.py`](../turboquant/tq3_3_study.py) on 8,000 synthetic blocks per distribution:

| Distribution | Cold MSE mean | 2-bit MSE mean | Fallback rate at 0.5 | Average bytes per 64 values | Saved vs 2-bit |
|---|---:|---:|---:|---:|---:|
| Gaussian | 0.255 | 0.207 |  1.6% | 18.03 | 9.8% |
| Laplace  | 0.556 | 0.400 | 47.2% | 18.94 | 5.3% |
| Mix      | 0.320 | 0.243 |  8.0% | 18.16 | 9.2% |
| Skew     | 0.255 | 0.207 |  1.3% | 18.03 | 9.9% |

The cold format has a higher error than the 2-bit format (about 23% higher on Gaussian data), which
is the cost of one scale per 64 values instead of per 32. With heavy tails (Laplace) almost half of
the blocks fail the gate. Real V-cache data was never dumped, so it is not known which of these cases
it resembles.

Not measured: tokens per second, output quality, long-context behaviour and actual VRAM use.

## Criteria the design had to meet

All of them, compared with the mixed `tq3_0` K + 2-bit V setup (published as TQ3_1), before exposing
a `-ctv tq3_3` option:

1. VRAM no higher, especially at long context.
2. Average tokens per second no lower at long context.
3. Quality no lower.
4. Long-context stability no lower.
5. A real reduction in stored and read bytes, with a real hot/cold split.
6. More than a variation of `tq3_2`.

Variants with identical bytes, decode-only changes and tuned magic constants did not count.

## Steps that were not implemented

Paths are relative to a llama.cpp `b8778` tree.

### 1. Type and CPU code

| Purpose | File |
|---------|------|
| Block struct `block_tq3_3_cold` | `ggml/src/ggml-common.h` |
| Type registration | `ggml/src/ggml.c`, `ggml/include/ggml.h` |
| CPU quantize and dequantize, ported from `turboquant/tq3_3_ref.py` | `ggml/src/ggml-quants.c` |

The type ID and name would have to replace the compute-only `TQ3_3` already in the patch.

### 2. Hot/cold KV cache

| Purpose | File |
|---------|------|
| Cache layout | `src/llama-kv-cache.cpp`, `src/llama-kv-cache.h` |

```c
struct kv_v_region {
    uint32_t hot_begin;             // cell index where the hot window starts
    uint32_t hot_len;               // at most KV_HOT_WINDOW
    uint8_t *cold_fallback_bits;    // 1 bit per cold cell: 1 = stored in the 2-bit format
};
```

```
on append_v(tok):
    hot_push(tok)
    if hot_len > KV_HOT_WINDOW:
        oldest = hot_pop_oldest()
        cold_push(oldest, fallback = !is_cold_fit(oldest))
```

The fallback bits live in a bitmap owned by the cache, not between the blocks, so the shader reads
cold blocks contiguously. The proposed window was 512 tokens, to be compared with 256, 1024 and 2048.

Done when: a window set by environment variable loads and decodes without corruption, the cache log
reports the V bytes after demotion, and the CPU dot product beats the `tq3_0` + 2-bit baseline in
MSE against f16.

### 3. Vulkan Flash Attention

| Purpose | File |
|---------|------|
| Mixed K/V base shader | `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl` |
| Dispatch shader | `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp` |
| Host dispatch | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` |

Three separate code paths, summed:

- cold blocks, in strides of 64 values;
- the hot tail, in strides of 32 values with the existing math;
- fallback cells, from an index list.

No per-element cold/hot branch in the inner loop, no shader specialisation on the window size (it is
a push constant), and no second variant that reads memory the same way as an existing one.

Done when, at 2k, 16k, 32k and 64k tokens: the criteria above hold, output does not diverge past
20k, and Vulkan profiling shows at least 8% fewer V bytes read.

If a criterion failed, the order to try was: window size; non-uniform Lloyd-Max levels
(`{-1.51, -0.45, +0.45, +1.51}`); a gate calibrated on real V data; an outlier side channel of at
most 4%. Changing the 18 B budget came last.
