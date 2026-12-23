---
layout: post
title: "Beyond CUDA Cores: Inside the Tensor Core Execution Model"
date: 2026-12-05
description: "Picking up where the CUDA GEMM ladder left off: a visual walkthrough of warp-wide Tensor Core math (mma.sync), register fragments, ldmatrix, zero-overhead XOR swizzling, and how all four pieces fit together on an H100."
categories: [Inference Engineering]
tags: [llm-inference, gpu-kernels, cuda, tensor-cores, hopper]
series: kernel-engineering
series_part: 4
---

{% include series-nav.html %}

In [Part 3](/posts/every-fix-moves-the-bottleneck-cuda-gemm-ladder/), we pushed a hand-written FP32 CUDA kernel from **35.16 ms** down to **1.71 ms** on an H100, with `cuBLAS` at **0.371 ms** and the physical CUDA-core Speed-of-Light sitting at **0.26 ms** (`257 µs` at `66.9 TFLOP/s`).

That is a hard wall for standard 32-bit CUDA cores—no amount of tiling can cross `66.9 TFLOP/s` on those lanes. Yet right next to them on the exact same H100 die sit the **Tensor Cores**, rated at **989.4 TFLOP/s** in 16-bit precision—**14.8× faster**, dropping the theoretical floor for that same `2048³` matmul from **`257 µs` down to `17 µs`**.

Our one-number-at-a-time `a * b` loop from Part 3 can't touch a single Tensor Core. Before we put all of these kernel-engineering ideas to work on a real LLM workload, let's build a visual mental model of what actually changes under the hood—starting from the 2D tiling we already know, walking through the four building blocks (`mma.sync`, fragments, `ldmatrix`, and XOR swizzling), and seeing how all four pieces fit together in one clean loop.

---

## 1. Starting From 2D Tiling: Scalar Lanes vs. Matrix Units

In Part 3's [2D tiled kernel](/posts/every-fix-moves-the-bottleneck-cuda-gemm-ladder/#3-2d-outer-products-warp-tiling--lds128-area-beats-perimeter), each thread owned a small `4 × 4` output patch of `C`. At every step along `k`, each thread pulled two tiny vectors from `A` and `B` into its own registers and looped over scalar fused multiply-adds (`FFMA`, computing `c = a * b + c` one number at a time). Even across a full 32-thread warp, one `FFMA` instruction only does **32 multiply-adds**.

A **Tensor Core** changes the unit of work from a scalar to a **mini-matrix**. Instead of each lane multiplying two single numbers, the **entire 32-thread warp issues one `mma.sync` instruction together** (Matrix Multiply-Accumulate) on a **`16 × 8` tile of `A`** and an **`8 × 8` tile of `B`**—producing a **`16 × 8` tile of `C`**.

Because `16 × 8 = 128` output cells each compute a length-`8` dot product, one `mma.sync.m16n8k8` instruction executes **`16 × 8 × 8 = 1,024` multiply-adds** (2,048 FLOPs). Across the **32 threads** of the warp, that works out to **`4` elements of `A`**, **`2` elements of `B`**, and **`4` elements of `C`** held per thread in registers:

<div class="tc-fig" data-scene="cuda-vs-tc"></div>

One thing that tripped me up at first: I initially pictured each *thread* running its own mini-matrix multiply. That's not how it works. **No single thread runs `mma.sync` alone**—all 32 threads fire it in unison, and the `16 × 8` output tile is their collective result.

Why is doing a whole matrix tile at once so much faster than 32 scalar lanes? Two reasons:
1. **Reuse amortizes overhead:** On silicon, fetching an instruction and pulling operands out of the register file costs roughly **20× more energy** than the multiply-add itself. Click **"Show `A[3][0]` Reuse"** above—each value from `A` is reused across all **8** columns of `B`, and each value from `B` meets all **16** rows of `A`, so you pay the fetch overhead once for a whole grid of math.
2. **Narrow inputs:** Tensor Cores take 16-bit inputs (`FP16` or `BF16`, 2 bytes each) while keeping the running sums in 32-bit `FP32` so accuracy holds over long dot products.

---

## 2. Where Tensor Cores Live on the H100

Good news: **the memory hierarchy doesn't change at all.**

Inside each of the H100's **132 active Streaming Multiprocessors (SMs)**, execution is split into **4 quadrants** (the 4 sub-partitions from [Part 2](/posts/why-faster-gpus-leave-lazy-kernels-starving/#1-inside-the-gpu-ecosystem)). Every quadrant has **1 Tensor Core** sitting right beside its 32 CUDA lanes and its 64 KB register file—giving **4 Tensor Cores per SM** and **528 across the chip**.

<div class="tc-fig" data-scene="sm-quadrants"></div>

Data still travels the exact same path: **HBM3 → L2 Cache → Shared Memory (up to 228 KB/SM) → Register Wall**. Through `mma.sync`, a Tensor Core reads **only registers**—every number it multiplies has to climb down that funnel first.

| Dimension | CUDA Cores (`FFMA`, FP32) | Tensor Cores (`mma.sync`, FP16/BF16) |
| :--- | :--- | :--- |
| **Work per warp instruction** | `32` multiply-adds (`1` / lane) | `1,024` multiply-adds (`m16n8k8`) |
| **Who issues it** | Each thread independently | All 32 threads of a warp together |
| **Operand types** | 32-bit scalars | 16-bit inputs, 32-bit accumulators |
| **H100 rated peak** | **66.9 TFLOP/s** | **989.4 TFLOP/s** (**`14.8×`**) |
{: .table .table-bordered .table-striped }

---

## 3. Fragments & `ldmatrix`: Moving a Tile Into Registers

Since a Tensor Core only reads from registers, the next question is how a matrix tile gets from Shared Memory into the warp's registers in the layout `mma.sync` expects.

The outer loop is the same as Part 3: a thread block loads chunks of `A` and `B` from HBM into Shared Memory, and each warp steps through its output region. What changes is how the 32 threads in a warp hold data in registers.

### What a fragment is

In Part 3's 2D tiled kernel, every thread owned its own private `4 × 4` patch of `C`. With Tensor Cores, the 32 threads in a warp share a single output tile. Each thread holds only a small piece of `A`, `B`, and `C` in its own registers, and that per-thread slice is called a **fragment**.

You don't need to memorize which thread holds which cell. The main difference from CUDA cores is simple: a CUDA lane can only read its own thread's registers, whereas a Tensor Core reads across all 32 threads' registers in the warp together.

### Loading fragments with `ldmatrix`

If every thread fetched its scattered fragment values from Shared Memory one number at a time, the warp would spend dozens of separate load instructions just setting up one math step.

Instead, NVIDIA provides **`ldmatrix`** (load matrix), a warp-wide instruction that loads one or more `8 × 8` tiles from Shared Memory in one go—with one key twist to keep straight: **fewer threads supply row *addresses*, while all 32 threads receive *data*.**

| Instruction | Tiles loaded | **Input:** threads supplying row addresses | **Output:** elements dealt to **every** thread (`T0–T31`) | Used for `m16n8k8` |
| :--- | :--- | :--- | :--- | :--- |
| **`ldmatrix.x1`** | 1 × `(8×8)` = `64` | `T0–T7` *(rest ignored)* | **`2`** / thread (`32 × 2 = 64`) | **`B`** (`8×8`, with `.trans`) |
| **`ldmatrix.x2`** | 2 × `(8×8)` = `128` | `T0–T15` *(rest ignored)* | **`4`** / thread (`32 × 4 = 128`) | **`A`** (`16×8`, two stacked `8×8` tiles) |
| **`ldmatrix.x4`** | 4 × `(8×8)` = `256` | `T0–T31` *(all 32 used)* | **`8`** / thread (`32 × 8 = 256`) | Larger MMA shapes |
{: .table .table-bordered .table-striped }

Toggle between **1 Tile: 8×8 (`.x1`)**, **Matrix A: 16×8 (`.x2`)**, and **Matrix B: 8×8 (`.x1.trans`)** below to watch the row pointers on the left feed every thread on the right:

<div class="tc-fig" data-scene="ldmatrix-fragments"></div>

Because matrix multiplication pairs rows of `A` with columns of `B`, clicking **Matrix B: 8×8 (`.x1.trans`)** shows how `ldmatrix` flips `B` sideways on the way into registers so each thread receives column elements without any extra transpose step.

---

## 4. Avoiding Bank Conflicts Without Padding: XOR Swizzling

`ldmatrix` only runs at full speed if Shared Memory can serve all 8 rows at the same time.

### Why naive Shared Memory layouts stall

Recall from [Part 3](/posts/every-fix-moves-the-bottleneck-cuda-gemm-ladder/#kernel-6-warp-tiling--transposed-sh_mema--float4-loads) that Shared Memory is split into **32 parallel 4-byte banks**. Across all 32 banks, one full sweep is `32 × 4 = 128` bytes.

If we store a tile in Shared Memory with rows that are **128 bytes wide** (64 FP16 values per row):
- `128` bytes wraps the 32 banks with zero remainder, so **every row starts at Bank 0**.
- When `ldmatrix` reads the first 16 bytes (`4` banks) of rows 0 through 7 together, all 8 rows hit **Banks 0–3** while Banks 4–31 sit idle.
- Instead of 1 parallel read, the hardware serializes it into **8 passes**.

### Padding vs. XOR swizzling

The standard workaround is **padding**: add 16 unused bytes (4 empty banks) to the end of every row. That shifts each row over by 4 banks so rows 0–7 spread across all 32 banks and finish in 1 pass. The trade-off is wasted memory—roughly **15 KB** across a multi-stage buffer out of the H100's 228 KB Shared Memory budget.

**XOR swizzling** reaches the same 1-pass read with **0 extra bytes** by reordering the data inside each row instead of padding it.

Split each 128-byte row into **8 pieces** of 16 bytes (`p0` through `p7`, 4 banks each). Rather than storing piece `p` in slot `p` on every row, store piece `p` of row `r` at slot **`p ⊕ r`** (bitwise XOR, written `p ^ r` in code).

Because XOR is a 1-to-1 permutation, two things hold at once:
- Inside any single row, all 8 pieces still occupy 8 distinct slots (nothing overlaps, 0 extra bytes).
- Down any column of pieces, every row lands on a different set of banks. For `p0`:
  - Row `0`: slot `0 ⊕ 0 = 0` (Banks 0–3)
  - Row `1`: slot `0 ⊕ 1 = 1` (Banks 4–7)
  - Row `2`: slot `0 ⊕ 2 = 2` (Banks 8–11)
  - …through Row `7`: slot `7` (Banks 28–31)

Switch between **Plain**, **Padded**, and **XOR Swizzled** below—and click **`Piece p = 0 ↻`** to verify that every piece spreads across all 32 banks in 1 pass:

<div class="tc-fig" data-scene="xor-swizzle"></div>

You apply the same `p ^ r` rule twice: once when writing the tile into Shared Memory, and once when computing row addresses for `ldmatrix`. The cost is one XOR instruction per address and zero extra Shared Memory.

---

## 5. Putting It Together in Pseudocode

Combining `mma.sync`, fragments, `ldmatrix`, and XOR swizzling, here is the core loop a Tensor Core warp runs—written as plain pseudocode rather than CUDA C++:

```text
# Each thread holds its own small slice ("fragment") of the warp's output tile C
frag_C = zeros()

for each k_tile along the shared dimension:

    # 1. Stage tiles from HBM into Shared Memory using XOR swizzling (0 extra bytes)
    smem_A[row][p ^ row] = load_from_HBM(A, row, p)
    smem_B[row][p ^ row] = load_from_HBM(B, row, p)
    sync_threads()

    # 2. Load 8x8 tiles from Shared Memory into the 32 threads' registers (1 pass, no conflicts)
    frag_A = ldmatrix(smem_A, row_addr(row, p ^ row))
    frag_B = ldmatrix_trans(smem_B, row_addr(row, p ^ row))   # transposed on the fly for B

    # 3. Multiply on the Tensor Core: all 32 threads execute together
    frag_C = mma_sync(frag_A, frag_B, frag_C)                 # 1,024 multiply-adds in 1 instruction

# 4. Write the finished output tile back to HBM
store_to_HBM(C, frag_C)
```

Walking through the four steps:
1. **Swizzled Shared Memory write (`p ^ row`):** Places each 16-byte piece into a bank-staggered slot with no padding.
2. **Warp-wide register load (`ldmatrix`):** Uses the same `p ^ row` address math to pull 8 rows in 1 conflict-free pass and place 2 numbers into each of the 32 threads' registers (transposing `B` via `.trans`).
3. **Tensor Core math (`mma_sync`):** Executes across all 32 threads' fragments together, accumulating into 32-bit `FP32` registers.
4. **Store back:** After looping over `k`, writes the final output tile back to HBM.

In practice, most engineers won't write this by hand in raw CUDA C++ or **PTX** (NVIDIA's GPU assembly). CUDA provides a simpler C++ wrapper called **WMMA** (Warp Matrix Multiply-Accumulate), and higher-level frameworks like **Triton** and **CUTLASS / CuTe** let you express tiled math at a much higher abstraction level while generating the swizzled layouts, `ldmatrix` loads, and Tensor Core instructions (including Hopper's 4-warp `wgmma`) underneath. The point of walking through these four pieces isn't to hand-code PTX—it's to understand what those frameworks are actually doing on the hardware.

---

### What's Next: Bringing It All Together in Attention & FlashAttention

We now have all the core kernel-engineering pieces in place: the GPU memory hierarchy and Roofline ridge (Part 2), tiling, coalescing, and keeping intermediates on-chip (Part 3), and how Tensor Cores multiply mini-matrices across a warp (Part 4). Climbing a full **Tensor Core GEMM ladder**—combining vectorized global loads, XOR-swizzled Shared Memory, and loading the next tile in the background while Tensor Cores compute—is a deep dive I plan to revisit in a future post.

First, I want to connect everything we've built so far to the operation at the heart of every modern LLM: **Attention**. Next up, we'll start with standard Attention, see why writing out the full attention matrix starves our fast Tensor Cores on HBM traffic, and build up to **FlashAttention**—where **tiling** and **online softmax** combine every concept from this series into one kernel.

---

## Acknowledgments & References

- **Learning acknowledgment:** Built while working through the [Vizuara AI Kernel Engineering Workshop](https://kernelworkshop.vizuara.ai/) by **Dr. Raj Dandekar** and [Vizuara AI Labs](https://vizuara.ai/).
- **Primary walkthrough:** Alex Armbruster, [*How To Write A Fast Matrix Multiplication From Scratch With Tensor Cores*](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html) (August 2024) — a foundational walkthrough of Tensor Core `mma.sync`, `ldmatrix`, and XOR swizzling.
- **NVIDIA documentation:** [PTX ISA Documentation (`mma.sync`, `ldmatrix`, `wgmma`)](https://docs.nvidia.com/cuda/parallel-thread-execution/), [CUDA Programming Guide (WMMA)](https://docs.nvidia.com/cuda/cuda-programming-guide/), [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/), and the [NVIDIA H100 Tensor Core GPU Datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet).

<script defer src="{{ '/assets/js/tensor-core-figs.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>
