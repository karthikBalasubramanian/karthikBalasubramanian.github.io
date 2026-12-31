---
layout: post
title: "From FlashAttention-1 to FlashAttention-4: How Hardware Co-Design Keeps Moving the Bottleneck"
date: 2026-12-30
description: "Tracing how FlashAttention evolved across Ampere, Hopper, and Blackwell: from FA1's Split-K and FA2's Split-Q to Hopper's TMA/wgmma ping-pong dance, Blackwell's 256 KB Tensor Memory (TMEM), tcgen05.mma, and offloading softmax exponentials onto CUDA cores."
categories: [Inference Engineering]
tags: [llm-inference, gpu-kernels, flashattention, hopper, blackwell, tensor-cores]
series: kernel-engineering
series_part: 6
math: true
---

{% include series-nav.html %}

In [Part 5](/posts/from-attention-to-flash-attention/), we saw how FlashAttention eliminates `O(N²)` HBM traffic by fusing attention into a single tiled kernel using online softmax—keeping intermediate scores `S` and weights `P` on-chip instead of bouncing gigabytes through memory.

If you look closely at Part 5, we used the cleaner **FlashAttention-2** outer-`Q` loop schedule so the core idea was easy to follow. Yet in the real world, FlashAttention did not stop at one paper. It had to be fundamentally redesigned **four times in four years** as NVIDIA moved from **Ampere (A100)** to **Hopper (H100)** to **Blackwell (B200)**.

Why? Because GPU kernel engineering follows one relentless rule: **every time hardware makes yesterday's bottleneck disappear, a brand-new bottleneck immediately steps into the spotlight—and yesterday's clever software trick often becomes tomorrow's single hardware instruction.**

*(Eventually, I want to benchmark FA1 through FA4 side by side and plot their exact arithmetic intensity on the Roofline across GPU generations. I don't have those multi-generation benchmark harnesses built yet, so in this post we focus purely on the architectural theory—why each generation broke the previous kernel and how each new version adapted.)*

---

## 1. FlashAttention-1 → FlashAttention-2 (Ampere): Fixing Occupancy and Warp Sync

**FlashAttention-1** (2022) proved that attention did not have to be HBM-bound on an Ampere A100. Once the `O(N²)` memory wall was gone, however, FA1 still reached only **~25–40%** of the A100's peak Tensor Core FLOP/s. **FlashAttention-2** (2023) diagnosed three structural bottlenecks inside FA1 and fixed all three without changing the math:

### Fix 1: Saturating All SMs (`Batch × Heads` → `Batch × Heads × Q_tiles`)
- **FA1** launched one thread block per attention head per batch item: **`Batch × Heads`** total blocks. When you run a long prompt at batch size `1` with `32` heads, that is only **`32` thread blocks**—leaving more than two-thirds of an A100's **108 SMs** sitting completely idle.
- **FA2** parallelized across the **sequence length (`Q` tiles)** as well, launching **`Batch × Heads × num_Q_tiles`** thread blocks. At `N = 4,096` with `64`-row tiles and `32` heads, that jumps from `32` blocks to **`2,048` blocks**, keeping every SM busy even at batch size `1`.

### Fix 2: Swapping the Loops (Outer `K, V` → Outer `Q`)
- **FA1** put **`K` and `V` in the outer loop** and streamed **`Q` and `O` in the inner loop**. That meant each `O_i` tile had to be repeatedly loaded from HBM, updated, and written back to HBM on every outer iteration. It also rescaled `O` by the running denominator `1 / ℓ` on every step.
- **FA2** flipped the loop order to **outer `Q`, inner `K, V`** (the exact schedule we walked through in [Part 5](/posts/from-attention-to-flash-attention/)). Each thread block pins its `Q_i` and `O_i` on-chip, streams `K_j` and `V_j` through Shared Memory, defers the division by `ℓ` to the very end, and writes `O_i` to HBM **once**.

### Fix 3: Warp Partitioning (`Split-K` → `Split-Q`)
Even inside a single thread block (typically 4 warps on an SM), how you divide the tile among those 4 warps makes a huge difference:
- **FA1 (`Split-K`):** All 4 warps shared `Q` and **split `K` and `V`** across warps. Because each warp only multiplied a slice of `K, V`, every warp ended up holding a *partial* sum of the exact same output rows of `O`. To combine them, all 4 warps had to write their partial sums to Shared Memory, hit a synchronization barrier, and sum them up—burning precious Shared Memory bandwidth.
- **FA2 (`Split-Q`):** Flipped the split! All 4 warps share `K` and `V` and **split `Q`** into 4 disjoint row slices. Each warp now owns its own rows of `O` end-to-end inside its registers, with **zero Shared Memory reductions and zero inter-warp synchronization**.

Toggle between FA1 and FA2 below to see how `Split-Q` eliminates the Shared Memory reduction bottleneck inside every SM:

<div class="fae-fig" data-scene="fa1-vs-fa2"></div>

---

## 2. FlashAttention-3 (Hopper H100): Asynchrony and the Ping-Pong Dance

When NVIDIA shipped the **Hopper H100**, simply running FlashAttention-2 left huge performance on the table. Why? Because Hopper fundamentally changed how an SM moves data and feeds Tensor Cores—introducing two **asynchronous** hardware engines:

1. **TMA (Tensor Memory Accelerator):** A dedicated hardware copy engine that transfers multi-dimensional tiles between HBM and Shared Memory in the background, without tying up threads or registers for address math.
2. **`wgmma` (Warp Group Matrix Multiply-Accumulate):** Instead of each single warp issuing synchronous `mma.sync` instructions (as we saw in [Part 4](/posts/beyond-cuda-cores-inside-tensor-cores/)), Hopper lets **4 warps act together as one 128-thread Warp Group**, launching huge asynchronous matrix multiplies directly out of Shared Memory.

Because `TMA` and `wgmma` both run asynchronously, **FlashAttention-3** (2024) stopped treating all warps identically and introduced **two new scheduling patterns**:

### Producer–Consumer Warp Specialization
Instead of every warp taking turns loading data and doing math, FA3 splits the thread block into specialized roles:
- **Producer Warps:** Do nothing except issue asynchronous `TMA` loads to keep a circular buffer of `K` and `V` tiles filled in Shared Memory.
- **Consumer Warp Groups:** Never touch HBM. They wait on hardware barriers for the next tile to arrive in Shared Memory, then immediately fire `wgmma` and softmax.

### The Ping-Pong Dance: Hiding Softmax Under Tensor Cores
Even with memory loads completely hidden by `TMA`, attention still has a sequential dependency inside each tile: you compute `S = Q K^T` on **Tensor Cores**, run `Softmax` (`exp2`, `max`, `sum`) on the **Special Function Units (SFUs)**, and then compute `O += P V` back on **Tensor Cores**. While Softmax runs, the `989.4 TFLOP/s` Tensor Cores would normally sit idle.

FA3 hides that gap by running **two consumer warp groups in an alternating "ping-pong" schedule**:
- While **Warp Group 1** executes `Softmax` on the SFUs, **Warp Group 2** owns the Tensor Cores executing `wgmma` (`QK^T` and `PV`).
- On the next beat, they swap roles.

On the **H100**, the Tensor Core `wgmma` matmul takes slightly longer than the SFU `Softmax` step. That means **Softmax hides cleanly inside the shadow of the other warp group's Tensor Core math**, keeping H100's Tensor Cores continuously saturated. *(FA3 also unlocked Hopper's `FP8` Tensor Cores using block quantization and incoherent processing to keep `FP8` attention accurate.)*

---

## 3. FlashAttention-4 (Blackwell B200): Tensor Memory and Asymmetric Scaling

If Hopper's ping-pong dance worked so well, why did **Blackwell (B200)** require a ground-up **FlashAttention-4** (2026)?

Two hardware realities collided on Blackwell: **the register-file wall** and **asymmetric hardware scaling**.

### Wall 1: The 255-Register Limit → Tensor Memory (`TMEM`) and `tcgen05.mma`
Every NVIDIA GPU thread has a hard ceiling of **255 32-bit registers** (256 KB total register file per SM). On Hopper, `TMA` solved the HBM-to-Shared-Memory hop—**but `wgmma` still had to store its `FP32` accumulators (`S_ij` and `O_i`) inside the threads' general-purpose register file.**

That register ceiling became a straitjacket:
- Holding larger `Q`, `S`, and `O` tiles pushed threads straight into the 255-register wall, forcing spills or smaller tiles.
- Hopper kernels had to perform delicate register-reallocation tricks (stealing registers from producer warps to hand them to consumer warp groups) just to fit two ping-pong warp groups inside one SM.

Blackwell breaks this wall by adding a brand-new on-chip memory tier specifically for Tensor Cores: **Tensor Memory (`TMEM`)**.
- **Geometry:** `TMEM` is a dedicated **`128 × 512` grid of 32-bit cells (`256 KB` per SM)** sitting right next to the Tensor Cores—completely separate from the general-purpose register file.
- **Single-Thread `tcgen05.mma`:** Blackwell's 5th-generation Tensor Core instruction (`tcgen05.mma`) is launched by a **single thread** (no longer tying up a 128-thread warp group!) and writes its `FP32` matrix accumulators (`S` and `O`) **directly into `TMEM`**.

By moving accumulators out of the 255-register-per-thread file and into `256 KB` of dedicated `TMEM`, FA4 can fit **larger tiles** (such as `128 × 128` stages) cleanly on-chip without register spilling, while decoupling Tensor Core execution from the softmax and correction warps.

### Wall 2: Asymmetric Hardware Scaling — When Softmax Spills Out
Here is the twist that makes Blackwell genuinely fascinating. Moving from H100 to B200, NVIDIA scaled Tensor Cores far faster than the rest of the SM:
- **Dense `BF16` Tensor Core throughput:** Jumped from **`989.4 TFLOP/s` (H100)** to **`~2,250 TFLOP/s` (B200)**—roughly **`2.3×` faster**.
- **Special Function Units (`SFUs`, which compute `exp2`) & Shared Memory bandwidth:** Stayed **nearly flat** per SM.

Look at what that **asymmetric scaling** does to Hopper's ping-pong dance:
- On H100, the Tensor Core `GEMM` bar was wider than the `Softmax` bar, so `Softmax` stayed completely hidden underneath.
- On B200, the Tensor Core `GEMM` bar suddenly **shrinks by `2.3×`**, while the `Softmax (SFU)` bar stays the exact same length! `Softmax` now **spills out from behind the Tensor Core shadow**, leaving Blackwell's `2,250 TFLOP/s` Tensor Cores stalling while waiting for the SFUs to finish computing exponentials.

### FA4's Fix: Offloading `exp2` to CUDA Cores (`FMA`) + Conditional Rescaling
If the SFUs are saturated while the general-purpose **CUDA cores** (`FMA` — Fused Multiply-Add units) have abundant spare throughput sitting right next door, why send every single exponential to the SFU?

FlashAttention-4 solves the SFU bottleneck in software with two clever tricks:
1. **Polynomial `exp2` on CUDA (`FMA`) cores:** FA4 approximates part of the softmax `2^x` exponentials using a fast **degree-3 polynomial** evaluated purely with **FMA instructions** on the CUDA cores—splitting the exponential workload across *both* SFUs and FMA pipelines so `Softmax` shrinks back underneath the faster Tensor Core shadow.
2. **Conditional rescaling:** During online softmax, if a new tile's row maximum barely changes from the running maximum, FA4 skips the expensive `O` rescaling step until the shift actually matters for numerical stability.

Click through all three stages below to watch Softmax hide under H100's Tensor Cores, spill out on B200, and shrink back inside under FlashAttention-4:

<div class="fae-fig" data-scene="hopper-vs-blackwell"></div>

---

## 4. The Meta-Pattern: Yesterday's Software Trick Becomes Tomorrow's Silicon

Stepping back across all four generations, the evolution of FlashAttention is a textbook case of **hardware–software co-design**:

| Version | Target GPU | Bottleneck Solved | Key Hardware Feature | Key Kernel Technique |
| :--- | :--- | :--- | :--- | :--- |
| **FA1** (2022) | Ampere (A100) | `O(N²)` HBM traffic | On-chip SRAM + `mma.sync` | Tiling + online softmax (`Split-K`) |
| **FA2** (2023) | Ampere / Ada | Idle SMs + SMEM warp sync | Same hardware | `Batch × Heads × Q_tiles` grid, outer-`Q` loop, **`Split-Q`** |
| **FA3** (2024) | Hopper (H100) | Sync stalls + softmax latency | **`TMA` + `wgmma`** (4-warp groups) | Producer–Consumer + **Ping-Pong** scheduling + `FP8` |
| **FA4** (2026) | Blackwell (B200) | Register wall + flat SFUs (`2.3×` faster Tensor Cores) | **`tcgen05.mma` + `256 KB` `TMEM`** (`128 × 512`) | Accumulators in `TMEM` + **FMA polynomial `exp2`** + conditional rescaling |
{: .table .table-bordered .table-striped }

Notice the recurring cycle at the heart of GPU architecture:
- Programmers hand-coded asynchronous shared-memory tile loaders → NVIDIA built **`TMA`** in Hopper silicon.
- Programmers coordinated warps manually around `mma.sync` and fought the 255-register ceiling → NVIDIA built 4-warp **`wgmma`** on Hopper, then single-thread **`tcgen05.mma` + `256 KB` `TMEM`** on Blackwell.
- Programmers hit the SFU `exp2` wall on B200 and emulated `exp2` on CUDA cores in FA4 → NVIDIA's **Blackwell Ultra (B300)** explicitly doubled hardware SFU exponential (`MUFU.EX2`) throughput in the very next chip.

*(As of today, **FlashAttention-4** is the latest official version—there is no FlashAttention-5 yet—but if history is any guide, the next generation of silicon will turn today's `TMEM` and `FMA`-offload choreography into native hardware, and expose whatever unit failed to scale next.)*

---

## References

- **FlashAttention papers:**
  - Tri Dao et al., [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135) (2022)
  - Tri Dao, [*FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*](https://arxiv.org/abs/2307.08691) (2023)
  - Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao, [*FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*](https://arxiv.org/abs/2407.08608) (2024)
  - Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao, [*FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*](https://arxiv.org/abs/2603.05451) (2026)
- **Hardware documentation & specs:**
  - [NVIDIA H100 Tensor Core GPU Datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet) (`989.4 TFLOP/s` dense BF16/FP16 Tensor Core peak)
  - [NVIDIA PTX ISA Documentation (`wgmma`, `tcgen05.mma`, Tensor Memory / `TMEM`)](https://docs.nvidia.com/cuda/parallel-thread-execution/)

<script defer src="{{ '/assets/js/fa-evolution-figs.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>
