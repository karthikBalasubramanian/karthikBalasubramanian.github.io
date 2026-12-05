---
layout: post
title: "Every Fix Moves the Bottleneck: Climbing the CUDA GEMM Ladder"
date: 2026-11-26
description: "Notes from implementing a 6-kernel CUDA FP32 matrix-multiplication ladder from scratch and running it across Tesla T4, A100, and H100: exact FLOPs/byte math, a real 1D tiling regression in Numba, and why faster GPUs widen the gap to cuBLAS."
categories: [Inference Engineering]
tags: [llm-inference, gpu-kernels, cuda, roofline, ncu]
math: true
---

> **Kernel Engineering Series — Part 3:** Builds on [Part 1: The Great AI Compromise](/ml/2026/08/26/the_great_ai_compromise.html) and [Part 2: Why Faster GPUs Leave Lazy Kernels Starving](/posts/why-faster-gpus-leave-lazy-kernels-starving/).
>
> **Prefer exploring interactively instead of reading a long post?** Skip straight to the [Interactive CUDA GEMM Ladder App](/gemm-ladder-cuda/) to step through all 9 stages, tweak the 7 autotuner knobs, and inspect the code side-by-side.
{: .prompt-info }

After writing [Part 2](/posts/why-faster-gpus-leave-lazy-kernels-starving/), I was curious what it actually takes to push a kernel across the Roofline yourself—not just read about it. So I implemented the classic CUDA matrix-multiplication ("GEMM") ladder from scratch in [`my_matmul_kernels.py`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py) and ran every kernel across **three generations of NVIDIA GPUs: a Tesla T4 (Turing), an A100-SXM4 (Ampere), and an H100 HBM3 (Hopper)**.

Starting from the simplest kernel you'd naturally write and stepping up one optimization at a time, three things stood out to me along the way:

1. **Moving *right* on the HBM Roofline is only half the story.** Several big speedups don't change HBM arithmetic intensity at all—they climb *vertically* by clearing on-chip bottlenecks.
2. **An optimization that helps on paper can get slower in practice.** On A100 and H100, my 1D tiled kernel (Kernel 4) actually ran **27%–32% slower** than Kernel 3 in Numba-CUDA—and digging into why taught me a lot about warps and registers.
3. **Faster GPUs widen the gap to cuBLAS.** Running the exact same Kernel 6 from T4 → A100 → H100 made it **5.7× faster** (`1.75 → 10.06 TFLOP/s`), yet its share of true-FP32 cuBLAS **dropped from 62.0% → 40.8% → 21.7%**, echoing what we saw on paper in Part 2.

To keep the math grounded in the measurements, we'll track **two** 32-bit floating-point (`FP32`, $4\text{ bytes/float}$, $1\text{ FMA} = 2\text{ FLOPs}$) numbers for every kernel—**$I_{\text{HBM}}$** (FLOPs per HBM byte) and **$I_{\text{SMEM}}$** (FLOPs per on-chip SMEM byte)—right alongside the measured T4, A100, and H100 timings.

<div class="gemm-fig" data-scene="roofline-twist" data-step="5"></div>

*Benchmark setup: All timings below come from `(2048, 2048) × (2048, 2048)` true FP32 runs (`17.18 GFLOPs`, `CUPY_TF32=0` so cuBLAS uses FP32 rather than TF32), median of 10 CUDA-event iterations after 3 warmups, verified against `cp.matmul` (`rtol=1e-4, atol=1e-4`). Full scripts and results live in [`README.md`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/README.md).*

---

## 1. Starting Simple: Global Memory Coalescing (`Naive → Coalesced`)

Let's start with the most natural matrix-multiplication kernel you'd write on day one: assign one thread to each output cell `C[out_row, out_col]` and loop over `k`.

To see why that first version ([`my_naive_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L21-L36)) runs so slowly, it helps to know two hardware facts about how a GPU reads off-chip HBM:
- Threads execute in lockstep groups of **32** called a **warp** (`threadIdx.x = 0..31`).
- HBM doesn't ship one 4-byte float at a time—it delivers **32-byte sectors ("crates" of 8 floats)**.

In Kernel 1, I mapped `threadIdx.x` to `out_row`. Because matrices are stored row-major, Lane 0 reads `matA[0, k]` while Lane 1 reads `matA[1, k]`—separated by $K \times 4\text{ bytes}$ ($8\text{ KB}$ at $K = 2048$). Each lane ends up pulling its own 32-byte crate from HBM and throwing away **7 of the 8 floats (87.5% waste)**.

Kernel 2 ([`my_mem_coalesced_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L38-L63)) fixes this with a single-line swap (`tx` → `out_col`, `ty` → `out_row`). Now all 32 lanes share the same `out_row` (1 hardware broadcast crate from `matA`) and walk 32 adjacent columns of `matB` (4 contiguous crates, 100% used; `matC` stores also drop from 32 sectors to 4).

```python
# Kernel 1 (Naive): tx strides across rows -> 32 crates from A + 1 from B = 33 sectors
out_row = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x
out_col = cuda.threadIdx.y + cuda.blockIdx.y * cuda.blockDim.y

# Kernel 2 (Coalesced): 1-line swap -> 1 broadcast from A + 4 contiguous from B = 5 sectors
out_row = cuda.threadIdx.y + cuda.blockIdx.y * cuda.blockDim.y
out_col = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x
```

**FLOPs / Byte moved (per 32-lane warp, per $k$-step = $32\text{ FMAs} = 64\text{ FLOPs}$):**

$$I_{\text{HBM}}^{\text{(K1 Naive)}} = \frac{64\text{ FLOPs}}{(32 + 1) \times 32\text{ B}} = \frac{64}{1{,}056} \approx \mathbf{0.061\text{ FLOPs/byte}}$$

$$I_{\text{HBM}}^{\text{(K2 Coalesced)}} = \frac{64\text{ FLOPs}}{(1 + 4) \times 32\text{ B}} = \frac{64}{160} = \mathbf{0.40\text{ FLOPs/byte}} \quad (6.6\times \text{ fewer HBM bytes})$$

**What we measured (`2048³` FP32):** **2.6×–3.9× speedup** from that one swap—T4 jumped `59.5 → 234.0 GFLOP/s` (**3.9×**, feeling the relief most on its narrower GDDR6 bus), A100 jumped `291.1 → 767.2`, and H100 jumped `488.7 → 1,267.5 GFLOP/s`.

<div class="gemm-fig" data-scene="coalescing" data-initial-naive="true"></div>

> **What Breaks & What Moves in `ncu`**
> - **Watch out for:** Swapping `out_row`/`out_col` inside the kernel while forgetting to swap `grid.x`/`grid.y` at launch, or using a leading dimension `N` that breaks 32-byte alignment.
> - **Profiler signal:** `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` drops ~6.6× and Sectors-per-Request on `matB`/`matC` snaps to **4.0**.
{: .prompt-warning }

---

## 2. Caching in Shared Memory — And My First Real Surprise (`SMEM → 1D Tiled`)

Once coalescing clicked, the next question was obvious: even at 100% sector efficiency, $0.40\text{ FLOPs/byte}$ is still **46× below** H100's FP32 ridge ($18.4\text{ FLOPs/byte}$). Why is every thread walking all the way back to off-chip HBM (~400–800 cycles) on every loop step when neighboring threads in the same block need the exact same values?

### Kernel 3: Staging Tiles in On-Chip Shared Memory

Full matrices won't fit in per-SM Shared Memory (SMEM), but two `32 × 32` FP32 tiles take only $32 \times 32 \times 4\text{ B} \times 2 = \mathbf{8\text{ KiB}}$ per block. In [`make_shared_memory_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L66-L131), a `32 × 32` block (1,024 threads) cooperatively loads one tile of `matA` and one tile of `matB` into SMEM, calls `cuda.syncthreads()`, computes partial dot products from fast SRAM, and slides across $K$.

One detail that tripped me up at first: why does a 1,024-thread block give **32×** HBM reuse instead of 1,024×? Because each element `sh_memA[r, k]` is only needed by the **32 threads** in row `r`, and `sh_memB[k, c]` by the **32 threads** in column `c`—cutting HBM reads per $K$-tile from $65{,}536$ to $2{,}048$.

Writing that out gives a handy FP32 formula you can reuse for **any** tiled block $(BM \times BN)$ stepping by $BK$:

$$I_{\text{HBM}} = \frac{2 \cdot BM \cdot BN \cdot BK}{4\,(BM \cdot BK + BK \cdot BN)} = \frac{BM \cdot BN}{2\,(BM + BN)}$$

Something I wish I'd noticed earlier: **$BK$ cancels out completely.** Changing $BK$ doesn't change total HBM bytes per FLOP—it trades off fewer `syncthreads()` barriers against a larger SMEM footprint.

**FLOPs / Byte moved (Kernel 3: $BM = BN = BK = 32$):**

$$I_{\text{HBM}}^{\text{(K3)}} = \frac{32 \times 32}{2(32 + 32)} = \mathbf{8.0\text{ FLOPs/byte}} \qquad I_{\text{SMEM}}^{\text{(K3)}} = \frac{2\text{ FLOPs}}{2 \times 4\text{ B}} = \mathbf{0.25\text{ FLOPs/byte}}$$

**What we measured (`2048³` FP32):** **3.6×–6.1× speedup**—T4 `234 → 837 GFLOP/s` (`29.6%` cuBLAS), A100 `767 → 4,685` (`34.6%`), H100 `1,268 → 7,503 GFLOP/s` (`16.2%`).

Once HBM quieted down 32×, a new bottleneck appeared on-chip. Sitting between the warp scheduler and SMEM is the **MIO (Memory I/O) queue**. Because every FMA (`dot_product += sh_memA[ty, i] * sh_memB[i, tx]`) still fires **2 SMEM loads**, that queue fills faster than it drains.

<div class="gemm-fig" data-scene="smem"></div>

> **What Breaks & What Moves in `ncu`**
> - **Watch out for:** Forgetting the *second* `cuda.syncthreads()` after the compute loop. Without it, fast warps jump to tile `t + 1` and overwrite `sh_memA`/`sh_memB` while slower warps are still reading tile `t`—causing silent numeric corruption.
> - **Profiler signal:** `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` drops **~20×–22×** (`150M → 6.9M–7.6M`), while `smsp__warp_issue_stalled_mio_throttle` rises to the #1 warp stall reason on all three GPUs.
{: .prompt-warning }

### Kernel 4: Why 1D Tiling Got Slower on A100 & H100

Next, I tried moving one operand into registers (65,536 32-bit registers/SM on H100—faster than SMEM and off the MIO queue). In [`make_one_d_tiled_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L134-L217), we shrink the block from 1,024 threads to **128 threads (4 warps)**, give each thread a vertical strip of `TM = 8` output cells in `thread_results[0..7]`, and reuse `b_val` from `shmem_B` across all 8 FMAs:

```python
# Kernel 4 (1D Tiling, BM=32, BN=32, BK=32, TM=8)
for dot_k in range(BK):
    b_val = shmem_B[dot_k, thread_col]            # 1 SMEM read into register...
    for tm in range(TM):                          # ...reused across 8 FMAs!
        thread_results[tm] += shmem_A[thread_row_base + tm, dot_k] * b_val
```

**Theoretical FLOPs / Byte moved (Kernel 4: $BM = BN = BK = 32,\; TM = 8$):**

$$I_{\text{HBM}}^{\text{(K4)}} = \mathbf{8.0\text{ FLOPs/byte}}\;\text{(unchanged)} \qquad I_{\text{SMEM}}^{\text{(K4)}} = \frac{16\text{ FLOPs}}{9 \times 4\text{ B}} \approx \mathbf{0.44\text{ FLOPs/byte}}\;\left(1.125\text{ rd/FMA}\right)$$

**Here is where the benchmark surprised me:** T4 stayed flat (`837.0 → 835.4 GFLOP/s`), while **A100 dropped 27% (`4,685 → 3,421 GFLOP/s`) and H100 dropped 32% (`7,503 → 5,134 GFLOP/s`)**.

Looking at the Nsight Compute reports explains why:
1. **Too few warps per block:** Keeping `BM = BN = 32` with `TM = 8` cut each block from **32 warps (1,024 threads)** down to just **4 warps (128 threads)** without raising HBM reuse (still `32×`).
2. **Register pressure collapsed occupancy on A100 & H100:** Numba *did* promote `thread_results[0..7]` into hardware registers (**zero Local Memory spills** in `ncu`), but registers/thread doubled from **`32 → 64–70`**. Combined with 4-warp blocks, achieved occupancy plunged from **`93.8% → 35.0%` on A100** and **`92.4% → 33.9%` on H100** (while T4 stayed at **`79.4%`**), leaving `long_scoreboard` as the top stall.

Even when register promotion succeeds, notice the hard floor in $1 + \frac{1}{TM}$: because `shmem_A` still costs 1 load per FMA, **1D tiling can never drop below `1.0` SMEM read per FMA**.

<div class="gemm-fig" data-scene="1d"></div>

---

## 3. 2D Outer Products, Warp Tiling & `LDS.128`: Area Beats Perimeter

### Kernel 5: 2D Thread Tiling Breaks Past `1.0` SMEM Read/FMA

To get below `1.0` SMEM read per FMA, each thread has to reuse **both** operands in registers. In [`make_two_d_tiled_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L220-L314), every thread owns a 2D `TM × TN` (`4 × 4` = 16 accumulators) patch of `matC`. At each `dot_k`, it loads a tiny perimeter (`reg_M[4]` + `reg_N[4]` = 8 floats) and computes all 16 FMAs as a **register outer product**. Growing the block to `BM = 64, BN = 64, BK = 16` keeps SMEM at the exact same **8 KiB**, brings us back up to **256 threads (8 warps)**, and doubles HBM reuse to **64×**.

**FLOPs / Byte moved (Kernel 5: $BM = BN = 64,\; BK = 16,\; TM = TN = 4$):**

$$I_{\text{HBM}}^{\text{(K5)}} = \frac{64 \times 64}{2(64 + 64)} = \mathbf{16.0\text{ FLOPs/byte}} \qquad I_{\text{SMEM,thread}}^{\text{(K5)}} = \frac{32\text{ FLOPs}}{8 \times 4\text{ B}} = \mathbf{1.00\text{ FLOPs/byte}}\;\left(0.50\text{ rd/FMA}\right)$$

**What we measured (`2048³` FP32):** Immediate recovery and new highs across all three GPUs—T4 jumped to **`1,296.0 GFLOP/s` (`45.8%` cuBLAS)**, A100 reached **`4,985.8` (`36.8%`)**, and H100 reached **`8,351.7 GFLOP/s` (`18.0%`)**.

At first glance, I thought we were done with shared memory. **Then I checked where Warp 0 actually landed—click "Reveal Hidden Warp 0 Flaw" below to see it.**

<div class="gemm-fig" data-scene="2d"></div>

### Kernel 6: Warp Tiling + Transposed `sh_memA` + `float4` Loads

This was one of my favorite things to learn: GPUs don't schedule threads individually—they schedule **32-lane warps** over **32 parallel 4-byte shared-memory banks** (think of 32 checkout lanes: if lanes hit different banks or broadcast the same address, all 32 finish in 1 cycle; if two lanes hit different addresses in the *same* bank, hardware serializes them into a **bank conflict**).

In Kernel 5, `patches_per_row = 64 / 4 = 16`, so Warp 0 (`tid 0..31`) wraps across two full rows into a skinny **`8 × 64` ribbon**—pulling $8 + 64 = 72$ unique SMEM floats ($288\text{ B}$) per `dot_k` for 512 FMAs ($I_{\text{SMEM,warp}} = 3.56\text{ FLOPs/byte}$). On top of that, storing `sh_memA` as `(64, 16)` means reading `reg_M[0..3]` down a column steps by stride 16—colliding on `Bank 0` and `Bank 16` and issuing 4 separate scalar `LDS.32` loads.

[`make_warp_tiled_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L319-L472) fixes **both** while keeping HBM intensity at the exact same `16.0 FLOPs/byte`:

1. **Explicit 3-level nesting (`Block 64×64 → 8 Warps 16×32 → 4×8 Lanes of 4×4`):** Reshaping Warp 0 into a compact `16 × 32` rectangle cuts its perimeter from **$72 \to 48$ unique floats (-33%)**, turning shared reads into free **8-way horizontal broadcasts on `tileA`** and **4-way vertical broadcasts on `tileB`**:

```python
# Kernel 6: 3-level nested coordinates (Block -> Warp -> Thread patch)
warp_id, lane_id = tid // WARP_SIZE, tid % WARP_SIZE
warp_row = (warp_id // warps_per_BN) * WM
warp_col = (warp_id % warps_per_BN) * WN
patch_row = (lane_id // patches_per_warp_tile) * TM
patch_col = (lane_id % patches_per_warp_tile) * TN
```

<div class="gemm-fig" data-scene="warp"></div>

2. **Transpose `sh_memA` on load to `(BK, BM) = (16, 64)` + 4-float loads ([Moves 1–3](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L402-L458)):** Now both `reg_M[0..3]` and `reg_N[0..3]` sit in 4 contiguous adjacent banks—**eliminating the load bank conflicts** (and in CUDA C++, letting the compiler pack 4 scalar reads into one 128-bit `LDS.128` instruction).

**FLOPs / Byte moved (Kernel 6: $BM = BN = 64,\; WM = 16,\; WN = 32$):**

$$I_{\text{HBM}}^{\text{(K6)}} = \mathbf{16.0\text{ FLOPs/byte}}\;\text{(unchanged)} \qquad I_{\text{SMEM,warp}}^{\text{(K6)}} = \frac{1{,}024\text{ FLOPs}}{(16 + 32) \times 4\text{ B}} \approx \mathbf{5.33\text{ FLOPs/byte}}\;(+50\%)$$

**What we measured (`2048³` FP32):** A clean vertical jump at constant `16.0 FLOP/B`—T4 climbed **+35%** to **`1,753.3 GFLOP/s` (`62.0%` cuBLAS, `29.4×` over Naive)**, A100 climbed to **`5,526.1` (`40.8%`, `19.0×`)**, and H100 climbed **+20%** to **`10,062.4 GFLOP/s` (`21.7%`, `20.6×`)**.

<div class="gemm-fig" data-scene="vectorized"></div>

> **What Breaks & What Moves in `ncu`**
> - **Watch out for:** Vectorized 4-float loads need explicit tail guards (`if global_a_col + 3 < K`, else scalar fallback) for non-multiple-of-4 shapes. Also, in Numba-CUDA, whether 4 consecutive scalar reads emit one `LDS.128`/`LDG.128` instruction depends on alignment and compiler codegen—always check SASS in `ncu` before assuming vectorization happened.
> - **Profiler signal:** `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` drops from **~15.97M → 0** on T4/A100 (and **28.6K** on H100, a **99.8% drop**), while registers/thread fall from **`72–76 → 56–62`**. Notably, `smsp__sass_inst_executed_op_shared_ld.sum` stayed flat at **15.97M** in Numba-CUDA—confirming the compiler kept emitting scalar `LDS.32` loads and that the speedup came from clearing bank conflicts and register pressure.
{: .prompt-warning }

---

## 4. Autotuning 7 Hyperparameters: Crossing the Ridge Without Falling Off Occupancy

At this point I wondered: if `64 × 64` gave us `16 FLOPs/byte` (still just under H100's `18.4` FP32 ridge), why not just crank everything up to `BM = BN = 128, WM = 32, WN = 64, TM = TN = 8`? On paper, that doubles every intensity number at once:

$$I_{\text{HBM}}^{\text{(128×128)}} = \frac{128 \times 128}{2(128 + 128)} = \mathbf{32.0\text{ FLOPs/byte}} \qquad I_{\text{SMEM,thread}}^{\text{(8×8)}} = \mathbf{2.00\text{ FLOPs/byte}} \qquad I_{\text{SMEM,warp}}^{\text{(32×64)}} \approx \mathbf{10.67\text{ FLOPs/byte}}$$

The catch is that every SM has fixed ceilings—**65,536 registers, fixed SMEM, and max threads/SM**—and every knob pulls against another:

- Larger `TM, TN` halves SMEM traffic, but pushes registers/thread from ~48 to ~104—shrinking **active blocks/SM (occupancy)** and risking **Local Memory spills** past 255 regs/thread.
- Larger `BM, BN` raises HBM intensity, but reduces total grid blocks—triggering **wave quantization** on smaller shapes (for example, launching 140 blocks on 132 H100 SMs runs 1 full wave plus a tail wave where 124 SMs sit idle).

Because Numba freezes shared and local array shapes at compile time, [`make_warp_tiled_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L319-L472) captures all 7 knobs `(BM, BN, BK, WM, WN, TM, TN)` in a closure, and [`is_valid_config`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L489-L506) prunes 972 combinations down to **216 valid hardware kernels**. Try toggling the knobs below across **H100**, **A100**, and **T4** to see which ceiling bites first:

<div class="gemm-fig" data-scene="autotune"></div>

---

## Measured Results vs. Theoretical Speed-of-Light (`2048 × 2048 × 2048`, True FP32)

Before looking at the measured timings, it helps to compute the **theoretical Speed-of-Light (SOL)** floor from [Part 2](/posts/why-faster-gpus-leave-lazy-kernels-starving/)—the fastest a `2048³` FP32 matmul ($2 \times 2048^3 \approx 17.18\text{ GFLOPs}$) could ever run if every FP32 CUDA core stayed 100% busy with zero overhead:

$$T_{\text{SOL}} = \frac{2 \times 2048^3}{\text{Peak FP32 FLOP/s}} = \frac{17.18\text{ GFLOPs}}{\text{Peak FP32 FLOP/s}}$$

Using each GPU's datasheet FP32 CUDA-core boost peak (`SMs × FP32 cores/SM × 2 FLOPs/FMA × boost clock`):
- **Tesla T4 (SM 7.5):** $40 \times 64 \times 2 \times 1.59\text{ GHz} \approx \mathbf{8.1\text{ TFLOP/s}} \implies T_{\text{SOL}} \approx \mathbf{2.12\text{ ms}}$ (`2,121 µs`)
- **A100-SXM4 (SM 8.0):** $108 \times 64 \times 2 \times 1.41\text{ GHz} \approx \mathbf{19.5\text{ TFLOP/s}} \implies T_{\text{SOL}} \approx \mathbf{0.88\text{ ms}}$ (`881 µs`)
- **H100 SXM5 (SM 9.0):** $132 \times 128 \times 2 \times 1.98\text{ GHz} \approx \mathbf{66.9\text{ TFLOP/s}} \implies T_{\text{SOL}} \approx \mathbf{0.26\text{ ms}}$ (`257 µs`; or `278 µs` at the `1.83 GHz` / `61.8 TF` clock used in Part 2)

Here is how every kernel in [`my_matmul_kernels.py`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py) stacks up against both that physical floor and measured `cuBLAS FP32` (median of 10 CUDA-event iterations after 3 warmups, `CUPY_TF32=0`, verified against `cp.matmul`):

| Rung | Kernel | HBM FLOP/B | On-Chip SMEM FLOP/B | Tesla T4 (SM 7.5) | A100-SXM4 (SM 8.0) | H100 HBM3 (SM 9.0) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SOL** | **FP32 CUDA-Core Peak (100% SOL)** | — | — | **2.12 ms** · 8,100 GF/s | **0.88 ms** · 19,500 GF/s | **0.26 ms** · 66,900 GF/s |
| **Ref** | **cuBLAS FP32 (`CUPY_TF32=0`)** | — | — | **6.074 ms** · 2,828 GF/s (100%) | **1.268 ms** · 13,546 GF/s (100%) | **0.371 ms** · 46,332 GF/s (100%) |
| **01** | [`my_naive_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L21-L36) | `0.06` | — *(33 sec/warp)* | 288.56 ms · 59.5 GF/s (2.1%) | 59.02 ms · 291.1 GF/s (2.1%) | 35.16 ms · 488.7 GF/s (1.1%) |
| **02** | [`my_mem_coalesced_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L38-L63) | `0.40` | — *(5 sec/warp)* | 73.41 ms · 234.0 GF/s (8.3%) | 22.39 ms · 767.2 GF/s (5.7%) | 13.55 ms · 1,267.5 GF/s (2.7%) |
| **03** | [`make_shared_memory_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L66-L131) | `8.0` | `0.25` *(2.0 rd/FMA)* | 20.53 ms · 837.0 GF/s (29.6%) | 3.67 ms · 4,685.1 GF/s (34.6%) | 2.29 ms · 7,502.9 GF/s (16.2%) |
| **04** | [`make_one_d_tiled_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L134-L217) | `8.0` | `0.44` *(1.13 rd/FMA)* | 20.57 ms · 835.4 GF/s (29.5%) | 5.02 ms · 3,421.1 GF/s (25.3%) | 3.35 ms · 5,134.4 GF/s (11.1%) |
| **05** | [`make_two_d_tiled_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L220-L314) | `16.0` | `1.00` thr / `3.56` warp | 13.26 ms · 1,296.0 GF/s (45.8%) | 3.45 ms · 4,985.8 GF/s (36.8%) | 2.06 ms · 8,351.7 GF/s (18.0%) |
| **06** | [`make_warp_tiled_matmul`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L319-L472) | `16.0` | `1.00` thr / `5.33` warp | **9.80 ms** · **1,753 GF/s (62.0%)** | **3.11 ms** · **5,526 GF/s (40.8%)** | **1.71 ms** · **10,062 GF/s (21.7%)** |
| **Gain** | **Kernel 6 vs. Kernel 1** | **262×** | — | **29.4× faster** | **19.0× faster** | **20.6× faster** |
{: .table .table-bordered .table-striped .kb-ladder-table }

*Note: Percentages in parentheses are relative to measured `cuBLAS FP32`. Against theoretical FP32 boost peak, even `cuBLAS` lands at **69.5%** on A100 (`1.27` vs. `0.88 ms`) and **69.3%** on H100 (`0.37` vs. `0.26 ms`), and **34.9%** on T4 (`6.07` vs. `2.12 ms`, where T4's 70W power budget throttles sustained clocks well below 1.59 GHz boost). Kernel 6 reaches **21.6% / 28.3% / 15.0%** of theoretical peak across T4 / A100 / H100.*

---

## 5. Why Faster GPUs Widen the Gap to cuBLAS — And Where Custom Kernels Win

If your hand-written FP32 kernel doesn't come close to `cuBLAS`, that's completely expected. Look at the `% cuBLAS` row across the three GPUs:
- **Tesla T4:** `62.0%` of cuBLAS (`1.75` vs. `2.83 TFLOP/s`)
- **A100 SXM4:** `40.8%` of cuBLAS (`5.53` vs. `13.55 TFLOP/s`)
- **H100 HBM3:** `21.7%` of cuBLAS (`10.06` vs. `46.33 TFLOP/s`)

Even though our *exact same* Kernel 6 ran **5.7× faster** on H100 than on T4, cuBLAS FP32 scaled **16.4×** across those three generations—matching what we talked about in [Part 2](/posts/why-faster-gpus-leave-lazy-kernels-starving/). Keeping Hopper's pipelines busy takes lower-level control that Numba-CUDA doesn't easily expose:
1. **Explicit vectorization & loop unrolling in CUDA C++:** forcing 128-bit vector loads/stores and full loop unrolling instead of hoping the compiler infers them from scalar loops.
2. **Overlapping memory loads with math:** fetching tile `t + 1` from HBM asynchronously in the background while the SM is still multiplying tile `t`, instead of waiting at a barrier between every tile.

So where do custom kernels actually pay off in real models? **When a GEMM doesn't live alone.**

In a Transformer MLP or projection layer, a matmul is almost always followed immediately by `+ Bias` and an activation (`GELU`/`SiLU`). Run those as three separate kernels (`cuBLAS GEMM → HBM → Bias → HBM → GELU → HBM`), and you write out and re-read the entire $M \times N$ output tensor twice—moving **$5 \times 4MN = 20MN$ bytes** of output HBM traffic.

Look at [Phase 3 of Kernel 6](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py#L462-L471): `dot_products[i, j]` is **already sitting hot in SM registers**. Applying `+ bias[out_col]` and `gelu(val)` right before the single store to `matC` cuts output HBM traffic **5×** (down to $4MN$ bytes) with zero extra kernel launches:

<div class="gemm-fig" data-scene="fusion"></div>

Keeping data on-chip once you've paid to load it is the habit that carries into everything that comes next—especially when we look at the fastest math units on the die.

### What's Next: Crossing From CUDA Cores to Tensor Cores

Everything we built in this post ran on standard 32-bit floating-point CUDA cores. On H100, we climbed from **35.16 ms** down to **1.71 ms**—with `cuBLAS` at **0.371 ms** (`371 µs`) and the physical CUDA-core Speed-of-Light sitting at **0.26 ms** (`257 µs` at `66.9 TFLOP/s`).

Yet sitting on the exact same chip, right next to those CUDA cores, are the **Tensor Cores**. By trading a bit of decimal precision (using lower-precision 16-bit numbers that preserve the numeric range), their theoretical throughput jumps **7× to 16× higher**—up to **989 TFLOP/s** on H100—dropping the theoretical floor for that same `2048³` matmul from **`257 µs` down to `17 µs`**.

The catch is that our one-number-at-a-time `a * b` loop can't touch a single Tensor Core. Instead of each thread multiplying individual scalars, groups of threads have to cooperate to feed whole mini-matrices into the Tensor Cores at once—and keep them fed at an even higher Roofline ridge. Exploring how Tensor Core math actually works, and how we program it from first principles, is where I'm headed next in [Part 4: Beyond CUDA Cores](/posts/beyond-cuda-cores-inside-tensor-cores/).

---

## Acknowledgments & Links

- **Interactive companion app:** Prefer hands-on exploration over prose? Launch the [Interactive CUDA GEMM Ladder App](/gemm-ladder-cuda/).
- **Source code, 3-GPU benchmarks & Colab `ncu` runner:** [`my_matmul_kernels.py`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/my_matmul_kernels.py), [3-GPU benchmark README](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/README.md), and [`My_MatMul_Kernels_Colab.ipynb`](https://github.com/karthikBalasubramanian/Kernel-Engg/blob/assignment-2/lecture8/My_MatMul_Kernels_Colab.ipynb).
- **Interactive animations:** Built with assistance from **Google Neon**.
- **Learning acknowledgment:** Built while working through the [Vizuara AI Kernel Engineering Workshop](https://kernelworkshop.vizuara.ai/) by [Vizuara.ai](https://vizuara.ai/).
- **References:** Simon Boehm, [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*](https://siboehm.com/articles/22/CUDA-MMM); Samuel Williams et al., *Roofline: An Insightful Visual Performance Model for Multicore Architectures* (*CACM*, 2009); and NVIDIA's [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) and [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/).

<script defer src="/assets/js/gemm-ladder-figs.js"></script>
