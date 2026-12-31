---
layout: post
title: "From Unfused Attention to FlashAttention: Putting Kernel Engineering to Work"
date: 2026-12-22
description: "Bringing Parts 2–4 together on the heart of every modern LLM: why standard 4-kernel attention moves 6 GiB of throwaway intermediates on a 4,096-token prompt, and how FlashAttention uses tiling, online softmax, and Tensor Cores to keep everything on-chip."
categories: [Inference Engineering]
tags: [llm-inference, gpu-kernels, attention, flashattention, tensor-cores, hopper]
series: kernel-engineering
series_part: 5
math: true
---

{% include series-nav.html %}

Over the last three posts, we built up the core tools of GPU kernel engineering from the ground up: the H100 memory hierarchy and Roofline ridge ([Part 2](/posts/why-faster-gpus-leave-lazy-kernels-starving/)), tiling, coalescing, and keeping intermediates on-chip ([Part 3](/posts/every-fix-moves-the-bottleneck-cuda-gemm-ladder/)), and how each Streaming Multiprocessor (SM) feeds mini-matrices to its Tensor Cores through `mma.sync`, fragments, `ldmatrix`, and XOR swizzling ([Part 4](/posts/beyond-cuda-cores-inside-tensor-cores/)).

Now it is time to put all of those pieces to work on the operation at the center of every modern Large Language Model: **Attention**.

We will start with a quick map of where attention sits inside a Transformer block, break down why **standard (unfused) attention** wastes gigabytes of HBM bandwidth and leaves our `989.4 TFLOP/s` Tensor Cores starving, and then introduce **FlashAttention**—showing how **tiling**, **online softmax**, and keeping every matrix multiply on **Tensor Cores** solve the bottleneck.

*(If you want the geometric, first-principles intuition for dot products, cosine similarity, and why queries attend to keys, check out my earlier post, [The Flashlight and the Shadow](/ml/2026/09/02/utility_of_dot_products_in_attention.html). Here we jump straight to the matrix shapes and what happens on silicon.)*

---

## 1. Where Attention Lives in a Modern LLM

At a high level, an LLM takes raw text, tokenizes it into integer **token IDs**, and maps each ID to a dense vector called a **token embedding**. Older Transformer architectures added a positional embedding right at this input stage. Modern LLMs generally skip additive positional embeddings at the input and inject position **inside** the attention block instead—most commonly via **RoPE** (Rotary Position Embeddings) applied to queries and keys before they are multiplied.

Those input embeddings then pass through a stack of **Transformer blocks**. Toggle between a classic Pre-Norm block and a modern Qwen-like block below to see the residual skip flow and where **Attention** sits:

<div class="fa-fig" data-scene="transformer-block"></div>

A few details have evolved over time: **RMSNorm** largely replaced LayerNorm, **dropout** is typically dropped in modern LLM pretraining, and many frontier models swap the dense feed-forward network (FFN) for a **Mixture of Experts (MoE)**. A single final output norm sits after the very last block, before predicting the next token.

### Single-Head vs. Multi-Head Shapes

Inside the **Attention** block, each token gathers context from the tokens before it. We project the input embeddings $X$ through three learned weight matrices: $W_Q$, $W_K$, and $W_V$.

To keep the math concrete throughout this post, let's use a **Qwen-like model** in **`BF16` (2 bytes per number)** with:
- Sequence length: **$N = 4,096$ tokens**
- Embedding dimension: **$d_{\text{model}} = 4,096$** → input $X$ has shape **`(4096, 4096)`** (`32 MiB`)
- **32 attention heads**, each with head dimension **$d_{\text{head}} = 128$** (`32 × 128 = 4,096`)

For a **single attention head**, $W_Q$, $W_K$, and $W_V$ each have shape `(4096, 128)`. Multiplying $X$ by each produces three `(4096, 128)` matrices—one 128-number vector per token:
- **Query ($Q = X W_Q$):** `(4096, 128)` — `1 MiB` per head (`32 MiB` across all 32 heads)
- **Key ($K = X W_K$):** `(4096, 128)` — `1 MiB` per head (`32 MiB` across all 32 heads)
- **Value ($V = X W_V$):** `(4096, 128)` — `1 MiB` per head (`32 MiB` across all 32 heads)

*(Note: Many modern Qwen models use **Grouped-Query Attention (GQA)** to share fewer `K`/`V` heads across the 32 `Q` heads, which shrinks KV cache traffic during serving. Here we stick to standard 32-head attention so the core shapes and FlashAttention math stay easy to follow.)*

Each head produces its own context-enriched output matrix $O$ of shape `(4096, 128)`. Once all 32 heads finish, we concatenate their outputs side by side back into `(4096, 4096)` and pass the result through the output projection $W_O$.

### Standard Attention as 4 Unfused Kernels

For a single head, standard (unfused) attention without a mask executes as **four separate kernels**:

1. **Attention scores ($S = Q K^T$):** Multiplies `(4096, 128) × (128, 4096)` to produce **`S` of shape `(4096, 4096)`** (`32 MiB` per head, **`1,024 MiB` / `1 GiB` across all 32 heads**).
2. **Scale:** Divides every score by $\sqrt{d_{\text{head}}} = \sqrt{128}$ so dot products stay well-scaled. Output $S'$ is still `(4096, 4096)`.
3. **Softmax ($P = \text{softmax}(S')$):** Turns each row of scores into **attention probabilities `P`** that sum to 1. Still `(4096, 4096)`.
4. **Weighted value sum ($O = P V$):** Multiplies `(4096, 4096) × (4096, 128)` to produce the final context matrix **`O` of shape `(4096, 128)`** (`1 MiB` per head, `32 MiB` across all 32 heads).

*(In causal decoder models, eager PyTorch adds a **5th kernel**—`masked_fill_`—to set future upper-triangular positions to $-\infty$ before softmax, adding yet another `(N, N)` round-trip to HBM.)*

> **Where does the `(N, N)` square actually appear?** In **prefill** (reading the whole prompt at once) and **training** (forward and backward passes). During **decode** (generating one new token at a time), there is only **one** new query row meeting the cached keys and values, so the square never forms—decode is a separate KV-cache bandwidth problem.
{: .prompt-info }

---

## 2. Why Unfused Attention Breaks on an H100

On paper, those four steps look clean and harmless. On a real GPU like the H100, they hit two hard walls—and both come from **writing the `(N, N)` intermediate matrices (`S` and `P`) out to HBM and reading them right back**.

### Problem 1: Quadratic (`O(N²)`) Memory & Wasted HBM Traffic

The only tensor we actually want out of the attention block is **`O`**, shape `(4096, 128)`. Both `S` and `P` are **throwaway intermediates** of shape `(N, N)`. Whenever you double the prompt length (`N → 2N`), both the memory size of `S` and `P` and the compute FLOPs of `QK^T` and `PV` **quadruple (`4×`)**.

Even at **`N = 4,096`** (`d_head = 128`, 32 heads, `BF16`), the `(N, N)` matrices are **`32×` larger** than `Q`, `K`, `V`, or `O`. Across all four unfused kernels, here is how many bytes travel across the HBM bus:

| Kernel | Reads from HBM | Writes to HBM | Total (32 heads) |
| :--- | :--- | :--- | :--- |
| **1. `QK^T`** | `Q` + `K` (`64 MiB`) | `S` (`1,024 MiB`) | **1,088 MiB** |
| **2. Scale** | `S` (`1,024 MiB`) | `S'` (`1,024 MiB`) | **2,048 MiB** |
| **3. Softmax** | `S'` (`1,024 MiB`) | `P` (`1,024 MiB`) | **2,048 MiB** |
| **4. `PV`** | `P` (`1,024 MiB`) + `V` (`32 MiB`) | `O` (`32 MiB`) | **1,088 MiB** |
| **Total unfused** | | | **6,272 MiB** (`6,144 MiB` / **`6 GiB`** on `S/P` alone!) |
{: .table .table-bordered .table-striped }

Compare that to the actual inputs and outputs (`Q`, `K`, `V`, `O`), which total just **`128 MiB`**. That means **`98%` of theoretical HBM traffic (`6,144 / 6,272 MiB`)** is spent hauling throwaway intermediate matrices back and forth between HBM and the SMs.

And at long context lengths, it gets far worse. For **`N = 32,768`** (a common native context window for Qwen3-class models), a single `(32,768 × 32,768)` matrix in `BF16` is **`2 GiB` per head**—**`64 GiB` across 32 heads** for *one* matrix. Holding both `S` and `P` (or raw and scaled copies of `S`) at once takes **`128 GiB`**, which already overflows an H100's **`80 GB` HBM3** in a single layer before you even count model weights.

<div class="fa-fig" data-scene="hbm-traffic"></div>

### Problem 2: Non-Matmul Steps Dominate Wall-Clock Time

If you only counted arithmetic operations, you would think `scale` and `softmax` barely register next to the two matrix multiplies (`QK^T` and `PV`), which do **`4 × 32 × 4,096 × 4,096 × 128 = 274.9 billion` FLOPs** at `N = 4,096`.

Yet in unfused attention, those in-between steps eat a huge share of **wall-clock time**. Why?
- Both kernels pull an entire `(N, N)` matrix out of HBM and write a whole `(N, N)` matrix right back, giving them tiny arithmetic intensity—far left of the H100's **Roofline ridge** (`989.4 TFLOP/s ÷ 3.35 TB/s ≈ 295 FLOPs/byte` from [Part 2](/posts/why-faster-gpus-leave-lazy-kernels-starving/)).
- On top of HBM traffic, softmax computes an exponential (`exp`) for every score, adding heavy work on the SM's special-function units (SFUs). Either way, our **989.4 TFLOP/s Tensor Cores** sit idle between matrix multiplies waiting for `S` and `P` to finish bouncing through HBM.

---

## 3. How FlashAttention Solves Both Bottlenecks

**FlashAttention** asks a simple kernel-engineering question: *if `S` and `P` are throwaway intermediates, why do they ever leave the SM?*

Instead of four separate kernels bouncing `(N, N)` matrices through HBM, FlashAttention **fuses all four steps into a single kernel** using two core ideas: **tiling on-chip** and **online softmax**.

### Idea 1: Tile On-Chip — Keep Matrix Multiplies on Tensor Cores

Just like we tiled matrix multiplication in [Part 3](/posts/every-fix-moves-the-bottleneck-cuda-gemm-ladder/), we split `Q`, `K`, and `V` into small blocks ("tiles") sized to fit inside each SM's fast on-chip **Shared Memory (up to 228 KB/SM)** and register file.

Following the cleaner **FlashAttention-2** loop schedule (we will contrast this with FlashAttention-1's original loop order in Part 6):
- We assign each SM a **tile of $Q$ ($Q_i$)**. That SM owns the exact same output rows of **$O_i$**, initialized to zero in `FP32` registers.
- Inside a loop, the SM streams small **tiles of $K$ ($K_j$) and $V$ ($V_j$)** from HBM into Shared Memory one pair at a time *(as many SMs run different $Q_i$ tiles in parallel, the H100's 50 MB L2 cache naturally serves reused $K_j, V_j$ tiles)*.
- Every **matrix multiplication**—both **$S_{ij} = Q_i K_j^T$** and **$\tilde{P}_{ij} \cdot V_j$** (using the unnormalized tile weights $\tilde{P}_{ij}$)—runs on the **Tensor Cores**, using the same `mma.sync`, register fragments, `ldmatrix`, and XOR-swizzled Shared Memory mechanics from [Part 4](/posts/beyond-cuda-cores-inside-tensor-cores/) (or Hopper's 4-warp `wgmma`).
- Every **non-matmul step**—scaling, causal masking, `max`, `exp`, and rescaling—runs right next door on the **CUDA cores and Special Function Units (SFUs)** inside the same SM sub-partition.
- Each tiny $S_{ij}$ tile is immediately discarded once the running output is updated in `FP32` registers. Only after looping over all $K_j, V_j$ tiles does the SM write the finished $O_i$ back to HBM **once**.

<div class="fa-fig" data-scene="tiled-sm-flow"></div>

### Idea 2: Safe Softmax → Online Softmax (1 Fused Sweep)

At first glance, tiling attention looks impossible because **softmax needs the entire row**. In **`FP16`** (whose max value is **`65,504`**), `e^x` overflows as soon as a score exceeds **`~11.09`**—and real attention scores cross that regularly. To prevent overflow, kernels use **safe softmax**, subtracting the row maximum $m = \max(x)$ before exponentiating:

$$\text{softmax}(x_k) = \frac{e^{x_k - m}}{\sum_r e^{x_r - m}}$$

*(Even though `BF16` shares `FP32`'s huge exponent range and only overflows above `~88.72`, every framework still subtracts the row max because it costs almost nothing and works safely in both `FP16` and `BF16`.)*

Normally, safe softmax sweeps a row **three times**:
1. **Sweep 1:** read the row to find the maximum `m`.
2. **Sweep 2:** read the row again to sum $e^{\text{score} - m}$.
3. **Sweep 3:** read the row a third time to divide each exponential by that sum.

**Online softmax** (Milakov & Gimelshein, 2018) merges Sweeps 1 and 2 into a single pass by updating the running max and running sum together. For *standalone* softmax, writing out the final probabilities still takes a **second sweep** once the final sum is known—because early entries can't be divided until the end of the row is reached.

**Attention does even better:** it never needs to save the probabilities `P`—only the final weighted mix **`O`**. To do that in **1 fused sweep** over keys and values, each row carries just **3 running numbers** in registers:

- **$m$** — the **largest score seen so far** (starts at $-\infty$).
- **$\ell$** — the **running softmax denominator**: the sum of $e^{\text{score} - m}$ across all tiles seen so far (starts at `0`).
- **$\tilde{O}$** — the **running unnormalized output**: each value multiplied by its $e^{\text{score} - m}$, summed up *before* dividing by $\ell$ (starts at `0`).

When a new tile $S_{ij}$ arrives, suppose it contains a **bigger** score than anything we saw before ($m_{\text{new}} > m_{\text{old}}$). Our old $\ell_{\text{old}}$ and $\tilde{O}_{\text{old}}$ were shifted by $m_{\text{old}}$, not $m_{\text{new}}$. Instead of going back to re-read old tiles, we multiply both by a single **rescale factor** $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$. Because multiplying powers of $e$ adds their exponents, the old max cancels out for every past score at once ($e^{s - m_{\text{old}}} \cdot e^{m_{\text{old}} - m_{\text{new}}} = e^{s - m_{\text{new}}}$).

*(If the new tile has no bigger score, $m_{\text{new}} = m_{\text{old}}$, so $\alpha = e^0 = 1$ and nothing changes.)*

Putting that together, every tile runs these four steps:

1. **Update the running max:**
   $$m_{\text{new}} = \max(m_{\text{old}},\, m_{\text{tile}})$$
2. **Rescale the old denominator and add the new tile's exponentials:**
   $$\ell_{\text{new}} = \underbrace{\alpha \cdot \ell_{\text{old}}}_{\text{past tiles, rescaled}} + \underbrace{\sum e^{S_{ij} - m_{\text{new}}}}_{\text{new tile}}$$
   where $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$.
3. **Rescale the old partial output and add the new tile's weighted values:**
   $$\tilde{O}_{\text{new}} = \underbrace{\alpha \cdot \tilde{O}_{\text{old}}}_{\text{past output, rescaled}} + \underbrace{e^{S_{ij} - m_{\text{new}}} V_j}_{\text{new tile}}$$
4. **Divide by $\ell$ once at the very end** after the last `K_j, V_j` tile finishes:
   $$O_i = \frac{\tilde{O}_{\text{final}}}{\ell_{\text{final}}}$$

There is **zero approximation** here—every past and present score ends up shifted by the exact same final max and divided by the exact same final denominator.

Click through the concrete 4-score example below to watch a bigger score in Tile 2 trigger the exact rescale—and match full-row safe softmax to the last decimal:

<div class="fa-fig" data-scene="online-softmax"></div>

---

## 4. Putting It Together: Tile Traversal & Pseudocode

Before reading the loop in code, watch how FlashAttention-2 traverses the matrices as tiles (adapted from Tri Dao's paper): **`Q`** sits on the left with each row tile `Q_i` assigned to a **different SM** (the **parallel outer loop**), while **`K^T`** sweeps left-to-right across the top and **`V`** sweeps top-to-bottom on the right (**sequentially inside that SM** as the **inner `j` loop**). Each virtual **`S_ij → P̃_ij`** tile is computed on-chip and immediately discarded, while **`O_i`** accumulates in FP32 registers on the far right. Try switching between `Q₀` and `Q₃` with **Causal: ON** to also see why bottom rows do far more work than top rows:

<div class="fa-fig" data-scene="tile-traversal"></div>

Combining tiling, online softmax, and Tensor Cores, here is the entire fused FlashAttention forward pass for one `Q_i` tile:

```text
# Each SM owns one tile Q_i and its matching output rows O_i
Q_i     = load_from_HBM(Q, tile=i)            # pinned in Shared Memory (read once)
O_tilde = zeros_fp32()                        # unnormalized running output (Õ_i) in FP32 registers
m_i     = -inf                                # running row-wise max
l_i     = 0                                   # running softmax denominator (ℓ_i)

for each K_j, V_j tile from HBM into Shared Memory:

    # 1. Tensor Cores: S_ij = Q_i @ K_j^T  (mma.sync / wgmma, Part 4)
    S_ij = tensor_core_matmul(Q_i, K_j.T)

    # 2. CUDA Cores / SFUs: scale, causal mask, and online softmax update
    S_ij    = apply_scale_and_causal_mask(S_ij)
    m_new   = max(m_i, row_max(S_ij))
    alpha   = exp(m_i - m_new)                # rescale factor; 0 on first tile (exp(-inf) = 0)
    P_tilde = exp(S_ij - m_new)               # unnormalized tile weights (P̃_ij)
    l_i     = alpha * l_i + row_sum(P_tilde)

    # 3. Rescale old output + Tensor Cores: accumulate P̃_ij @ V_j into FP32 O_tilde
    O_tilde = alpha * O_tilde + tensor_core_matmul(cast_bf16(P_tilde), V_j)
    m_i     = m_new
    # S_ij and P_tilde are discarded right here — never written to HBM!

# 4. Divide once at the end and write finished O_i back to HBM once
O_i = O_tilde / l_i
store_to_HBM(O, tile=i, O_i)
```

*(During **training**, FlashAttention also stores one tiny $O(N)$ log-sum-exp vector per row—not the $O(N^2)$ matrix `P`—so the backward pass can recompute `S_ij` and `P_ij` on-chip with fast Tensor Cores instead of loading gigabytes from HBM.)*

### What FlashAttention Solves—and Where It Still Hits Limits

**What it solves (memory travel):**
- **Peak HBM storage:** Drops from **`O(N²)`** (`2 GiB` of `S` and `P` at `N = 4,096`; **`128 GiB`** at `N = 32,768`) down to **`O(N · d)`**—just `Q, K, V, O` (`~1 KiB/token` per head at `d = 128` in `BF16`, so even `128K` tokens take `~128 MiB` per head and `1M` tokens take `~1 GiB`, while SRAM depends only on tile size).
- **HBM traffic & arithmetic intensity:** Shrinks from $O(Nd + N^2)$ to $O(N^2 d^2 / M)$, where $M$ is the SM's on-chip SRAM size. Eliminating those `(N, N)` HBM round-trips pushes attention sharply rightward on the Roofline toward our **989.4 TFLOP/s Tensor Cores**.

**Where it still hits limits:**
1. **It fixes *memory travel*, not *compute*:** Total FLOPs are still **`O(N² d)`** (`274.9 billion` FLOPs at `N = 4,096`, and slightly more in training due to backward recomputation). Doubling $N$ still quadruples runtime—so at `128K–1M` tokens, you run into compute time (plus total multi-layer KV-cache HBM and 64-bit indexing past $2^{31}$ elements), not FlashAttention's SRAM limit.
2. **Great for *training and prefill*, poor for *decoding*:** Look back at the Tri Dao tile diagram above: the **outer `i` loop** (`Q` tiles on the left) is distributed across SMs, while the **inner `j` loop** (`K^T` and `V`) runs sequentially inside each SM. During prefill (`N = 4,096` with `64`-row tiles), `64` tiles × `32` heads launches **`2,048` blocks**, easily saturating all **132 active H100 SMs**. During single-user decoding (only **1 new query token**), there is just **1 query tile** per head—launching `32` blocks and leaving **`100` SMs (`~76%` of the GPU) sitting idle** while those 32 SMs crawl sequentially through the `j` loop. Because online softmax is associative, the `j` loop does not strictly have to stay sequential in principle—decode-optimized attention kernels are something I plan to revisit once I've studied and implemented them myself. *(Even during causal prefill, bottom rows visit far more `j` tiles than top rows—compare `Q₀` vs. `Q₃` in the diagram above—so real kernels launch the heaviest bottom rows first to avoid a slow tail wave.)*

---

### What's Next: From FlashAttention-1 to FlashAttention-4

What we walked through here is the **core idea** behind FlashAttention—using the cleaner **FlashAttention-2** outer-`Q` loop schedule and deferred softmax division. Just like our [CUDA GEMM ladder](/posts/every-fix-moves-the-bottleneck-cuda-gemm-ladder/) showed that fixing one bottleneck immediately exposes the next, FlashAttention had to be redesigned three more times as NVIDIA moved from **Ampere** to **Hopper** to **Blackwell**.

In [Part 6](/posts/from-flash-attention-1-to-4-hardware-co-design/), we trace that full evolution from first principles: why FlashAttention-1's `Split-K` left SMs underutilized, how FlashAttention-2 fixed it with `Split-Q`, how FlashAttention-3 choreographed Hopper's `TMA` and `wgmma` warp groups into a ping-pong dance, and why Blackwell's `2.3×` faster Tensor Cores forced FlashAttention-4 to move accumulators into **Tensor Memory (`TMEM`)** and offload softmax exponentials onto CUDA cores.

---

## Acknowledgments & References

- **Learning acknowledgment:** Built while working through the [Vizuara AI Kernel Engineering Workshop](https://kernelworkshop.vizuara.ai/) by **Dr. Raj Dandekar** and [Vizuara AI Labs](https://vizuara.ai/).
- **Core papers:**
  - Tri Dao et al., [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135) (2022)
  - Tri Dao, [*FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*](https://arxiv.org/abs/2307.08691) (2023)
  - Maxim Milakov & Natalia Gimelshein, [*Online normalizer calculation for softmax*](https://arxiv.org/abs/1805.02867) (2018)
- **Hardware specs:** [NVIDIA H100 Tensor Core GPU Datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet) (`80 GB` HBM3, `3.35 TB/s`, `50 MB` L2 cache, `228 KB/SM` max shared memory, `989.4 TFLOP/s` dense FP16/BF16 Tensor Core peak).

<script defer src="{{ '/assets/js/flash-attention-figs.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>
