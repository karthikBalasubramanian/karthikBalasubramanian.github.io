---
layout: post
title: "Sign, Window, and Buckets: How Floating-Point Numbers Actually Work (FP32 to NVFP4)"
date: 2026-12-26
description: "An intuitive, first-principles guide to floating-point arithmetic: take 3.14 and watch it turn into bits across FP32, BF16, FP8, and NVFP4 using the Sign, Window, and Buckets mental model—plus an interactive float-to-bits converter."
categories: [Inference Engineering]
tags: [floating-point, fp32, bf16, fp8, nvfp4, quantization, llm-inference]
math: true
---

Modern AI hardware keeps shrinking the number of bits used to store a single number: from **32 bits (`FP32`)** down to **16 (`BF16`)**, **8 (`FP8`)**, and now **4 (`NVFP4`)**. Every time we cut the bit width in half, we double how many weights fit in memory and double how fast we can stream them into the compute units.

But what are we actually giving up when we squeeze a number like **`3.14`** from 32 bits down to 4 bits?

If you have ever looked at the IEEE 754 floating-point specification and bounced off terms like *biased exponent* and *significand*, there is a much simpler mental model. Every floating-point number is just three pieces:

1. **Sign** — Is the number positive or negative?
2. **Window** — Which power-of-two interval does it live in? (e.g. `[1, 2)`, `[2, 4)`, `[4, 8)`, …)
3. **Buckets** — Which evenly spaced tick mark *inside* that window is closest to our number?

In this post, we will take **`3.14`** and derive its exact bit pattern by hand across **FP32**, **BF16**, **FP8**, and **NVFP4**—and at the end, you can type any number into an interactive converter and flip individual bits yourself.

---

## 1. The Mental Model: Sign, Window, and Buckets

Computers only have a fixed budget of bits (`0`s and `1`s) to store a number. If you used those bits like a fixed ruler with evenly spaced ticks—say every `0.01`—you could represent `3.14` cleanly, but you would run out of range before you reached `1,000,000`, and you could never represent `0.00001` at all.

Floating-point arithmetic solves this by using **scientific notation in base 2**. Instead of one uniform ruler, it divides the number line into **power-of-two windows** (octaves):

```
...,  [0.25, 0.5),  [0.5, 1),  [1, 2),  [2, 4),  [4, 8),  [8, 16),  ...
        2⁻²           2⁻¹        2⁰       2¹       2²       2³
```

Notice what happens as you move right: every window is **twice as wide** as the one before it (`[1, 2)` has width `1`, `[2, 4)` has width `2`, `[4, 8)` has width `4`). Yet every format slices *each* window into the **exact same number of evenly spaced buckets**.

That gives floating-point numbers their defining property:
- **Near zero**, the windows are tiny, so the buckets are packed tightly together (high absolute precision).
- **Far from zero**, the windows are huge, so the buckets spread far apart (wide dynamic range, coarser absolute steps).

Every normal floating-point number is reconstructed from its three bit fields by one formula:

$$
\text{value} = (-1)^s \times 2^{e - \text{bias}} \times \left(1 + \frac{m}{2^M}\right)
$$

Here is what each piece means physically:
- **Sign ($s$, always 1 bit):** `0` means positive (`+1`), `1` means negative (`-1`).
- **Window ($e$, $E$ exponent bits):** Picks the starting power of two, $2^{e - \text{bias}}$. Why subtract a **bias**? So the stored exponent bits can be a plain unsigned integer (`0, 1, 2, …`) instead of needing a separate minus sign for small fractions like $2^{-5}$. For an $E$-bit exponent, the standard bias is $2^{E-1} - 1$.
- **Buckets ($m$, $M$ mantissa bits):** Slices the chosen window $[2^k, 2^{k+1})$ into $2^M$ equally spaced buckets. Because every number inside $[2^k, 2^{k+1})$ is at least $1 \times 2^k$, we don't waste a bit storing that leading `1`—it is **implicit**, and the $M$ mantissa bits simply index which of the $2^M$ buckets we land in, from `0` to $2^M - 1$.

> **The Core Trade-Off — Range vs. Precision:**
> - **More Window (Exponent) bits → Greater Range:** Every extra exponent bit *doubles* the number of power-of-two windows you can reach, exponentially expanding how huge and how tiny your numbers can get—at the cost of fewer bits left for buckets inside each window.
> - **More Bucket (Mantissa) bits → Greater Precision:** Every extra mantissa bit *doubles* the number of evenly spaced buckets inside each window, cutting the rounding error in half—at the cost of hitting your ceiling (overflow) or floor (underflow) much sooner.
{: .prompt-tip }

### Step 0: Find the Sign and Window for `3.14`

Before picking any format, let's plug **`3.14`** directly into the formula above:

$$
3.14 = (+1) \times 2^{e - \text{bias}} \times \left(1 + \frac{m}{2^M}\right)
$$

- **Sign:** Positive → **`s = 0`**.
- **Window ($2^{e - \text{bias}}$):** Since $2^1 = 2 \le 3.14 < 4 = 2^2$, `3.14` lives in the window **`[2, 4)`**, so we need $e - \text{bias} = \mathbf{1}$ (giving $2^1 = 2$, and $e = 1 + \text{bias}$ once we pick a format).
- **Position inside the window ($\frac{m}{2^M}$):** Divide `3.14` by the window start ($2$) and subtract the implicit leading `1`:
  $$
  \frac{3.14}{2} = 1.57 = 1 + \frac{m}{2^M} \quad \Longrightarrow \quad \frac{m}{2^M} = 0.57
  $$
  Notice this is the exact same thing as measuring how far `3.14` sits across `[2, 4)`—since a power-of-two window's width ($4 - 2 = 2$) always equals its start ($2$), $\frac{3.14 - 2}{4 - 2} = \frac{1.14}{2} = \mathbf{0.57}$.

In other words, `3.14` sits **57% of the way across the window `[2, 4)`**. Every format below has the exact same job: encode $e = 1 + \text{bias}$ for the window `[2, 4)`, then solve $m \approx 0.57 \times 2^M$ to pick the closest bucket.

---

## 2. Representing `3.14` Across Four Formats

### FP32 (32 bits: 1 Sign · 8 Window · 23 Buckets)

`FP32` (IEEE 754 single precision) is the classic workhorse of scientific computing and GPU accumulation.

- **Sign (1 bit):** `0` (positive)
- **Window (8 bits, bias = 127):** We need $e - 127 = 1$, so $e = 128$ (`10000000` in binary).
- **Buckets (23 bits):** `FP32` slices `[2, 4)` into **$2^{23} = 8,388,608$ buckets**! Each bucket step is just $2 / 8,388,608 \approx 0.000000238$.
  To find the closest bucket to `57%` across the window:
  $$
  0.57 \times 8,388,608 = 4,781,506.56 \xrightarrow{\text{round to nearest}} 4,781,507
  $$
  In 23-bit binary, `4,781,507` is `10010001111010111000011`.

Putting the three parts together:

```
Sign (1)   Window / Exponent (8)   Buckets / Mantissa (23)
   0             10000000          10010001111010111000011
```

Let's decode those bits back to decimal:

$$
(+1) \times 2^{128 - 127} \times \left(1 + \frac{4,781,507}{8,388,608}\right) = 3.140000104904175
$$

Even in `FP32`, `3.14` is not exact—it lands off by **`+0.000000105`** (`0.0000033%`), because `0.57` has an infinitely repeating expansion in base 2 (just like `1/3 = 0.333...` repeats forever in base 10).

---

### BF16 (16 bits: 1 Sign · 8 Window · 7 Buckets)

`BF16` (Brain Float 16, popularized by Google Brain and now the default training/inference format on H100/B200 GPUs) makes a ruthless, brilliant trade-off: **keep all 8 window bits from `FP32`, and chop the 23 bucket bits down to 7**.

- **Sign (1 bit):** `0`
- **Window (8 bits, bias = 127):** Identical to `FP32`! $e = 128$ (`10000000` in binary) → window `[2, 4)`.
- **Buckets (7 bits):** `BF16` slices `[2, 4)` (width `2`) into **$2^7 = 128$ buckets**, so each bucket step is $2 / 128 = 0.015625$.
  Where does `57%` (`1.14` past `2`) land?
  $$
  0.57 \times 128 = \frac{1.14}{0.015625} = 72.96 \xrightarrow{\text{round to nearest}} 73
  $$
  In 7-bit binary, `73` is `1001001`. *(Notice that simply truncating `FP32`'s first 7 mantissa bits gives `1001000` = `72`, which is `3.125`. Because the dropped bits start with `1111...`—well past halfway—round-to-nearest-even bumps it up to `73`.)*

```
Sign (1)   Window / Exponent (8)   Buckets / Mantissa (7)
   0             10000000                 1001001
```

Decoded back to decimal:

$$
(+1) \times 2^{128 - 127} \times \left(1 + \frac{73}{128}\right) = 3.140625
$$

We cut memory in **half** compared to `FP32`, kept the exact same massive dynamic range (up to $\sim 3.39 \times 10^{38}$), and `3.14` only drifted by **`+0.000625`** (`0.02%`). That is why `BF16` largely replaced `FP16` (5 exponent bits, max `65,504`) in modern LLM training: neural networks tolerate slightly noisier buckets far better than overflowing their windows.

---

### FP8 — E4M3 (8 bits: 1 Sign · 4 Window · 3 Buckets)

Once we drop to a single byte (**8 bits**), every single bit is precious. The ML community settled on two `FP8` variants:
- **`E4M3`** (4 window bits, 3 bucket bits): preferred for **weights and activations** during forward passes and inference, because 3 bucket bits preserve finer precision.
- **`E5M2`** (5 window bits, 2 bucket bits): preferred for **gradients** during training, because 5 window bits preserve wider range (matching `FP16`'s exponent range).

Let's encode `3.14` in **`FP8 E4M3`**:
- **Sign (1 bit):** `0`
- **Window (4 bits, bias = 7):** We need $e - 7 = 1$, so $e = 8$ (`1000` in binary) → window `[2, 4)`.
- **Buckets (3 bits):** Only **$2^3 = 8$ buckets** across `[2, 4)`! Each step is $2 / 8 = 0.25$.
  We can literally list every representable number in this window:

  ```
  Bucket:   0     1     2     3     4     5     6     7
  Value:  2.00  2.25  2.50  2.75  3.00  3.25  3.50  3.75
                                      ↑
                                    3.14  (distance 0.14 to 3.00, distance 0.11 to 3.25)
  ```

  `3.14` is closer to **`3.25`** (bucket `5` = `101`) than to `3.00` (bucket `4` = `100`).

```
Sign (1)   Window / Exponent (4)   Buckets / Mantissa (3)
   0               1000                     101
```

Decoded back to decimal:

$$
(+1) \times 2^{8 - 7} \times \left(1 + \frac{5}{8}\right) = 2 \times 1.625 = 3.25
$$

Rounding error jumps to **`+0.11`** (`3.5%`). Notice also a clever quirk of the Open Compute Project (OCP) `FP8 E4M3` spec: with only 4 exponent bits, reserving an entire exponent code (`1111`) for Infinity would waste a huge chunk of range. So `E4M3` drops Infinity altogether—only `S.1111.111` is `NaN`, freeing the rest of that top window so `E4M3` reaches up to **`448`** instead of stopping at `240`.

*(In **`FP8 E5M2`**, there are only $2^2 = 4$ buckets in `[2, 4)`: `2.0, 2.5, 3.0, 3.5`. There, `3.14` snaps to **`3.0`** with bits `0 10000 10`.)*

---

### NVFP4: 4-Bit FP4 (E2M1) + Microscaling

Now we reach the frontier of LLM inference on NVIDIA Blackwell GPUs: **4-bit floating point (`NVFP4`)**.

Start with the raw 4-bit element format at its core, **`FP4 (E2M1)`** (1 sign bit, 2 window bits with bias 1, 1 bucket bit). Why specifically **2 exponent bits and 1 mantissa bit**? With 1 bit spent on Sign (`±`), you only have **3 bits left**—which can ever represent $2^3 = 8$ non-negative numbers. Anchoring all three layouts to the same smallest non-zero step (`0.5`) makes the Range vs. Precision trade-off unmistakable:

| 3-Bit Split | Non-Negative Values (`±`) | Trade-Off |
| :--- | :--- | :--- |
| **`0E, 3M`** *(fixed-point, step `0.5`)* | `0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5` | Highest uniform precision, but hits a wall at **`3.5`** (`7×` its smallest step) |
| **`2E, 1M`** *(`FP4 E2M1` — sweet spot)* | `0, 0.5, 1, 1.5, 2, 3, 4, 6` | Dense `0.5` steps near zero where weights cluster, stretches to **`6.0`** (`12×` its smallest step) |
| **`3E, 0M`** *(pure powers of 2, bias `2`)* | `0, 0.5, 1, 2, 4, 8, 16, 32` | Widest range (up to **`32`**), but zero buckets inside any window—huge gaps |
{: .table .table-bordered .table-striped }

*(A quick note on `0E, 3M`: with zero exponent bits, there is no moving window and no implicit leading `1`—it is just a 3-bit fixed-point integer counting `0` through `7`, multiplied by a fixed step size of `0.5` so all three rows start at the same smallest tick `0.5` for a fair comparison.)*

**Why did NVIDIA settle on `2E, 1M` instead of `3E, 0M` or `0E, 3M` (4-bit integer `INT4`)?**
- **Why not `3E, 0M`?** With zero mantissa bits, every representable number jumps by a full `2×` (`1 → 2 → 4 → 8 → 16 → 32`). A value halfway between two ticks—say `3.0`—suffers a massive **33% relative rounding error** no matter which way you round. Worse, as we'll see right below, `NVFP4` already adds a shared block scale across every 16 elements to handle big range swings—so spending the 3rd bit on `3E, 0M` buys redundant range while throwing away the midpoint bucket in every window.
- **Why not `0E, 3M` (`INT4`)?** Neural network weights and activations follow a bell curve: most values cluster tightly near zero, with occasional large outliers. In uniform `INT4`, a single outlier in a 16-element block forces the block scale to stretch out, making the spacing coarse everywhere and crushing small near-zero weights.
- **Why `2E, 1M` wins:** Adding just **1 bucket bit** cuts worst-case relative rounding error roughly in half compared to `3E, 0M` (putting midpoints at `1.5`, `3.0`, and `6.0`), while keeping **2 window bits** packs 5 of the 8 ticks (`0, 0.5, 1, 1.5, 2`) tightly near zero and still stretches out to `6.0` to absorb outliers.

`E2M1` also drops `Infinity` and `NaN` completely so all 16 bit patterns (`±0` through `±6.0`) are usable finite numbers.

Let's place `3.14` in raw **`FP4 (E2M1)`**:
- **Sign (1 bit):** `0`
- **Window (2 bits, bias = 1):** $e - 1 = 1$, so $e = 2$ (`10` in binary) → window `[2, 4)`.
- **Buckets (1 bit):** Just **$2^1 = 2$ buckets** across `[2, 4)`: **`2.0`** (`m = 0`) and **`3.0`** (`m = 1`), with a step size of `1.0`.
  `3.14` snaps to **`3.0`** (`m = 1`).

```
Sign (1)   Window / Exponent (2)   Buckets / Mantissa (1)
   0                10                       1
```

Decoded: $(+1) \times 2^{2-1} \times (1 + 1/2) = \mathbf{3.0}$ (error `-0.14`, `4.46%`).

#### Why Raw FP4 Isn't Enough—and How NVFP4 Fixes It

For `3.14`, landing on `3.0` is surprisingly close. Now imagine trying to store **`42.5`** or **`0.002`** in raw `FP4 E2M1`:
- `42.5` clips at the maximum value **`6.0`** (an **86% error**).
- `0.002` collapses to **`0.0`** (**100% error**).

This is why **`NVFP4`** never uses raw 4-bit numbers alone. Instead, it uses **microscaling**: every small block of **16 `FP4` elements** shares a single **`FP8 (E4M3)` block scale factor**.

1. Find the largest absolute value in the 16-element block (`amax`).
2. Compute a shared block scale $\text{scale} \approx \text{amax} / 6.0$ and store it in **`FP8 E4M3`** (costing just $8 / 16 = 0.5$ extra bits per weight, for **`4.5 bits/element`** effective).
3. Divide every element in the block by that scale so the whole block fits snugly inside `[-6, +6]`, then quantize each element to 4-bit `E2M1`.
4. During matrix multiplication, the hardware multiplies the `FP4` values and applies the shared `FP8` block scale on the fly.

Watch what happens to **`42.5`** when it is the max value in an `NVFP4` block:
- Raw scale: $42.5 / 6.0 = 7.0833$ → stored in `FP8 E4M3` as **`7.0`** (`0 1001 110`).
- Scaled element: $42.5 / 7.0 = 6.071$ → stored in `FP4 E2M1` as **`6.0`** (`0 11 1`).
- Reconstructed value: $6.0 \times 7.0 = \mathbf{42.0}$ (**1.18% error** instead of clipping at `6.0`!).

---

## 3. Watching the Buckets Shrink on `3.14`

Click through the formats below to see the exact same window **`[2, 4)`** zoomed in, and watch the number of buckets collapse from **8,388,608** down to **2**:

<div class="fp-fig" data-scene="window-buckets"></div>

Here is the full side-by-side summary for **`3.14`**:

| Format | `S·E·M` | Bias | Buckets | Step | Encoded Bits | Stored | Error |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FP32** | `1 · 8 · 23` | 127 | 8,388,608 | `2.38 × 10⁻⁷` | `0 10000000 10010001111010111000011` | `3.140000105` | `+0.000003%` |
| **BF16** | `1 · 8 · 7` | 127 | 128 | `0.015625` | `0 10000000 1001001` | `3.140625` | `+0.02%` |
| **FP8 E4M3** | `1 · 4 · 3` | 7 | 8 | `0.25` | `0 1000 101` | `3.25` | `+3.50%` |
| **FP8 E5M2** | `1 · 5 · 2` | 15 | 4 | `0.5` | `0 10000 10` | `3.0` | `-4.46%` |
| **FP4 E2M1** | `1 · 2 · 1` | 1 | 2 | `1.0` | `0 10 1` | `3.0` | `-4.46%` |
{: .table .table-bordered .table-striped }

---

## 4. Why LLM Engineers Care About Every Single Bit

Seeing `3.14` degrade from `3.140000105` down to `3.25` and `3.0` raises two practical questions: *why go to all this trouble to shave bits off numbers, and how do billion-parameter models survive it?*

### Faster Inference: Fighting the Memory Wall
During LLM token generation (decode), GPUs spend most of their time **memory-bandwidth bound**—streaming every model weight from High-Bandwidth Memory (HBM) onto the chip just to predict one next token. Shrinking weights from **`FP32` (4 bytes)** to **`BF16` (2 bytes)** to **`FP8` (1 byte)** to **`NVFP4` (`4.5` bits, or `~0.56` bytes including block scales)** cuts both GPU memory footprint and HBM traffic proportionally:
- A model that barely fits across four GPUs in `BF16` can run on **one GPU** in `NVFP4`, eliminating multi-GPU communication overhead.
- Fewer bytes per weight means the GPU loads parameters faster and generates tokens faster—while Tensor Cores also deliver **2× to 4× higher peak math throughput** at lower precisions for compute-heavy prompt prefill.

### The New Frontier: Training Directly in 4-Bit
For years, the standard playbook was simple: train in high precision (`FP32` or mixed-precision `BF16` with `FP32` master weights and accumulators), then quantize down to `FP8` or `INT4`/`FP4` *after* training purely for inference.

That wall is now falling. The training community is actively pushing low-bit floating point **straight into pretraining and reinforcement learning (RL)**:
- NVIDIA demonstrated stable `NVFP4` pretraining at scale in [*Pretraining Large Language Models with NVFP4*](https://arxiv.org/abs/2509.25149) (including 12B-parameter models trained over 10 trillion tokens) by pairing 16-element `FP8` block scaling with a tensor-wide `FP32` scale, random Hadamard transforms to tame outliers, and stochastic rounding.
- Thinking Machines Lab trained **Inkling 2 Small** (a 594B-parameter Mixture-of-Experts model) end-to-end with `NVFP4` on Blackwell GPUs ([*End-to-End 4-Bit Training*](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)), keeping sensitive gradient paths in 8-bit floating point (`MXFP8`) while accelerating pretraining and RL rollouts with roughly 2% compute-efficiency overhead.

### Inside a Transformer Block: Where Precision Loss Hurts—and Where It Doesn't
Look back at our summary table for `3.14`: **not a single format—not even `FP32`—stores `3.14` exactly.** Even `BF16` is off by `0.02%` on one number, and `FP8 E4M3` misses by `3.5%`. Yet when engineers say an LLM runs in `FP8` or `NVFP4`, they do **not** shrink every calculation inside the Transformer block to 4 bits—they split the block into two kinds of work:

- **The Heavy Lifting (95%+ of memory & math) → `FP8` or `NVFP4`:**
  This covers the giant matrix multiplications—the attention projections (Query, Key, Value, Output) and the Feed-Forward / Mixture-of-Experts layers—where billions of model weights live. Shrinking these weights cuts memory traffic dramatically, and small per-weight rounding errors mostly cancel out across long dot products as long as windows don't overflow and partial sums accumulate in **`FP32`**.
- **The Delicate Plumbing (<5% of the work) → `FP32` or `BF16`:**
  Operations like **`Softmax`**, **`RMSNorm`**, and the residual skip additions are tiny in memory and compute, but fragile to coarse rounding:
  - **Attention probabilities (`Softmax`)** always sit between `0` and `1`—yet in a long prompt, one key token might get `0.80` while twenty helpful context tokens each get `0.01`. A coarse 4-bit ruler (`0`, `0.5`, `1.0`) rounds `0.80` to `1.0` and wipes every `0.01` token out to `0.0`.
  - **`RMSNorm`** acts like a volume knob, rescaling each hidden vector so its average magnitude stays near `1` (values can still be negative or occasionally spike). Because it squares numbers, sums them, and divides by a square root, sloppy low-bit math here would distort the volume for the entire layer.

In practice, you compress the giant weight tables where memory bandwidth is tight, and keep the small, sensitive math (`Softmax`, `RMSNorm`, and accumulators) in high precision.

---

## 5. Two Edge Cases Worth Knowing

Before you experiment with arbitrary numbers below, there are two reserved exponent patterns in floating-point formats that explain what happens at the extremes:

- **All-zeros window (`e = 000…0`) — Zero and Subnormals:** Because normal numbers always assume an implicit leading `1`, there would be no way to represent `0.0`—and there would be a sudden gap between `0` and the smallest normal number. So `e = 0` turns off the implicit leading `1` (`0 + m / 2^M` instead of `1 + m / 2^M`) and keeps the exponent fixed at $2^{1 - \text{bias}}$. That gives us `±0` when `m = 0`, and evenly spaced **subnormal** buckets bridging the gap down to zero (like `0.5` in `FP4 E2M1`!).
- **All-ones window (`e = 111…1`) — Infinity and NaN:** In IEEE-style formats (`FP32`, `BF16`, `FP8 E5M2`), all-ones exponent with `m = 0` means **`±Infinity`** (overflow), and `m ≠ 0` means **`NaN`** (Not a Number, e.g. `0 / 0`). As noted earlier, `FP8 E4M3` drops Infinity (keeping only `m = 111` as `NaN`), and `FP4 E2M1` drops both.

---

## 6. Try It Yourself: Interactive Float-to-Bits Converter

Type any floating-point number below—or pick one of the presets—to see its exact **Sign**, **Window**, and **Buckets** across `FP32`, `BF16`, `FP8 (E4M3 & E5M2)`, and `FP4 / NVFP4`.

You can also **click any individual bit** to flip it from `0` to `1` (or back) and watch how flipping a Sign bit, a Window bit, or a Bucket bit changes the decoded value.

<div class="fp-fig" data-scene="float-converter"></div>

### Fun Experiments to Try Above
1. **Type `0.15625`** (`5/32`): Because it is an exact sum of powers of two ($2^{-3} + 2^{-5}$), even `FP8 E4M3` nails it with **0% error**, whereas `0.1` repeats forever in binary and has a tiny error even in `FP32`.
2. **Type `500`**: Watch `FP8 E4M3` saturate at its ceiling of `448`, while `FP8 E5M2` keeps going (all the way to `57,344`)—and watch `NVFP4`'s shared `FP8` block scale rescue `500` from raw `FP4`'s ceiling of `6.0`.
3. **Type `3.14` and flip the last Bucket bit in `BF16`**: Watch the value jump by exactly one bucket step (`0.015625`), from `3.140625` down to `3.125`. Then flip the lowest Window bit and watch the entire number double or halve!

---

## References

- **Core papers:**
  - Dhiraj Kalamkar et al., [*A Study of BFLOAT16 for Deep Learning Training*](https://arxiv.org/abs/1905.12322) (2019) — empirical study of `BF16`'s 8-bit exponent range vs. `FP32` across deep learning workloads.
  - Paulius Micikevicius et al., [*FP8 Formats for Deep Learning*](https://arxiv.org/abs/2209.05433) (2022) — foundational `E4M3` and `E5M2` 8-bit floating-point formats for training and inference.
  - NVIDIA et al., [*Pretraining Large Language Models with NVFP4*](https://arxiv.org/abs/2509.25149) (2025) — 4-bit `E2M1` with 16-element `FP8 E4M3` microscaling, random Hadamard transforms, and stochastic rounding at 10T-token scale.
- **Industry write-ups:**
  - Thinking Machines Lab, [*End-to-End 4-Bit Training*](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/) — training Inkling 2 Small (594B MoE) end-to-end with `NVFP4` on Blackwell GPUs.
- **Standards & documentation:**
  - [IEEE 754 Standard for Floating-Point Arithmetic](https://standards.ieee.org/ieee/754/6210/) (`FP32` / binary32 specification).
  - [Open Compute Project (OCP) Microscaling Formats (MX) Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) (standardizing `E4M3`, `E5M2`, `E2M1`, and microscaled block formats).
  - [NVIDIA PTX ISA Documentation (FP8 & FP4 / Blackwell Tensor Cores)](https://docs.nvidia.com/cuda/parallel-thread-execution/).

<script defer src="{{ '/assets/js/floating-point-figs.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>
