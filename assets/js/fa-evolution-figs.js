/*!
 * fa-evolution-figs.js — Interactive diagrams for Part 6 (FlashAttention-1 to FlashAttention-4).
 * Zero external dependencies. Auto-mounts onto:
 *   <div class="fae-fig" data-scene="fa1-vs-fa2"></div>
 *   <div class="fae-fig" data-scene="hopper-vs-blackwell"></div>
 * Syncs with Chirpy light/dark theme.
 */
(function () {
  'use strict';

  /* =========================================================================
   * 1. Scoped Styles
   * ========================================================================= */
  const STYLE_ID = 'fae-fig-styles';
  if (!document.getElementById(STYLE_ID)) {
    const style = document.createElement('style');
    style.id = STYLE_ID;
    style.textContent = `
      .fae-fig {
        margin: 1.5rem 0 1.85rem;
        border: 1px solid var(--main-border-color, #2a3446);
        border-radius: 0.85rem;
        overflow: hidden;
        background: var(--card-bg, #121824);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.14);
        font-family: 'Inter', 'Source Sans Pro', system-ui, -apple-system, sans-serif;
        color: var(--text-color, #cbd5e1);
      }
      .fae-fig * { box-sizing: border-box; }
      .fae-head {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem 0.75rem;
        padding: 0.7rem 1rem;
        border-bottom: 1px solid var(--main-border-color, #2a3446);
        background: rgba(127, 142, 166, 0.08);
      }
      .fae-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: var(--heading-color, inherit);
        letter-spacing: -0.01em;
      }
      .fae-controls {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
      }
      .fae-btn {
        appearance: none;
        border: 1px solid var(--main-border-color, #334361);
        background: var(--main-bg, #0d121c);
        color: var(--text-color, #cbd5e1);
        font-size: 0.74rem;
        font-weight: 700;
        padding: 0.28rem 0.68rem;
        border-radius: 999px;
        cursor: pointer;
        line-height: 1.25;
        transition: border-color 0.15s, background 0.15s, color 0.15s;
      }
      .fae-btn:hover { border-color: #0ea5e9; }
      .fae-btn.active {
        background: rgba(14, 165, 233, 0.16);
        border-color: #0284c7;
        color: #0369a1;
      }
      .fae-btn.warn.active {
        background: rgba(234, 88, 12, 0.16);
        border-color: #ea580c;
        color: #c2410c;
      }
      .fae-btn.good.active {
        background: rgba(16, 185, 129, 0.16);
        border-color: #059669;
        color: #047857;
      }
      .fae-fig[data-theme="dark"] .fae-btn.active {
        color: #38bdf8;
        border-color: #38bdf8;
      }
      .fae-fig[data-theme="dark"] .fae-btn.warn.active {
        color: #fb923c;
        border-color: #f97316;
      }
      .fae-fig[data-theme="dark"] .fae-btn.good.active {
        color: #34d399;
        border-color: #10b981;
      }
      .fae-body {
        padding: 0.9rem 1rem 1rem;
      }
      .fae-canvas-wrap {
        width: 100%;
        height: 280px;
        position: relative;
      }
      .fae-fig[data-scene="hopper-vs-blackwell"] .fae-canvas-wrap {
        height: 310px;
      }
      .fae-canvas-wrap canvas {
        width: 100%;
        height: 100%;
        display: block;
      }
      .fae-caption {
        margin-top: 0.65rem;
        padding: 0.6rem 0.8rem;
        border-radius: 0.55rem;
        border: 1px solid var(--main-border-color, #2a3446);
        background: var(--main-bg, #0d121c);
        font-size: 0.8rem;
        line-height: 1.48;
      }
      .fae-caption strong {
        color: var(--heading-color, inherit);
      }
    `;
    document.head.appendChild(style);
  }

  /* =========================================================================
   * 2. Theme Sync
   * ========================================================================= */
  function detectTheme() {
    const mode = document.documentElement.getAttribute('data-mode');
    if (mode === 'dark' || mode === 'light') return mode;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
      ? 'dark'
      : 'light';
  }

  const themedRoots = new Set();
  const redrawCallbacks = new Set();
  function syncThemes() {
    const theme = detectTheme();
    themedRoots.forEach((el) => el.setAttribute('data-theme', theme));
    redrawCallbacks.forEach((cb) => cb());
  }
  const obs = new MutationObserver(syncThemes);
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-mode'] });
  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    if (mq.addEventListener) mq.addEventListener('change', syncThemes);
  }

  function palette() {
    const dark = detectTheme() === 'dark';
    return {
      dark,
      fg: dark ? '#e2e8f0' : '#0f172a',
      muted: dark ? '#94a3b8' : '#64748b',
      border: dark ? '#334155' : '#cbd5e1',
      panel: dark ? '#162032' : '#f8fafc',
      cyan: dark ? '#38bdf8' : '#0284c7',
      cyanBg: dark ? 'rgba(56, 189, 248, 0.16)' : 'rgba(2, 132, 199, 0.12)',
      amber: dark ? '#fbbf24' : '#d97706',
      amberBg: dark ? 'rgba(251, 191, 36, 0.18)' : 'rgba(217, 119, 6, 0.14)',
      emerald: dark ? '#34d399' : '#059669',
      emeraldBg: dark ? 'rgba(52, 211, 153, 0.16)' : 'rgba(5, 150, 105, 0.13)',
      rose: dark ? '#fb7185' : '#e11d48',
      roseBg: dark ? 'rgba(251, 113, 133, 0.17)' : 'rgba(225, 29, 72, 0.12)',
      purple: dark ? '#c084fc' : '#7c3aed',
      purpleBg: dark ? 'rgba(192, 132, 252, 0.17)' : 'rgba(124, 58, 237, 0.12)',
    };
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  function drawBox(ctx, x, y, w, h, fill, stroke, label, sublabel, textColor) {
    roundRect(ctx, x, y, w, h, 7);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.fillStyle = textColor;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    if (sublabel) {
      ctx.font = '700 11px Inter, system-ui, sans-serif';
      ctx.fillText(label, x + w / 2, y + h / 2 - 7);
      ctx.font = '600 9.5px ui-monospace, Menlo, monospace';
      ctx.fillText(sublabel, x + w / 2, y + h / 2 + 8);
    } else {
      ctx.font = '700 11px Inter, system-ui, sans-serif';
      ctx.fillText(label, x + w / 2, y + h / 2);
    }
  }

  function drawArrow(ctx, x1, y1, x2, y2, color) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    const angle = Math.atan2(y2 - y1, x2 - x1);
    const len = 6.5;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - len * Math.cos(angle - Math.PI / 6), y2 - len * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(x2 - len * Math.cos(angle + Math.PI / 6), y2 - len * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
  }

  /* =========================================================================
   * 3. Scene 1: FA1 (Split-K) vs FA2 (Split-Q) Warp Partitioning
   * ========================================================================= */
  function mountFa1VsFa2(root) {
    let mode = 'fa1';

    root.innerHTML = `
      <div class="fae-head">
        <div class="fae-title">Inside One Thread Block (4 Warps): Split-K vs. Split-Q</div>
        <div class="fae-controls">
          <button class="fae-btn warn active" data-mode="fa1">FA1: Split-K (SRAM Reduce)</button>
          <button class="fae-btn good" data-mode="fa2">FA2: Split-Q (Zero Sync)</button>
        </div>
      </div>
      <div class="fae-body">
        <div class="fae-canvas-wrap"><canvas></canvas></div>
        <div class="fae-caption" data-role="caption"></div>
      </div>
    `;

    const canvas = root.querySelector('canvas');
    const captionEl = root.querySelector('[data-role="caption"]');
    const btns = root.querySelectorAll('.fae-btn');

    function render() {
      const rect = canvas.parentElement.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(320, Math.floor(rect.width));
      const H = Math.max(250, Math.floor(rect.height));
      canvas.width = W * dpr;
      canvas.height = H * dpr;
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);

      const p = palette();
      const padX = 18;
      const topY = 26;
      const rowH = 44;
      const gapY = 12;

      // Column x-coordinates scaled to width
      const col1X = padX;
      const col1W = Math.min(115, W * 0.19);
      const col2X = col1X + col1W + Math.max(22, W * 0.05);
      const col2W = Math.min(135, W * 0.22);
      const col3X = col2X + col2W + Math.max(26, W * 0.06);
      const col3W = Math.min(150, W * 0.23);
      const col4X = col3X + col3W + Math.max(24, W * 0.05);
      const col4W = Math.max(85, W - col4X - padX);

      // Headers
      ctx.font = '700 10.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = p.muted;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('INPUT SLICES', col1X + col1W / 2, 12);
      ctx.fillText('4 WARPS (SM)', col2X + col2W / 2, 12);
      ctx.fillText(mode === 'fa1' ? 'PARTIAL SUMS' : 'INDEPENDENT ROWS', col3X + col3W / 2, 12);
      ctx.fillText('FINAL OUTPUT O', col4X + col4W / 2, 12);

      const totalBlockH = 4 * rowH + 3 * gapY;

      if (mode === 'fa1') {
        // Shared Q badge on far left? We show Q(all) + K_w, V_w per warp
        for (let i = 0; i < 4; i++) {
          const y = topY + i * (rowH + gapY);
          const cy = y + rowH / 2;

          drawBox(ctx, col1X, y, col1W, rowH, p.amberBg, p.amber, `Q + K${i}, V${i}`, `slice ${i} of K,V`, p.amber);
          drawArrow(ctx, col1X + col1W + 2, cy, col2X - 3, cy, p.muted);
          drawBox(ctx, col2X, y, col2W, rowH, p.cyanBg, p.cyan, `Warp ${i}`, `partial O_${i}`, p.cyan);
          drawArrow(ctx, col2X + col2W + 2, cy, col3X - 3, topY + totalBlockH / 2, p.rose);
        }

        // Giant red Shared Memory Sync + Reduce block in col 3
        drawBox(
          ctx,
          col3X,
          topY + 18,
          col3W,
          totalBlockH - 36,
          p.roseBg,
          p.rose,
          'SMEM Reduce',
          'write + sync + sum',
          p.rose
        );
        drawArrow(ctx, col3X + col3W + 3, topY + totalBlockH / 2, col4X - 3, topY + totalBlockH / 2, p.rose);
        drawBox(ctx, col4X, topY + 34, col4W, totalBlockH - 68, p.panel, p.border, 'Output O', 'after barrier', p.fg);

        captionEl.innerHTML =
          '<strong>FlashAttention-1 (Split-K):</strong> All 4 warps share <code>Q</code> and split <code>K, V</code>. Because each warp only computes a <em>partial</em> sum of the same output rows, all warps must write intermediates to Shared Memory, hit a barrier, and reduce—burning SRAM bandwidth. Across the GPU, FA1 also launched only <code>Batch × Heads</code> thread blocks.';
      } else {
        for (let i = 0; i < 4; i++) {
          const y = topY + i * (rowH + gapY);
          const cy = y + rowH / 2;

          drawBox(ctx, col1X, y, col1W, rowH, p.emeraldBg, p.emerald, `Q${i} + K, V`, `slice ${i} of Q`, p.emerald);
          drawArrow(ctx, col1X + col1W + 2, cy, col2X - 3, cy, p.muted);
          drawBox(ctx, col2X, y, col2W, rowH, p.cyanBg, p.cyan, `Warp ${i}`, `owns rows O_${i}`, p.cyan);
          drawArrow(ctx, col2X + col2W + 2, cy, col3X - 3, cy, p.emerald);
          drawBox(ctx, col3X, y, col3W, rowH, p.emeraldBg, p.emerald, `Registers Only`, `no SMEM traffic`, p.emerald);
          drawArrow(ctx, col3X + col3W + 2, cy, col4X - 3, cy, p.emerald);
          drawBox(ctx, col4X, y, col4W, rowH, p.panel, p.emerald, `O_${i}`, `direct write`, p.fg);
        }

        captionEl.innerHTML =
          '<strong>FlashAttention-2 (Split-Q):</strong> Each warp owns its own disjoint rows of <code>Q</code> and reads shared <code>K, V</code>. Every warp accumulates its own finished slice of <code>O</code> directly in registers with <strong>zero Shared Memory reduction and zero inter-warp sync</strong>. Across the GPU, FA2 launches <code>Batch × Heads × Q_tiles</code> thread blocks to saturate every SM.';
      }
    }

    btns.forEach((btn) => {
      btn.addEventListener('click', () => {
        mode = btn.dataset.mode;
        btns.forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
        render();
      });
    });

    redrawCallbacks.add(render);
    window.addEventListener('resize', render);
    render();
  }

  /* =========================================================================
   * 4. Scene 2: Hopper Ping-Pong (FA3) vs Blackwell Asymmetric Scaling (FA4)
   * ========================================================================= */
  function mountHopperVsBlackwell(root) {
    let mode = 'h100_fa3';

    root.innerHTML = `
      <div class="fae-head">
        <div class="fae-title">Pipeline Timeline: Why Blackwell Broke Hopper's Ping-Pong Dance</div>
        <div class="fae-controls">
          <button class="fae-btn active" data-mode="h100_fa3">1. H100 (FA3 Ping-Pong)</button>
          <button class="fae-btn warn" data-mode="b200_naive">2. B200 (Naive: SFU Spill!)</button>
          <button class="fae-btn good" data-mode="b200_fa4">3. B200 (FA4: TMEM + FMA)</button>
        </div>
      </div>
      <div class="fae-body">
        <div class="fae-canvas-wrap"><canvas></canvas></div>
        <div class="fae-caption" data-role="caption"></div>
      </div>
    `;

    const canvas = root.querySelector('canvas');
    const captionEl = root.querySelector('[data-role="caption"]');
    const btns = root.querySelectorAll('.fae-btn');

    function render() {
      const rect = canvas.parentElement.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(320, Math.floor(rect.width));
      const H = Math.max(280, Math.floor(rect.height));
      canvas.width = W * dpr;
      canvas.height = H * dpr;
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);

      const p = palette();
      const labelW = Math.min(130, W * 0.27);
      const trackX = labelW + 12;
      const trackW = W - trackX - 18;
      const rowH = 42;
      const gapY = 14;
      const topY = 34;

      // Time axis header
      ctx.font = '700 10.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = p.muted;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText('EXECUTION TIME →', trackX, 14);

      const lanes =
        mode === 'h100_fa3'
          ? ['Producer (TMA)', 'Consumer WG 1', 'Consumer WG 2', 'Tensor Cores']
          : mode === 'b200_naive'
          ? ['Producer (TMA)', 'Softmax (SFU)', 'Tensor Cores', 'Net Result']
          : ['Producer (TMA)', 'tcgen05 → TMEM', 'Softmax (SFU+FMA)', 'Tensor Cores'];

      lanes.forEach((name, idx) => {
        const y = topY + idx * (rowH + gapY);
        ctx.fillStyle = p.panel;
        roundRect(ctx, trackX, y, trackW, rowH, 6);
        ctx.fill();
        ctx.strokeStyle = p.border;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = p.fg;
        ctx.font = '700 11px Inter, system-ui, sans-serif';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(name, labelW, y + rowH / 2);
      });

      function bar(laneIdx, startFrac, widthFrac, fill, stroke, text, sub, txtCol) {
        const y = topY + laneIdx * (rowH + gapY) + 4;
        const x = trackX + startFrac * trackW;
        const w = Math.max(24, widthFrac * trackW);
        drawBox(ctx, x, y, w, rowH - 8, fill, stroke, text, sub, txtCol);
      }

      if (mode === 'h100_fa3') {
        // Producer TMA
        bar(0, 0.01, 0.22, p.purpleBg, p.purple, 'TMA Load K0,V0', 'async HBM→SMEM', p.purple);
        bar(0, 0.34, 0.22, p.purpleBg, p.purple, 'TMA Load K1,V1', 'async HBM→SMEM', p.purple);
        bar(0, 0.67, 0.22, p.purpleBg, p.purple, 'TMA Load K2,V2', 'async HBM→SMEM', p.purple);

        // WG 1: GEMM then Softmax then GEMM
        bar(1, 0.02, 0.31, p.cyanBg, p.cyan, 'WGMMA (GEMM)', 'QK^T / PV', p.cyan);
        bar(1, 0.35, 0.28, p.amberBg, p.amber, 'Softmax (SFU)', 'hidden!', p.amber);
        bar(1, 0.66, 0.31, p.cyanBg, p.cyan, 'WGMMA (GEMM)', 'next tile', p.cyan);

        // WG 2: Softmax then GEMM then Softmax
        bar(2, 0.04, 0.28, p.amberBg, p.amber, 'Softmax (SFU)', 'hidden!', p.amber);
        bar(2, 0.34, 0.31, p.cyanBg, p.cyan, 'WGMMA (GEMM)', 'QK^T / PV', p.cyan);
        bar(2, 0.67, 0.28, p.amberBg, p.amber, 'Softmax (SFU)', 'hidden!', p.amber);

        // Tensor Core utilization lane: continuously full!
        bar(3, 0.02, 0.95, p.emeraldBg, p.emerald, 'H100 Tensor Cores (989 TFLOP/s) — Continuously Saturated', 'Softmax hides inside the GEMM shadow', p.emerald);

        captionEl.innerHTML =
          '<strong>Hopper H100 (FA3 Ping-Pong):</strong> Producer warps stream tiles via <code>TMA</code> while two consumer warp groups alternate—when WG 1 runs <code>Softmax</code> on the SFUs, WG 2 owns the Tensor Cores via <code>wgmma</code>. Because H100 GEMMs take longer than Softmax, Softmax hides cleanly underneath.';
      } else if (mode === 'b200_naive') {
        // Producer TMA
        bar(0, 0.01, 0.16, p.purpleBg, p.purple, 'TMA K0,V0', 'async', p.purple);
        bar(0, 0.45, 0.16, p.purpleBg, p.purple, 'TMA K1,V1', 'async', p.purple);

        // Softmax stays the EXACT SAME width (0.28)!
        bar(1, 0.16, 0.28, p.amberBg, p.amber, 'Softmax (SFU exp2)', 'UNCHANGED duration!', p.amber);
        bar(1, 0.60, 0.28, p.amberBg, p.amber, 'Softmax (SFU exp2)', 'spills outside GEMM!', p.amber);

        // Tensor Cores got 2.3x faster -> GEMM bars shrink from 0.31 down to ~0.14!
        bar(2, 0.02, 0.14, p.cyanBg, p.cyan, 'GEMM', '2.3× faster', p.cyan);
        bar(2, 0.17, 0.27, p.roseBg, p.rose, 'IDLE STALL', 'waiting on SFU!', p.rose);
        bar(2, 0.45, 0.14, p.cyanBg, p.cyan, 'GEMM', '2.3× faster', p.cyan);
        bar(2, 0.60, 0.27, p.roseBg, p.rose, 'IDLE STALL', 'waiting on SFU!', p.rose);

        // Net result
        bar(3, 0.02, 0.86, p.roseBg, p.rose, 'Asymmetric Scaling Bottleneck on B200 (2,250 TFLOP/s)', 'Tensor Cores 2.3× faster, but SFUs stayed flat → Softmax dominates', p.rose);

        captionEl.innerHTML =
          '<strong>Blackwell B200 (Without FA4):</strong> B200 BF16 Tensor Cores jump <strong>2.3×</strong> (<code>989 → 2,250 TFLOP/s</code>), shrinking each GEMM bar—but SFU throughput stayed nearly flat. Softmax now <strong>spills out</strong> past the Tensor Core shadow, leaving the fastest Tensor Cores on earth sitting idle.';
      } else {
        // FA4: Producer TMA + single-thread tcgen05 into TMEM + FMA exp2 offload!
        bar(0, 0.01, 0.15, p.purpleBg, p.purple, 'TMA Load', 'HBM→SMEM', p.purple);
        bar(0, 0.18, 0.15, p.purpleBg, p.purple, 'TMA Load', 'HBM→SMEM', p.purple);
        bar(0, 0.35, 0.15, p.purpleBg, p.purple, 'TMA Load', 'HBM→SMEM', p.purple);
        bar(0, 0.52, 0.15, p.purpleBg, p.purple, 'TMA Load', 'HBM→SMEM', p.purple);

        // tcgen05 -> TMEM (128x512 = 256 KB)
        bar(1, 0.02, 0.15, p.cyanBg, p.cyan, 'tcgen05', '→ TMEM', p.cyan);
        bar(1, 0.19, 0.15, p.cyanBg, p.cyan, 'tcgen05', '→ TMEM', p.cyan);
        bar(1, 0.36, 0.15, p.cyanBg, p.cyan, 'tcgen05', '→ TMEM', p.cyan);
        bar(1, 0.53, 0.15, p.cyanBg, p.cyan, 'tcgen05', '→ TMEM', p.cyan);

        // Softmax shrunk via FMA polynomial exp2 offload + conditional rescaling!
        bar(2, 0.18, 0.15, p.emeraldBg, p.emerald, 'SFU + FMA', 'poly exp2', p.emerald);
        bar(2, 0.35, 0.15, p.emeraldBg, p.emerald, 'SFU + FMA', 'poly exp2', p.emerald);
        bar(2, 0.52, 0.15, p.emeraldBg, p.emerald, 'SFU + FMA', 'poly exp2', p.emerald);

        // Tensor Core utilization restored + much shorter total runtime!
        bar(3, 0.02, 0.66, p.emeraldBg, p.emerald, 'B200 Tensor Cores Re-Saturated — Finishes Much Faster!', '256 KB TMEM frees registers + FMA cores share exp2 load', p.emerald);

        captionEl.innerHTML =
          '<strong>Blackwell B200 (FlashAttention-4):</strong> Single-thread <code>tcgen05.mma</code> writes accumulators straight into <strong>256 KB TMEM</strong> (<code>128 × 512</code>), relieving the 255-register-per-thread wall. Meanwhile, FA4 offloads part of <code>exp2</code> onto abundant <strong>CUDA/FMA cores</strong> via polynomial approximation + skips unnecessary rescaling—shrinking Softmax back under the Tensor Core shadow.';
      }
    }

    btns.forEach((btn) => {
      btn.addEventListener('click', () => {
        mode = btn.dataset.mode;
        btns.forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
        render();
      });
    });

    redrawCallbacks.add(render);
    window.addEventListener('resize', render);
    render();
  }

  /* =========================================================================
   * 5. Auto-Mount
   * ========================================================================= */
  function init() {
    document.querySelectorAll('.fae-fig').forEach((root) => {
      if (root.dataset.mounted === '1') return;
      root.dataset.mounted = '1';
      themedRoots.add(root);
      root.setAttribute('data-theme', detectTheme());
      if (root.dataset.scene === 'fa1-vs-fa2') {
        mountFa1VsFa2(root);
      } else if (root.dataset.scene === 'hopper-vs-blackwell') {
        mountHopperVsBlackwell(root);
      }
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
