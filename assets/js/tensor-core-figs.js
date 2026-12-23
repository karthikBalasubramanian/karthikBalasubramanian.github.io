/*!
 * tensor-core-figs.js — Interactive inline animations for Part 4 (Tensor Cores).
 * Zero external dependencies. Auto-mounts onto <div class="tc-fig" data-scene="..."></div>.
 * Syncs with Chirpy's light/dark theme toggle and pauses off-screen canvases.
 */
(function () {
  'use strict';

  /* =========================================================================
   * 1. Scoped Styles
   * ========================================================================= */
  const STYLE_ID = 'tc-fig-styles';
  if (!document.getElementById(STYLE_ID)) {
    const style = document.createElement('style');
    style.id = STYLE_ID;
    style.textContent = `
      .tc-fig {
        margin: 1.5rem 0 1.85rem;
        border: 1px solid var(--main-border-color, #2a3446);
        border-radius: 0.85rem;
        overflow: hidden;
        background: var(--card-bg, #121824);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.14);
        font-family: 'Inter', 'Source Sans Pro', system-ui, -apple-system, sans-serif;
      }
      .tc-fig-head {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem 0.75rem;
        padding: 0.65rem 0.95rem;
        border-bottom: 1px solid var(--main-border-color, #2a3446);
        background: rgba(127, 142, 166, 0.08);
      }
      .tc-fig-title {
        font-size: 0.84rem;
        font-weight: 700;
        color: var(--heading-color, inherit);
        letter-spacing: -0.01em;
      }
      .tc-fig-controls {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.35rem;
      }
      .tc-fig-btn {
        appearance: none;
        border: 1px solid var(--main-border-color, #334361);
        background: var(--main-bg, #0d121c);
        color: var(--text-color, #cbd5e1);
        font-size: 0.73rem;
        font-weight: 700;
        padding: 0.26rem 0.66rem;
        border-radius: 999px;
        cursor: pointer;
        line-height: 1.25;
        transition: border-color 0.15s, background 0.15s, color 0.15s;
      }
      .tc-fig-btn:hover { border-color: #22d3ee; }
      .tc-fig-btn.active {
        background: rgba(14, 165, 233, 0.16);
        border-color: #0284c7;
        color: #0369a1;
      }
      .tc-fig-btn.warn.active {
        background: rgba(234, 88, 12, 0.15);
        border-color: #ea580c;
        color: #c2410c;
      }
      .tc-fig-btn.good.active {
        background: rgba(16, 185, 129, 0.16);
        border-color: #059669;
        color: #047857;
      }
      .tc-fig[data-theme="dark"] .tc-fig-btn.active {
        color: #38bdf8;
        border-color: #38bdf8;
      }
      .tc-fig[data-theme="dark"] .tc-fig-btn.warn.active {
        color: #fb923c;
        border-color: #f97316;
      }
      .tc-fig[data-theme="dark"] .tc-fig-btn.good.active {
        color: #34d399;
        border-color: #10b981;
      }
      .tc-fig-canvas-wrap {
        position: relative;
        width: 100%;
        height: 360px;
      }
      .tc-fig[data-scene="sm-quadrants"] .tc-fig-canvas-wrap {
        height: 375px;
      }
      .tc-fig[data-scene="xor-swizzle"] .tc-fig-canvas-wrap {
        height: 390px;
      }
      .tc-fig-canvas-wrap canvas {
        display: block;
        width: 100%;
        height: 100%;
      }
      .tc-fig-foot {
        padding: 0.58rem 0.95rem;
        border-top: 1px solid var(--main-border-color, #2a3446);
        font-size: 0.78rem;
        line-height: 1.48;
        color: var(--text-muted-color, #94a3b8);
        background: rgba(127, 142, 166, 0.04);
      }
      .tc-fig-foot strong {
        color: var(--heading-color, inherit);
      }
      @media (max-width: 640px) {
        .tc-fig-canvas-wrap { height: 320px; }
        .tc-fig[data-scene="xor-swizzle"] .tc-fig-canvas-wrap { height: 350px; }
      }
    `;
    document.head.appendChild(style);
  }

  /* =========================================================================
   * 2. Theme & Drawing Helpers
   * ========================================================================= */
  function isDarkTheme() {
    const attr = document.documentElement.getAttribute('data-mode');
    if (attr === 'dark') return true;
    if (attr === 'light') return false;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  }

  function palette(dark) {
    if (dark) {
      return {
        bg: '#0f1623',
        panel: '#151e2e',
        panelBorder: '#263449',
        text: '#e2e8f0',
        muted: '#94a3b8',
        subtle: '#1e293b',
        cyan: '#38bdf8',
        cyanSoft: 'rgba(56, 189, 248, 0.2)',
        amber: '#f59e0b',
        amberSoft: 'rgba(245, 158, 11, 0.22)',
        emerald: '#34d399',
        emeraldSoft: 'rgba(52, 211, 153, 0.2)',
        rose: '#fb7185',
        roseSoft: 'rgba(251, 113, 133, 0.22)',
        violet: '#a78bfa',
        violetSoft: 'rgba(167, 139, 250, 0.22)',
        grid: '#243247'
      };
    }
    return {
      bg: '#f8fafc',
      panel: '#ffffff',
      panelBorder: '#cbd5e1',
      text: '#0f172a',
      muted: '#475569',
      subtle: '#e2e8f0',
      cyan: '#0284c7',
      cyanSoft: 'rgba(2, 132, 199, 0.14)',
      amber: '#d97706',
      amberSoft: 'rgba(217, 119, 6, 0.16)',
      emerald: '#059669',
      emeraldSoft: 'rgba(5, 150, 105, 0.15)',
      rose: '#e11d48',
      roseSoft: 'rgba(225, 29, 72, 0.15)',
      violet: '#7c3aed',
      violetSoft: 'rgba(124, 58, 237, 0.15)',
      grid: '#cbd5e1'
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

  function setupCanvas(wrap) {
    const canvas = document.createElement('canvas');
    wrap.appendChild(canvas);
    const ctx = canvas.getContext('2d');
    const state = { w: 720, h: 360, dpr: window.devicePixelRatio || 1 };

    function resize() {
      const rect = wrap.getBoundingClientRect();
      state.w = Math.max(320, Math.round(rect.width));
      state.h = Math.max(260, Math.round(rect.height));
      state.dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(state.w * state.dpr);
      canvas.height = Math.round(state.h * state.dpr);
      ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
    }

    resize();
    if (window.ResizeObserver) {
      new ResizeObserver(resize).observe(wrap);
    } else {
      window.addEventListener('resize', resize);
    }
    return { canvas, ctx, state };
  }

  function createShell(root, titleText, controlsSpec, initialFoot) {
    root.innerHTML = '';
    root.setAttribute('data-theme', isDarkTheme() ? 'dark' : 'light');

    const head = document.createElement('div');
    head.className = 'tc-fig-head';
    const title = document.createElement('div');
    title.className = 'tc-fig-title';
    title.textContent = titleText;
    const ctrlWrap = document.createElement('div');
    ctrlWrap.className = 'tc-fig-controls';

    const buttons = {};
    controlsSpec.forEach((spec) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'tc-fig-btn' + (spec.cls ? ' ' + spec.cls : '') + (spec.active ? ' active' : '');
      btn.textContent = spec.label;
      ctrlWrap.appendChild(btn);
      buttons[spec.id] = btn;
    });

    head.appendChild(title);
    head.appendChild(ctrlWrap);

    const wrap = document.createElement('div');
    wrap.className = 'tc-fig-canvas-wrap';

    const foot = document.createElement('div');
    foot.className = 'tc-fig-foot';
    foot.innerHTML = initialFoot;

    root.appendChild(head);
    root.appendChild(wrap);
    root.appendChild(foot);

    return { wrap, foot, buttons };
  }

  /* =========================================================================
   * Scene 1: CUDA Core (FFMA) vs. Tensor Core (mma.sync m16n8k8)
   * ========================================================================= */
  function mountCudaVsTc(root) {
    const { wrap, foot, buttons } = createShell(
      root,
      '1 Warp Instruction: Scalar FFMA (32 ops) vs. Tensor Core mma.sync (1,024 ops)',
      [
        { id: 'play', label: 'Pause', active: true },
        { id: 'reuse', label: 'Show A[3][0] Reuse' }
      ],
      '<strong>Watch the counter:</strong> While a CUDA warp grinds through 32 scalar multiply-adds per instruction, one warp-wide <code>mma.sync m16n8k8</code> fires <strong>1,024 multiply-adds</strong> in unison.'
    );
    const { ctx, state } = setupCanvas(wrap);

    let playing = true;
    let showReuse = false;
    let t = 0;

    buttons.play.addEventListener('click', () => {
      playing = !playing;
      buttons.play.textContent = playing ? 'Pause' : 'Play';
      buttons.play.classList.toggle('active', playing);
    });

    buttons.reuse.addEventListener('click', () => {
      showReuse = !showReuse;
      buttons.reuse.classList.toggle('active', showReuse);
      foot.innerHTML = showReuse
        ? '<strong>Why reuse saves ~20× energy:</strong> Highlighted cell <code>A[3][0]</code> is loaded once and multiplied against all <strong>8 columns of B</strong> (row 3 of C), while <code>B[0][0]</code> meets all <strong>16 rows of A</strong>.'
        : '<strong>Watch the counter:</strong> While a CUDA warp grinds through 32 scalar multiply-adds per instruction, one warp-wide <code>mma.sync m16n8k8</code> fires <strong>1,024 multiply-adds</strong> in unison.';
    });

    function draw(dt) {
      if (playing) t += dt;
      const p = palette(isDarkTheme());
      const { w, h } = state;

      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      const pad = 16;
      const gap = 14;
      const panelW = (w - pad * 2 - gap) / 2;
      const panelH = h - pad * 2;

      // --- Left Panel: CUDA Core FFMA ---
      const lx = pad;
      const ly = pad;
      roundRect(ctx, lx, ly, panelW, panelH, 10);
      ctx.fillStyle = p.panel;
      ctx.fill();
      ctx.strokeStyle = p.panelBorder;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = p.amber;
      ctx.font = '700 12px system-ui, sans-serif';
      ctx.fillText('CUDA CORES · FFMA (SCALAR)', lx + 14, ly + 22);

      const cudaStep = Math.floor(t * 2.2) % 32;
      const cudaOps = (cudaStep + 1) * 32;

      ctx.fillStyle = p.muted;
      ctx.font = '600 11px system-ui, sans-serif';
      ctx.fillText('1 multiply-add per lane · 32 per instruction', lx + 14, ly + 40);

      // Draw 32 lanes (4 rows x 8 cols) ticking one step at a time
      const laneAreaY = ly + 56;
      const laneCols = 8;
      const laneRows = 4;
      const cellW = Math.min(28, (panelW - 44) / laneCols);
      const cellH = Math.min(26, (panelH - 135) / laneRows);
      const gridW = laneCols * cellW;
      const startX = lx + (panelW - gridW) / 2;

      const activeLane = Math.floor(t * 6) % 32;
      for (let i = 0; i < 32; i++) {
        const r = Math.floor(i / laneCols);
        const c = i % laneCols;
        const x = startX + c * cellW;
        const y = laneAreaY + r * cellH;
        const isLit = i <= activeLane;

        roundRect(ctx, x + 2, y + 2, cellW - 4, cellH - 4, 4);
        ctx.fillStyle = i === activeLane ? p.amber : isLit ? p.amberSoft : p.subtle;
        ctx.fill();
        ctx.strokeStyle = i === activeLane ? p.amber : p.panelBorder;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = i === activeLane ? '#ffffff' : p.muted;
        ctx.font = '600 9px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.fillText('L' + i, x + cellW / 2, y + cellH / 2 + 3);
      }
      ctx.textAlign = 'left';

      // Progress bar for CUDA to reach 1,024 ops (needs 32 instructions!)
      const barY = ly + panelH - 58;
      const barW = panelW - 28;
      ctx.fillStyle = p.text;
      ctx.font = '700 12px ui-monospace, monospace';
      ctx.fillText('Instruction #' + (cudaStep + 1) + ' of 32  →  ' + cudaOps + ' / 1,024 ops', lx + 14, barY - 8);

      roundRect(ctx, lx + 14, barY, barW, 12, 6);
      ctx.fillStyle = p.subtle;
      ctx.fill();
      roundRect(ctx, lx + 14, barY, Math.max(8, barW * ((cudaStep + 1) / 32)), 12, 6);
      ctx.fillStyle = p.amber;
      ctx.fill();

      ctx.fillStyle = p.muted;
      ctx.font = '500 11px system-ui, sans-serif';
      ctx.fillText('Needs 32 warp instructions to match 1 Tensor Core op', lx + 14, barY + 30);

      // --- Right Panel: Tensor Core mma.sync ---
      const rx = pad + panelW + gap;
      const ry = pad;
      roundRect(ctx, rx, ry, panelW, panelH, 10);
      ctx.fillStyle = p.panel;
      ctx.fill();
      ctx.strokeStyle = p.cyan;
      ctx.lineWidth = 1.25;
      ctx.stroke();

      ctx.fillStyle = p.cyan;
      ctx.font = '700 12px system-ui, sans-serif';
      ctx.fillText('TENSOR CORE · mma.sync m16n8k8', rx + 14, ry + 22);

      ctx.fillStyle = p.muted;
      ctx.font = '600 11px system-ui, sans-serif';
      ctx.fillText('Whole warp in unison · 16×8 × 8×8 → 16×8', rx + 14, ry + 40);

      // Draw A (16x8), B (8x8), C (16x8) compact grids
      const pulse = 0.5 + 0.5 * Math.sin(t * 3.2);
      const cell = Math.max(5.5, Math.min(8.5, (panelW - 76) / 26));
      const aW = 8 * cell;
      const aH = 16 * cell;
      const bW = 8 * cell;
      const bH = 8 * cell;
      const cW = 8 * cell;
      const cH = 16 * cell;

      const totalMiniW = aW + 20 + bW + 22 + cW;
      const mx = rx + (panelW - totalMiniW) / 2;
      const my = ry + 64;

      // Matrix A (16x8)
      ctx.fillStyle = p.muted;
      ctx.font = '700 10px ui-monospace, monospace';
      ctx.fillText('A (16×8)', mx, my - 6);
      for (let r = 0; r < 16; r++) {
        for (let c = 0; c < 8; c++) {
          const isFocus = showReuse && r === 3 && c === 0;
          ctx.fillStyle = isFocus
            ? p.amber
            : showReuse
              ? p.subtle
              : 'rgba(56, 189, 248, ' + (0.28 + 0.35 * pulse) + ')';
          ctx.fillRect(mx + c * cell, my + r * cell, cell - 1, cell - 1);
        }
      }

      // × symbol
      ctx.fillStyle = p.muted;
      ctx.font = '700 14px system-ui, sans-serif';
      ctx.fillText('×', mx + aW + 5, my + aH / 2 + 4);

      // Matrix B (8x8)
      const bx = mx + aW + 20;
      const by = my + (aH - bH) / 2;
      ctx.fillStyle = p.muted;
      ctx.font = '700 10px ui-monospace, monospace';
      ctx.fillText('B (8×8)', bx, by - 6);
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          const isFocus = showReuse && r === 0;
          ctx.fillStyle = isFocus
            ? p.amber
            : showReuse
              ? p.subtle
              : 'rgba(167, 139, 250, ' + (0.28 + 0.35 * pulse) + ')';
          ctx.fillRect(bx + c * cell, by + r * cell, cell - 1, cell - 1);
        }
      }

      // → symbol
      ctx.fillStyle = p.muted;
      ctx.font = '700 14px system-ui, sans-serif';
      ctx.fillText('→', bx + bW + 5, my + aH / 2 + 4);

      // Matrix C (16x8)
      const cx = bx + bW + 22;
      ctx.fillStyle = p.muted;
      ctx.font = '700 10px ui-monospace, monospace';
      ctx.fillText('C (16×8)', cx, my - 6);
      for (let r = 0; r < 16; r++) {
        for (let c = 0; c < 8; c++) {
          const isFocus = showReuse && r === 3;
          ctx.fillStyle = isFocus
            ? p.emerald
            : showReuse
              ? p.subtle
              : 'rgba(52, 211, 153, ' + (0.35 + 0.45 * pulse) + ')';
          ctx.fillRect(cx + c * cell, my + r * cell, cell - 1, cell - 1);
        }
      }

      // Counter bar for Tensor Core (100% in 1 instruction!)
      ctx.fillStyle = p.emerald;
      ctx.font = '700 12px ui-monospace, monospace';
      ctx.fillText('Instruction #1 of 1   →  1,024 / 1,024 ops', rx + 14, barY - 8);

      roundRect(ctx, rx + 14, barY, barW, 12, 6);
      ctx.fillStyle = p.emerald;
      ctx.fill();

      ctx.fillStyle = p.muted;
      ctx.font = '500 11px system-ui, sans-serif';
      ctx.fillText(
        showReuse ? 'A[3][0] fans into all 8 cols of B → 8 products in C[3][*]' : '32× more multiply-adds in a single warp instruction',
        rx + 14,
        barY + 30
      );
    }

    return draw;
  }

  /* =========================================================================
   * Scene 2: Inside 1 H100 SM (4 Quadrants + Memory Funnel)
   * ========================================================================= */
  function mountSmQuadrants(root) {
    const { wrap, foot, buttons } = createShell(
      root,
      'Inside 1 H100 SM: Same Memory Path, 4 Tensor Cores Beside the Lanes',
      [
        { id: 'tc', label: 'Tensor Core Path (989.4 TF/s)', active: true, cls: 'good' },
        { id: 'cuda', label: 'CUDA Lane Path (66.9 TF/s)', cls: 'warn' }
      ],
      '<strong>Same memory hierarchy:</strong> Data still climbs <code>HBM3 → L2 → Shared Memory → Register Wall</code>. Each of the 4 quadrants has 1 Tensor Core right beside its 32 CUDA lanes (528 across 132 active SMs).'
    );
    const { ctx, state } = setupCanvas(wrap);

    let mode = 'tc';
    let t = 0;

    buttons.tc.addEventListener('click', () => {
      mode = 'tc';
      buttons.tc.classList.add('active');
      buttons.cuda.classList.remove('active');
      foot.innerHTML =
        '<strong>Tensor Core Path (14.8× peak):</strong> All 4 Tensor Cores per SM (528 chip-wide) read operands directly from their quadrant’s 64 KB register wall, executing 2,048 multiply-adds per SM tick.';
    });

    buttons.cuda.addEventListener('click', () => {
      mode = 'cuda';
      buttons.cuda.classList.add('active');
      buttons.tc.classList.remove('active');
      foot.innerHTML =
        '<strong>CUDA Lane Path (66.9 TFLOP/s):</strong> Each quadrant’s 32 FP32 lanes run scalar FFMA (128 multiply-adds per SM tick). Same memory funnel, much narrower compute ceiling.';
    });

    function draw(dt) {
      t += dt;
      const p = palette(isDarkTheme());
      const { w, h } = state;

      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      const pad = 16;
      // Top: SM container with 4 quadrants
      const smX = pad;
      const smY = pad;
      const smW = w - pad * 2;
      const smH = h - 122;

      roundRect(ctx, smX, smY, smW, smH, 10);
      ctx.fillStyle = p.panel;
      ctx.fill();
      ctx.strokeStyle = p.panelBorder;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.text;
      ctx.font = '700 12px system-ui, sans-serif';
      ctx.fillText('1 H100 Streaming Multiprocessor (1 of 132 active SMs)', smX + 12, smY + 20);

      // 4 quadrants in a 2x2 grid
      const qGap = 10;
      const qW = (smW - 24 - qGap) / 2;
      const qH = (smH - 72 - qGap) / 2;

      for (let q = 0; q < 4; q++) {
        const col = q % 2;
        const row = Math.floor(q / 2);
        const qx = smX + 12 + col * (qW + qGap);
        const qy = smY + 30 + row * (qH + qGap);

        roundRect(ctx, qx, qy, qW, qH, 8);
        ctx.fillStyle = p.bg;
        ctx.fill();
        ctx.strokeStyle = p.panelBorder;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = p.muted;
        ctx.font = '700 10px ui-monospace, monospace';
        ctx.fillText('QUADRANT ' + q, qx + 8, qy + 15);

        // 3 sub-boxes inside quadrant: CUDA Lanes | Reg Wall | Tensor Core
        const bxY = qy + 22;
        const bxH = qH - 30;
        const subGap = 6;
        const subW = (qW - 16 - subGap * 2) / 3;

        const boxes = [
          { label: '32 CUDA\nLanes', active: mode === 'cuda', color: p.amber, soft: p.amberSoft },
          { label: '64 KB\nRegisters', active: true, color: p.violet, soft: p.violetSoft },
          { label: '1 Tensor\nCore', active: mode === 'tc', color: p.emerald, soft: p.emeraldSoft }
        ];

        boxes.forEach((b, idx) => {
          const bx = qx + 8 + idx * (subW + subGap);
          roundRect(ctx, bx, bxY, subW, bxH, 6);
          ctx.fillStyle = b.active ? b.soft : p.subtle;
          ctx.fill();
          ctx.strokeStyle = b.active ? b.color : p.panelBorder;
          ctx.lineWidth = b.active ? 1.5 : 1;
          ctx.stroke();

          ctx.fillStyle = b.active ? p.text : p.muted;
          ctx.font = '700 10px system-ui, sans-serif';
          ctx.textAlign = 'center';
          const lines = b.label.split('\n');
          ctx.fillText(lines[0], bx + subW / 2, bxY + bxH / 2 - 2);
          ctx.fillText(lines[1], bx + subW / 2, bxY + bxH / 2 + 11);
        });
        ctx.textAlign = 'left';
      }

      // Shared Memory bar at bottom of SM
      const smemY = smY + smH - 32;
      roundRect(ctx, smX + 12, smemY, smW - 24, 24, 6);
      ctx.fillStyle = p.cyanSoft;
      ctx.fill();
      ctx.strokeStyle = p.cyan;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = p.text;
      ctx.font = '700 11px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText('Shared Memory (up to 228 KB per SM)', smX + smW / 2, smemY + 16);

      // L2 Cache & HBM3 below SM
      const l2Y = smY + smH + 14;
      const l2W = smW * 0.62;
      const l2X = (w - l2W) / 2;
      roundRect(ctx, l2X, l2Y, l2W, 28, 6);
      ctx.fillStyle = p.panel;
      ctx.fill();
      ctx.strokeStyle = p.panelBorder;
      ctx.stroke();
      ctx.fillStyle = p.text;
      ctx.font = '700 11px ui-monospace, monospace';
      ctx.fillText('L2 Cache (50 MB on-chip)', w / 2, l2Y + 18);

      const hbmY = l2Y + 42;
      roundRect(ctx, pad, hbmY, smW, 30, 6);
      ctx.fillStyle = p.panel;
      ctx.fill();
      ctx.strokeStyle = p.panelBorder;
      ctx.stroke();
      ctx.fillStyle = p.text;
      ctx.font = '700 11px ui-monospace, monospace';
      ctx.fillText('Off-Chip HBM3 (80 GB · 3.35 TB/s) — Matrices A, B, C live here', w / 2, hbmY + 19);
      ctx.textAlign = 'left';

      // Animated rising data packets from HBM -> L2 -> SMEM
      const speed = mode === 'tc' ? 1.35 : 0.7;
      const packetColor = mode === 'tc' ? p.emerald : p.amber;
      for (let i = 0; i < 4; i++) {
        const phase = (t * speed + i * 0.25) % 1;
        const px = w * (0.32 + i * 0.12);
        const py = hbmY - phase * (hbmY - smemY);
        ctx.beginPath();
        ctx.arc(px, py, 4.2, 0, Math.PI * 2);
        ctx.fillStyle = packetColor;
        ctx.fill();
      }
    }

    return draw;
  }

  /* =========================================================================
   * Scene 3: ldmatrix Dealing 8x8 Shared Memory Tile to 32 Threads
   * ========================================================================= */
  function mountLdmatrix(root) {
    const { wrap, foot, buttons } = createShell(
      root,
      'ldmatrix: Row Pointers In → Fragments Dealt to All 32 Threads',
      [
        { id: 'plain', label: '1 Tile: 8×8 (.x1)', active: true },
        { id: 'x2', label: 'Matrix A: 16×8 (.x2)' },
        { id: 'trans', label: 'Matrix B: 8×8 (.x1.trans)' },
        { id: 'play', label: 'Pause', active: true }
      ],
      '<strong><code>ldmatrix.x1</code> (1 tile):</strong> Threads <code>T0–T7</code> supply 8 row addresses (<code>T8–T31</code>’s addresses are ignored). Hardware reads all 64 numbers and deals <strong>2 numbers</strong> to every one of the 32 threads.'
    );
    const { ctx, state } = setupCanvas(wrap);

    let mode = 'plain'; // 'plain' | 'x2' | 'trans'
    let playing = true;
    let t = 0;

    function setMode(next) {
      mode = next;
      buttons.plain.classList.toggle('active', next === 'plain');
      buttons.x2.classList.toggle('active', next === 'x2');
      buttons.trans.classList.toggle('active', next === 'trans');
      if (next === 'plain') {
        foot.innerHTML =
          '<strong><code>ldmatrix.x1</code> (1 tile):</strong> Threads <code>T0–T7</code> supply 8 row addresses (<code>T8–T31</code>’s addresses are ignored). Hardware reads all 64 numbers and deals <strong>2 numbers</strong> to every one of the 32 threads.';
      } else if (next === 'x2') {
        foot.innerHTML =
          '<strong><code>ldmatrix.x2</code> (Matrix A, 16×8):</strong> Threads <code>T0–T7</code> point to Tile 0 (top 8×8) and <code>T8–T15</code> point to Tile 1 (bottom 8×8). All 32 threads receive <strong>2 + 2 = 4 numbers</strong> (2 packed FP16 registers) — exact <code>m16n8k8</code> A fragment.';
      } else {
        foot.innerHTML =
          '<strong><code>ldmatrix.x1.trans</code> (Matrix B, 8×8):</strong> Turns the 8×8 tile on its side on the way into registers so all 32 threads receive <strong>2 vertical elements</strong> down a column of B — exact <code>m16n8k8</code> B fragment.';
      }
    }

    buttons.plain.addEventListener('click', () => setMode('plain'));
    buttons.x2.addEventListener('click', () => setMode('x2'));
    buttons.trans.addEventListener('click', () => setMode('trans'));

    buttons.play.addEventListener('click', () => {
      playing = !playing;
      buttons.play.textContent = playing ? 'Pause' : 'Play';
      buttons.play.classList.toggle('active', playing);
    });

    function draw(dt) {
      if (playing) t += dt;
      const p = palette(isDarkTheme());
      const { w, h } = state;

      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      const activeThread = Math.floor(t * 2.2) % 32;
      const rowGroup = Math.floor(activeThread / 4); // 0..7
      const pairIdx = activeThread % 4; // 0..3 -> cols 2*pair, 2*pair+1
      const isX2 = mode === 'x2';
      const transposed = mode === 'trans';

      const pad = 18;
      const leftW = Math.min(250, w * 0.42);
      const cell = isX2
        ? Math.floor(Math.min(20, (leftW - 48) / 8, (h - 104) / 16))
        : Math.floor(Math.min(26, (leftW - 44) / 8, (h - 96) / 8));
      const tileGap = isX2 ? 8 : 0;
      const gridW = cell * 8;
      const gridH = isX2 ? cell * 16 + tileGap : cell * 8;
      const gx = pad + (isX2 ? 40 : 34);
      const gy = Math.round((h - gridH) / 2) + 8;

      // Left title
      ctx.fillStyle = p.cyan;
      ctx.font = '700 12px system-ui, sans-serif';
      ctx.fillText(
        isX2 ? 'Shared Memory: 16×8 Matrix A (2×8×8)' : 'Shared Memory: 8×8 Tile (128 B)',
        pad,
        gy - 16
      );

      // Draw 1 or 2 stacked 8x8 tiles
      const numTiles = isX2 ? 2 : 1;
      for (let tile = 0; tile < numTiles; tile++) {
        const ty = gy + tile * (cell * 8 + tileGap);
        for (let r = 0; r < 8; r++) {
          const absR = tile * 8 + r;
          // Thread pointer label on left
          const isPtrMatch = !transposed && r === rowGroup;
          ctx.fillStyle = isPtrMatch ? p.amber : p.muted;
          ctx.font = isX2 ? '700 8.5px ui-monospace, monospace' : '700 10px ui-monospace, monospace';
          ctx.fillText('T' + absR + '→', pad, ty + r * cell + cell / 2 + 3);

          for (let c = 0; c < 8; c++) {
            const isMatch = transposed
              ? c === rowGroup && (r === pairIdx * 2 || r === pairIdx * 2 + 1)
              : r === rowGroup && (c === pairIdx * 2 || c === pairIdx * 2 + 1);

            ctx.fillStyle = isMatch ? p.amber : p.panel;
            ctx.fillRect(gx + c * cell, ty + r * cell, cell - 2, cell - 2);
            ctx.strokeStyle = isMatch ? p.amber : p.panelBorder;
            ctx.lineWidth = isMatch ? 1.5 : 1;
            ctx.strokeRect(gx + c * cell, ty + r * cell, cell - 2, cell - 2);

            if (isMatch && cell >= 16) {
              ctx.fillStyle = '#ffffff';
              ctx.font = cell >= 22 ? '700 9px ui-monospace, monospace' : '700 7.5px ui-monospace, monospace';
              ctx.textAlign = 'center';
              ctx.fillText(absR + ',' + c, gx + c * cell + (cell - 2) / 2, ty + r * cell + cell / 2 + 2);
              ctx.textAlign = 'left';
            }
          }
        }
      }

      // Subtle dashed divider between Tile 0 and Tile 1 in x2 mode
      if (isX2) {
        const divY = gy + cell * 8 + tileGap / 2 - 1;
        ctx.save();
        ctx.strokeStyle = p.cyan;
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(pad, divY);
        ctx.lineTo(gx + gridW + 2, divY);
        ctx.stroke();
        ctx.restore();
      }

      // Right side: 32 threads in Register Wall (8 rows x 4 cols)
      const rx = gx + gridW + Math.max(36, (w - gx - gridW - pad - 220) * 0.45);
      const rw = Math.max(180, w - rx - pad);
      const tCols = 4;
      const th = isX2 ? Math.floor((gridH) / 8) : cell;
      const tw = Math.floor(rw / tCols);

      ctx.fillStyle = p.emerald;
      ctx.font = '700 12px system-ui, sans-serif';
      ctx.fillText('Warp Register Wall (32 Threads)', rx, gy - 16);

      // Animated connector(s) behind register cells
      const activeTr = Math.floor(activeThread / tCols);
      const activeTc = activeThread % tCols;
      const targetX = rx + activeTc * tw;
      const targetY = gy + activeTr * th + th / 2;

      for (let tile = 0; tile < numTiles; tile++) {
        const ty = gy + tile * (cell * 8 + tileGap);
        const srcY = transposed
          ? ty + (pairIdx * 2 + 1) * cell
          : ty + (rowGroup + 0.5) * cell;

        ctx.beginPath();
        ctx.moveTo(gx + gridW + 4, srcY);
        ctx.bezierCurveTo(
          gx + gridW + (rx - gx - gridW) * 0.5,
          srcY,
          gx + gridW + (rx - gx - gridW) * 0.5,
          targetY,
          targetX - 2,
          targetY
        );
        ctx.strokeStyle = p.amber;
        ctx.lineWidth = 2.1;
        ctx.setLineDash([5, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      for (let tid = 0; tid < 32; tid++) {
        const tr = Math.floor(tid / tCols);
        const tc = tid % tCols;
        const x = rx + tc * tw;
        const y = gy + tr * th;
        const isAct = tid === activeThread;

        roundRect(ctx, x + 2, y + 1, tw - 4, th - 3, 4);
        ctx.fillStyle = isAct ? p.emerald : p.panel;
        ctx.fill();
        ctx.strokeStyle = isAct ? p.emerald : p.panelBorder;
        ctx.lineWidth = isAct ? 1.5 : 1;
        ctx.stroke();

        ctx.fillStyle = isAct ? '#0b1220' : p.muted;
        ctx.font = '700 10px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.fillText('T' + tid, x + tw / 2, y + th / 2 + 3);
      }
      ctx.textAlign = 'left';

      // Status pill at bottom
      ctx.fillStyle = p.text;
      ctx.font = '700 11px ui-monospace, monospace';
      if (isX2) {
        ctx.fillText(
          'T' + activeThread + ' gets 4 FP16 numbers: (' + rowGroup + ',' + (pairIdx * 2) + '), (' + rowGroup + ',' + (pairIdx * 2 + 1) + ') + (' + (rowGroup + 8) + ',' + (pairIdx * 2) + '), (' + (rowGroup + 8) + ',' + (pairIdx * 2 + 1) + ')',
          pad,
          h - 14
        );
      } else {
        const el1 = transposed ? '(' + (pairIdx * 2) + ',' + rowGroup + ')' : '(' + rowGroup + ',' + (pairIdx * 2) + ')';
        const el2 = transposed ? '(' + (pairIdx * 2 + 1) + ',' + rowGroup + ')' : '(' + rowGroup + ',' + (pairIdx * 2 + 1) + ')';
        ctx.fillText(
          'Thread ' + activeThread + ' receives 2 FP16 numbers: ' + el1 + ' and ' + el2 + ' (packed in 1 register)',
          pad,
          h - 14
        );
      }
    }

    return draw;
  }

  /* =========================================================================
   * Scene 4: Shared Memory Bank Conflicts — Plain vs. Padding vs. XOR Swizzle
   * ========================================================================= */
  function mountXorSwizzle(root) {
    const { wrap, foot, buttons } = createShell(
      root,
      'Shared Memory Banks (0–31): Why XOR Swizzling Beats Padding',
      [
        { id: 'plain', label: 'Plain (8 passes)', active: true, cls: 'warn' },
        { id: 'padded', label: 'Padded (+16 B/row)' },
        { id: 'swizzled', label: 'XOR Swizzled (1 pass, 0 B)', cls: 'good' },
        { id: 'nextp', label: 'Piece p = 0 ↻' }
      ],
      '<strong>Bank conflict!</strong> With 128-byte rows, all 8 rows start at Bank 0. Reading piece <code>p=0</code> piles all 8 rows onto <strong>Banks 0–3</strong>, forcing <strong>8 slow sequential passes</strong>.'
    );
    const { ctx, state } = setupCanvas(wrap);

    let mode = 'plain';
    let piece = 0;
    let t = 0;

    function updateFoot() {
      if (mode === 'plain') {
        foot.innerHTML =
          '<strong>Plain layout (8 passes, 0 extra bytes):</strong> Every 128-byte row wraps the 32 banks exactly once, so all 8 rows’ piece <code>p=' + piece + '</code> land on the same 4 banks — serialized into <strong>8 passes</strong>.';
      } else if (mode === 'padded') {
        foot.innerHTML =
          '<strong>Padded layout (1 pass, +16 B/row wasted):</strong> Adding 4 dead banks per row shifts each row diagonally across Banks 0–31 for a 1-pass read, but burns ~15 KB of precious Shared Memory across a 3-stage buffer.';
      } else {
        foot.innerHTML =
          '<strong>XOR Swizzled (<code>place = p ⊕ r</code> → 1 pass, 0 extra bytes):</strong> Each row keeps all 8 pieces in permuted order so piece <code>p=' + piece + '</code> across rows 0–7 fans cleanly across <strong>all 32 banks</strong> in 1 cycle!';
      }
    }

    function setMode(next) {
      mode = next;
      ['plain', 'padded', 'swizzled'].forEach((k) => {
        buttons[k].classList.toggle('active', k === next);
      });
      t = 0;
      updateFoot();
    }

    buttons.plain.addEventListener('click', () => setMode('plain'));
    buttons.padded.addEventListener('click', () => setMode('padded'));
    buttons.swizzled.addEventListener('click', () => setMode('swizzled'));
    buttons.nextp.addEventListener('click', () => {
      piece = (piece + 1) % 8;
      buttons.nextp.textContent = 'Piece p = ' + piece + ' ↻';
      updateFoot();
    });

    function draw(dt) {
      t += dt;
      const p = palette(isDarkTheme());
      const { w, h } = state;

      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      const pad = 16;
      const labelW = 46;
      const gridX = pad + labelW;
      const gridW = w - gridX - pad;
      const cols = 8; // 8 places of 4 banks each (= 32 banks)
      const colW = gridW / cols;
      const rowH = Math.min(29, (h - 122) / 8);
      const gridY = 44;

      // Bank column headers (Banks 0-3, 4-7, ..., 28-31)
      ctx.fillStyle = p.muted;
      ctx.font = '700 10px ui-monospace, monospace';
      ctx.textAlign = 'center';
      for (let slot = 0; slot < 8; slot++) {
        const sx = gridX + slot * colW;
        ctx.fillText('B' + (slot * 4) + '–' + (slot * 4 + 3), sx + colW / 2, gridY - 10);
      }
      ctx.textAlign = 'left';

      // Which row is currently being served in the animated pass scanner
      const activePassRow = Math.floor(t * 2.4) % 8;

      for (let r = 0; r < 8; r++) {
        const ry = gridY + r * rowH;
        ctx.fillStyle = p.muted;
        ctx.font = '700 10px ui-monospace, monospace';
        ctx.fillText('row ' + r, pad, ry + rowH / 2 + 3);

        // Compute where each piece sits in bank slots 0..7
        for (let slot = 0; slot < 8; slot++) {
          const sx = gridX + slot * colW;
          let isTarget = false;
          let isPadding = false;
          let cellLabel = '';

          if (mode === 'plain') {
            isTarget = slot === piece;
            cellLabel = 'p' + slot;
          } else if (mode === 'padded') {
            // Each row shifts by +1 slot (4 banks) due to +16B padding
            const targetSlot = (piece + r) % 8;
            const padSlot = (8 + r - 1) % 8;
            isTarget = slot === targetSlot;
            isPadding = !isTarget && slot === (r % 8) && false; // keep visual clean
            cellLabel = isTarget ? 'p' + piece : '·';
          } else {
            // Swizzled: piece k sits at slot = k ^ r -> so slot holds piece (slot ^ r)
            const storedPiece = slot ^ r;
            isTarget = storedPiece === piece;
            cellLabel = 'p' + storedPiece;
          }

          roundRect(ctx, sx + 2, ry + 2, colW - 4, rowH - 4, 5);
          if (isTarget) {
            if (mode === 'plain') {
              const isNow = r === activePassRow;
              ctx.fillStyle = isNow ? p.rose : p.roseSoft;
              ctx.fill();
              ctx.strokeStyle = p.rose;
              ctx.lineWidth = isNow ? 2 : 1;
              ctx.stroke();
            } else if (mode === 'padded') {
              ctx.fillStyle = p.amber;
              ctx.fill();
              ctx.strokeStyle = p.amber;
              ctx.lineWidth = 1.2;
              ctx.stroke();
            } else {
              ctx.fillStyle = p.emerald;
              ctx.fill();
              ctx.strokeStyle = p.emerald;
              ctx.lineWidth = 1.2;
              ctx.stroke();
            }
          } else {
            ctx.fillStyle = p.panel;
            ctx.fill();
            ctx.strokeStyle = p.panelBorder;
            ctx.lineWidth = 1;
            ctx.stroke();
          }

          ctx.fillStyle = isTarget
            ? (mode === 'plain' && r !== activePassRow ? p.text : '#ffffff')
            : p.muted;
          ctx.font = (isTarget ? '700 ' : '500 ') + '10px ui-monospace, monospace';
          ctx.textAlign = 'center';
          ctx.fillText(cellLabel, sx + colW / 2, ry + rowH / 2 + 3);
        }
        ctx.textAlign = 'left';
      }

      // Bottom summary metrics strip
      const sumY = gridY + 8 * rowH + 18;
      const pillH = 38;
      const pills =
        mode === 'plain'
          ? [
              { k: 'ldmatrix Passes', v: '8 passes (serialized!)', c: p.rose },
              { k: 'Active Banks', v: '4 of 32 (87.5% idle)', c: p.rose },
              { k: 'Extra Shared Mem', v: '0 bytes', c: p.muted }
            ]
          : mode === 'padded'
            ? [
                { k: 'ldmatrix Passes', v: '1 pass (conflict-free)', c: p.emerald },
                { k: 'Active Banks', v: '32 of 32 (100%)', c: p.emerald },
                { k: 'Extra Shared Mem', v: '+16 B/row (~15 KB wasted)', c: p.amber }
              ]
            : [
                { k: 'ldmatrix Passes', v: '1 pass (conflict-free)', c: p.emerald },
                { k: 'Active Banks', v: '32 of 32 (100%)', c: p.emerald },
                { k: 'Extra Shared Mem', v: '0 bytes (1 XOR op)', c: p.emerald }
              ];

      const pillGap = 10;
      const pillW = (w - pad * 2 - pillGap * 2) / 3;
      pills.forEach((item, idx) => {
        const px = pad + idx * (pillW + pillGap);
        roundRect(ctx, px, sumY, pillW, pillH, 7);
        ctx.fillStyle = p.panel;
        ctx.fill();
        ctx.strokeStyle = p.panelBorder;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = p.muted;
        ctx.font = '600 10px system-ui, sans-serif';
        ctx.fillText(item.k, px + 10, sumY + 14);
        ctx.fillStyle = item.c;
        ctx.font = '700 11px ui-monospace, monospace';
        ctx.fillText(item.v, px + 10, sumY + 30);
      });
    }

    return draw;
  }

  /* =========================================================================
   * 3. Auto-Mount, Visibility Pause, & Theme Sync
   * ========================================================================= */
  const REGISTRY = {
    'cuda-vs-tc': mountCudaVsTc,
    'sm-quadrants': mountSmQuadrants,
    'ldmatrix-fragments': mountLdmatrix,
    'xor-swizzle': mountXorSwizzle
  };

  const instances = [];

  function init() {
    document.querySelectorAll('.tc-fig[data-scene]').forEach((el) => {
      const sceneName = el.getAttribute('data-scene');
      const mount = REGISTRY[sceneName];
      if (!mount) return;
      const draw = mount(el);
      const inst = { el, draw, visible: true };
      instances.push(inst);

      if (window.IntersectionObserver) {
        new IntersectionObserver(
          (entries) => {
            entries.forEach((e) => {
              inst.visible = e.isIntersecting;
            });
          },
          { threshold: 0.05 }
        ).observe(el);
      }
    });

    if (instances.length === 0) return;

    // Sync theme attribute when Chirpy toggles light/dark
    new MutationObserver(() => {
      const mode = isDarkTheme() ? 'dark' : 'light';
      instances.forEach((inst) => inst.el.setAttribute('data-theme', mode));
    }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-mode'] });

    let last = performance.now();
    function frame(now) {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      instances.forEach((inst) => {
        if (inst.visible) inst.draw(dt);
      });
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
