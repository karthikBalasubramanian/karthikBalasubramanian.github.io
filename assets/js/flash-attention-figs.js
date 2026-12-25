/*!
 * flash-attention-figs.js — Interactive inline animations for Part 5 (Attention & FlashAttention).
 * Zero external dependencies. Auto-mounts onto <div class="fa-fig" data-scene="..."></div>.
 * Visually aligned with tensor-core-figs.js: syncs with Chirpy light/dark theme and pauses off-screen canvases.
 */
(function () {
  'use strict';

  /* =========================================================================
   * 1. Scoped Styles
   * ========================================================================= */
  const STYLE_ID = 'fa-fig-styles';
  if (!document.getElementById(STYLE_ID)) {
    const style = document.createElement('style');
    style.id = STYLE_ID;
    style.textContent = `
      .fa-fig {
        margin: 1.5rem 0 1.85rem;
        border: 1px solid var(--main-border-color, #2a3446);
        border-radius: 0.85rem;
        overflow: hidden;
        background: var(--card-bg, #121824);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.14);
        font-family: 'Inter', 'Source Sans Pro', system-ui, -apple-system, sans-serif;
      }
      .fa-fig-head {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem 0.75rem;
        padding: 0.65rem 0.95rem;
        border-bottom: 1px solid var(--main-border-color, #2a3446);
        background: rgba(127, 142, 166, 0.08);
      }
      .fa-fig-title {
        font-size: 0.84rem;
        font-weight: 700;
        color: var(--heading-color, inherit);
        letter-spacing: -0.01em;
      }
      .fa-fig-controls {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.35rem;
      }
      .fa-fig-btn {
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
      .fa-fig-btn:hover { border-color: #22d3ee; }
      .fa-fig-btn.active {
        background: rgba(14, 165, 233, 0.16);
        border-color: #0284c7;
        color: #0369a1;
      }
      .fa-fig-btn.warn.active {
        background: rgba(234, 88, 12, 0.15);
        border-color: #ea580c;
        color: #c2410c;
      }
      .fa-fig-btn.good.active {
        background: rgba(16, 185, 129, 0.16);
        border-color: #059669;
        color: #047857;
      }
      .fa-fig[data-theme="dark"] .fa-fig-btn.active {
        color: #38bdf8;
        border-color: #38bdf8;
      }
      .fa-fig[data-theme="dark"] .fa-fig-btn.warn.active {
        color: #fb923c;
        border-color: #f97316;
      }
      .fa-fig[data-theme="dark"] .fa-fig-btn.good.active {
        color: #34d399;
        border-color: #10b981;
      }
      .fa-fig-canvas-wrap {
        position: relative;
        width: 100%;
        height: 350px;
      }
      .fa-fig[data-scene="transformer-block"] .fa-fig-canvas-wrap {
        height: 270px;
      }
      .fa-fig[data-scene="tiled-sm-flow"] .fa-fig-canvas-wrap {
        height: 385px;
      }
      .fa-fig[data-scene="online-softmax"] .fa-fig-canvas-wrap {
        height: 365px;
      }
      .fa-fig[data-scene="tile-traversal"] .fa-fig-canvas-wrap {
        height: 405px;
      }
      .fa-fig-canvas-wrap canvas {
        display: block;
        width: 100%;
        height: 100%;
      }
      .fa-fig-foot {
        padding: 0.58rem 0.95rem;
        border-top: 1px solid var(--main-border-color, #2a3446);
        font-size: 0.78rem;
        line-height: 1.48;
        color: var(--text-muted-color, #94a3b8);
        background: rgba(127, 142, 166, 0.04);
      }
      .fa-fig-foot strong {
        color: var(--heading-color, inherit);
      }
      @media (max-width: 640px) {
        .fa-fig-canvas-wrap { height: 320px; }
        .fa-fig[data-scene="tiled-sm-flow"] .fa-fig-canvas-wrap { height: 355px; }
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

  function drawArrow(ctx, x1, y1, x2, y2, color, width) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    if (len < 2) return;
    const ux = dx / len;
    const uy = dy / len;
    const head = Math.min(8, len * 0.35);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width || 2;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - ux * head - uy * head * 0.55, y2 - uy * head + ux * head * 0.55);
    ctx.lineTo(x2 - ux * head + uy * head * 0.55, y2 - uy * head - ux * head * 0.55);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function setupCanvas(wrap) {
    const canvas = document.createElement('canvas');
    wrap.appendChild(canvas);
    const ctx = canvas.getContext('2d');
    const state = { w: 720, h: 350, dpr: window.devicePixelRatio || 1 };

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
    head.className = 'fa-fig-head';
    const title = document.createElement('div');
    title.className = 'fa-fig-title';
    title.textContent = titleText;
    const ctrlWrap = document.createElement('div');
    ctrlWrap.className = 'fa-fig-controls';

    const buttons = {};
    controlsSpec.forEach((spec) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'fa-fig-btn' + (spec.cls ? ' ' + spec.cls : '') + (spec.active ? ' active' : '');
      btn.textContent = spec.label;
      ctrlWrap.appendChild(btn);
      buttons[spec.id] = btn;
    });

    head.appendChild(title);
    head.appendChild(ctrlWrap);

    const wrap = document.createElement('div');
    wrap.className = 'fa-fig-canvas-wrap';

    const foot = document.createElement('div');
    foot.className = 'fa-fig-foot';
    foot.innerHTML = initialFoot;

    root.appendChild(head);
    root.appendChild(wrap);
    root.appendChild(foot);

    return { wrap, foot, buttons };
  }

  /* =========================================================================
   * Scene 0: Pre-Norm Transformer Block (with Residual Skip Connections)
   * ========================================================================= */
  function mountTransformerBlock(root) {
    const footText = {
      classic:
        '<strong>Classic Pre-Norm block:</strong> Data splits at each residual branch—one path passes through <strong>LayerNorm → Attention / MLP</strong>, while the skip connection carries the original signal straight into <strong>+</strong>. This post zooms into the highlighted <strong>Attention</strong> block.',
      modern:
        '<strong>Modern (Qwen-like) block:</strong> <strong>RMSNorm</strong> replaces LayerNorm, <strong>RoPE</strong> injects token positions inside Attention, dropout is typically omitted, and some models swap the dense FFN for <strong>MoE</strong>. One final norm sits after the last block.'
    };

    const { wrap, foot, buttons } = createShell(
      root,
      'Inside 1 Transformer Block: Residual Flow & Where Attention Sits',
      [
        { id: 'modern', label: 'Modern (Qwen-like)', active: true },
        { id: 'classic', label: 'Classic Pre-Norm' },
        { id: 'play', label: 'Pause', active: true }
      ],
      footText.modern
    );

    const { ctx, state } = setupCanvas(wrap);
    let mode = 'modern';
    let playing = true;
    let t = 0;

    function setMode(m) {
      mode = m;
      buttons.modern.classList.toggle('active', m === 'modern');
      buttons.classic.classList.toggle('active', m === 'classic');
      foot.innerHTML = footText[m];
    }

    buttons.modern.addEventListener('click', () => setMode('modern'));
    buttons.classic.addEventListener('click', () => setMode('classic'));
    buttons.play.addEventListener('click', () => {
      playing = !playing;
      buttons.play.textContent = playing ? 'Pause' : 'Play';
      buttons.play.classList.toggle('active', playing);
    });

    function drawNode(x, y, w, h, title, sub, stroke, fill, textCol, mutedCol, glow) {
      ctx.save();
      if (glow) {
        ctx.shadowColor = stroke;
        ctx.shadowBlur = 14;
      }
      ctx.fillStyle = fill;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = glow ? 2.4 : 1.5;
      roundRect(ctx, x, y, w, h, 8);
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      ctx.textAlign = 'center';
      ctx.font = '700 11px Inter, system-ui, sans-serif';
      ctx.fillStyle = textCol;
      ctx.fillText(title, x + w / 2, y + h / 2 - (sub ? 3 : -4));
      if (sub) {
        ctx.font = '500 9.5px Inter, system-ui, sans-serif';
        ctx.fillStyle = mutedCol;
        ctx.fillText(sub, x + w / 2, y + h / 2 + 12);
      }
    }

    function drawAdd(cx, cy, r, c, active) {
      ctx.save();
      ctx.fillStyle = active ? c.emeraldSoft : c.panel;
      ctx.strokeStyle = c.emerald;
      ctx.lineWidth = active ? 2.4 : 1.8;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.font = '700 15px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.emerald;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('+', cx, cy + 0.5);
      ctx.restore();
    }

    function drawSkip(xStart, xEnd, yMid, yTop, c, prog) {
      const r = 10;
      ctx.save();
      ctx.strokeStyle = c.emerald;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(xStart, yMid - 4);
      ctx.lineTo(xStart, yTop + r);
      ctx.arcTo(xStart, yTop, xStart + r, yTop, r);
      ctx.lineTo(xEnd - r, yTop);
      ctx.arcTo(xEnd, yTop, xEnd, yTop + r, r);
      ctx.lineTo(xEnd, yMid - 15);
      ctx.stroke();
      ctx.setLineDash([]);

      // Arrowhead down into '+'
      ctx.fillStyle = c.emerald;
      ctx.beginPath();
      ctx.moveTo(xEnd, yMid - 13);
      ctx.lineTo(xEnd - 4.5, yMid - 21);
      ctx.lineTo(xEnd + 4.5, yMid - 21);
      ctx.closePath();
      ctx.fill();

      // Label above arch
      ctx.font = '600 9.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.emerald;
      ctx.textAlign = 'center';
      ctx.fillText('residual skip', (xStart + xEnd) / 2, yTop - 7);

      // Moving dot along skip path
      if (prog >= 0 && prog <= 1) {
        const up = yMid - yTop;
        const across = xEnd - xStart;
        const total = up + across + up;
        const d = prog * total;
        let px = xStart, py = yMid;
        if (d < up) {
          py = yMid - d;
        } else if (d < up + across) {
          px = xStart + (d - up);
          py = yTop;
        } else {
          px = xEnd;
          py = yTop + (d - up - across);
        }
        ctx.fillStyle = c.emerald;
        ctx.beginPath();
        ctx.arc(px, py, 3.8, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    function draw(dt) {
      if (playing) t += dt;
      const dark = isDarkTheme();
      const c = palette(dark);
      const { w, h } = state;

      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = c.bg;
      ctx.fillRect(0, 0, w, h);

      const pad = Math.max(14, w * 0.025);
      const avail = w - pad * 2;
      const yMid = Math.round(h * 0.56);
      const ySkip = Math.round(h * 0.24);
      const bh = 54;
      const by = yMid - bh / 2;

      // Outer dashed frame around 1 block
      const blkPadX = Math.max(4, avail * 0.008);
      ctx.save();
      ctx.strokeStyle = c.panelBorder;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 4]);
      roundRect(ctx, pad + 44, ySkip - 26, avail - 88, h - (ySkip - 26) - 42, 12);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      ctx.textAlign = 'center';
      ctx.font = '700 10px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText('1 Transformer Block (repeated × L layers)', w / 2, h - 22);

      // Proportional x layout
      const items = [
        { k: 'in',   f: 0.075 },
        { k: 'n1',   f: 0.125 },
        { k: 'attn', f: 0.175 },
        { k: 'add1', f: 0.055 },
        { k: 'n2',   f: 0.125 },
        { k: 'ffn',  f: 0.145 },
        { k: 'add2', f: 0.055 },
        { k: 'out',  f: 0.075 }
      ];
      const gapFrac = (1 - items.reduce((s, a) => s + a.f, 0)) / (items.length - 1);
      const pos = {};
      let cx = pad;
      items.forEach((it) => {
        const iw = it.f * avail;
        pos[it.k] = { x: cx, w: iw, cx: cx + iw / 2 };
        cx += iw + gapFrac * avail;
      });

      const cycle = (t * 0.38) % 1;
      const inFirst = cycle < 0.5;
      const p1 = inFirst ? cycle * 2 : -1;
      const p2 = inFirst ? -1 : (cycle - 0.5) * 2;

      // Connector arrows along main spine
      const pairs = [
        ['in', 'n1'], ['n1', 'attn'], ['attn', 'add1'],
        ['add1', 'n2'], ['n2', 'ffn'], ['ffn', 'add2'], ['add2', 'out']
      ];
      pairs.forEach(([a, b]) => {
        const x1 = a.startsWith('add') ? pos[a].cx + 14 : pos[a].x + pos[a].w + 2;
        const x2 = b.startsWith('add') ? pos[b].cx - 14 : pos[b].x - 2;
        drawArrow(ctx, x1, yMid, x2, yMid, c.muted, 1.8);
      });

      // Residual skip taps
      const tap1 = pos.in.x + pos.in.w + (pos.n1.x - (pos.in.x + pos.in.w)) / 2;
      const tap2 = pos.add1.cx + 16 + (pos.n2.x - (pos.add1.cx + 16)) / 2;
      drawSkip(tap1, pos.add1.cx, yMid, ySkip, c, p1);
      drawSkip(tap2, pos.add2.cx, yMid, ySkip, c, p2);

      // Tap dots
      ctx.fillStyle = c.emerald;
      ctx.beginPath(); ctx.arc(tap1, yMid, 3.2, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(tap2, yMid, 3.2, 0, Math.PI * 2); ctx.fill();

      // Main nodes
      const normLabel = mode === 'modern' ? 'RMSNorm' : 'LayerNorm';
      const ffnTitle = mode === 'modern' ? 'FFN / MoE' : 'MLP / FFN';
      const ffnSub = mode === 'modern' ? 'dense or sparse' : '2-layer dense';

      drawNode(pos.in.x, by + 6, pos.in.w, bh - 12, 'x', '4096×4096', c.panelBorder, c.panel, c.text, c.muted, false);
      drawNode(pos.n1.x, by + 4, pos.n1.w, bh - 8, normLabel, '', c.panelBorder, c.subtle, c.text, c.muted, false);
      drawNode(
        pos.attn.x, by - 4, pos.attn.w, bh + 8,
        'Attention',
        mode === 'modern' ? 'Q,K,V + RoPE' : 'Q, K, V',
        c.cyan, c.cyanSoft, c.text, c.cyan, true
      );
      drawAdd(pos.add1.cx, yMid, 13, c, p1 > 0.85);
      drawNode(pos.n2.x, by + 4, pos.n2.w, bh - 8, normLabel, '', c.panelBorder, c.subtle, c.text, c.muted, false);
      drawNode(pos.ffn.x, by, pos.ffn.w, bh, ffnTitle, ffnSub, c.violet, c.violetSoft, c.text, c.muted, false);
      drawAdd(pos.add2.cx, yMid, 13, c, p2 > 0.85);
      drawNode(pos.out.x, by + 6, pos.out.w, bh - 12, "x'", '4096×4096', c.panelBorder, c.panel, c.text, c.muted, false);

      // Subtle animated pulse dot on main path
      const pulseX = pos.in.cx + (pos.out.cx - pos.in.cx) * cycle;
      ctx.save();
      ctx.fillStyle = c.cyan;
      ctx.shadowColor = c.cyan;
      ctx.shadowBlur = 8;
      ctx.beginPath();
      ctx.arc(pulseX, yMid + bh / 2 + 12, 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // Tiny pill above Attention
      ctx.textAlign = 'center';
      ctx.font = '700 9.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.cyan;
      ctx.fillText('THIS POST ↓', pos.attn.cx, by - 12);

      // Bottom footnote
      ctx.font = '500 9.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText('After the very last block: 1 final Norm → LM Head (next token prediction)', w / 2, h - 7);
    }

    return draw;
  }

  /* =========================================================================
   * Scene 1: Unfused 4-Kernel Attention vs. FlashAttention HBM Traffic
   * ========================================================================= */
  function mountHbmTraffic(root) {
    const footText = {
      4096:
        '<strong>N = 4,096, 32 heads, BF16 (2 B):</strong> Unfused attention moves <strong>6,144 MiB (6.0 GiB)</strong> of throwaway <code>S/P</code> intermediates (6,272 MiB total with Q, K, V, O). FlashAttention’s ideal floor is <strong>128 MiB</strong> — <strong>49× less traffic</strong>.',
      32768:
        '<strong>N = 32,768, 32 heads, BF16 (2 B):</strong> One <code>S</code> matrix is <strong>64 GiB</strong> (2 GiB/head × 32). Unfused kernels move <strong>384 GiB</strong> of <code>S/P</code> traffic (385 GiB total) vs. a <strong>1 GiB</strong> ideal floor — <strong>385× less traffic</strong>.'
    };

    const { wrap, foot, buttons } = createShell(
      root,
      'HBM Round-Trips: 4 Unfused Kernels vs. FlashAttention Ideal Floor',
      [
        { id: 'n4k', label: 'N = 4,096', active: true },
        { id: 'n32k', label: 'N = 32,768', cls: 'warn' },
        { id: 'play', label: 'Pause', active: true }
      ],
      footText[4096]
    );

    const { ctx, state } = setupCanvas(wrap);
    let seq = 4096;
    let playing = true;
    let t = 0;

    function setSeq(n) {
      seq = n;
      buttons.n4k.classList.toggle('active', n === 4096);
      buttons.n32k.classList.toggle('active', n === 32768);
      foot.innerHTML = footText[n];
    }

    buttons.n4k.addEventListener('click', () => setSeq(4096));
    buttons.n32k.addEventListener('click', () => setSeq(32768));
    buttons.play.addEventListener('click', () => {
      playing = !playing;
      buttons.play.textContent = playing ? 'Pause' : 'Play';
      buttons.play.classList.toggle('active', playing);
    });

    function fmt(mib) {
      if (mib >= 1024) {
        const gib = mib / 1024;
        return Number.isInteger(gib) ? gib + ' GiB' : gib.toFixed(1) + ' GiB';
      }
      return mib + ' MiB';
    }

    function draw(dt) {
      if (playing) t += dt;
      const dark = isDarkTheme();
      const c = palette(dark);
      const { w, h } = state;

      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = c.bg;
      ctx.fillRect(0, 0, w, h);

      const H = 32, d = 128, b = 2;
      const qkv = (H * seq * d * b) / (1024 * 1024); // 32 MiB or 256 MiB
      const sp = (H * seq * seq * b) / (1024 * 1024); // 1024 MiB or 65536 MiB

      const bars = [
        { label: '1. QKᵀ', sub: 'Tensor Core', useful: 2 * qkv, wasted: sp },
        { label: '2. Scale', sub: 'CUDA / Elem.', useful: 0, wasted: 2 * sp },
        { label: '3. Softmax', sub: 'CUDA / SFU', useful: 0, wasted: 2 * sp },
        { label: '4. PV', sub: 'Tensor Core', useful: 2 * qkv, wasted: sp },
        { label: 'FlashAttn', sub: 'Ideal floor*', useful: 4 * qkv, wasted: 0, isFlash: true }
      ];

      const maxVal = 2 * sp;
      const padL = 22;
      const padR = 22;
      const padT = 36;
      const padB = 58;
      const innerW = w - padL - padR;
      const chartH = h - padT - padB;

      // Top summary badge
      const totalUnfused = 6 * sp + 4 * qkv;
      const totalIdeal = 4 * qkv;
      const ratio = Math.round(totalUnfused / totalIdeal);

      ctx.font = '700 12px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.text;
      ctx.textAlign = 'left';
      ctx.fillText(`HBM Bytes Moved (All 32 Heads, BF16) — N = ${seq.toLocaleString()}`, padL, 22);

      // Legend right
      const legY = 18;
      ctx.textAlign = 'right';
      ctx.font = '600 11px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText('Q,K,V,O bytes', w - padR, legY + 4);
      ctx.fillStyle = c.emerald;
      roundRect(ctx, w - padR - 92, legY - 5, 10, 10, 3);
      ctx.fill();

      ctx.fillStyle = c.muted;
      ctx.fillText('Throwaway S/P', w - padR - 108, legY + 4);
      ctx.fillStyle = c.rose;
      roundRect(ctx, w - padR - 203, legY - 5, 10, 10, 3);
      ctx.fill();

      // Grid lines
      ctx.strokeStyle = c.grid;
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const y = padT + (chartH * i) / 4;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();
      }

      // Draw columns
      const gap = Math.max(12, innerW * 0.04);
      const colW = (innerW - gap * (bars.length - 1) - 18) / bars.length;

      bars.forEach((bar, i) => {
        const extra = bar.isFlash ? 18 : 0;
        const x = padL + i * (colW + gap) + extra;
        const total = bar.useful + bar.wasted;
        const hTot = Math.max(4, (total / maxVal) * (chartH - 18));
        const hUse = (bar.useful / Math.max(1, total)) * hTot;
        const hWst = hTot - hUse;
        const yBase = padT + chartH;

        // Divider before FlashAttn
        if (bar.isFlash) {
          ctx.save();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = c.panelBorder;
          ctx.beginPath();
          ctx.moveTo(x - gap * 0.5 - 9, padT + 4);
          ctx.lineTo(x - gap * 0.5 - 9, yBase + 38);
          ctx.stroke();
          ctx.restore();
        }

        // Useful portion (bottom)
        if (hUse > 0.5) {
          const uy = yBase - Math.max(bar.isFlash ? 5 : 2, hUse);
          ctx.fillStyle = c.emerald;
          roundRect(ctx, x, uy, colW, Math.max(bar.isFlash ? 5 : 2, hUse), 5);
          ctx.fill();
        }

        // Wasted portion (top)
        if (hWst > 0.5) {
          const wy = yBase - hTot;
          ctx.fillStyle = bar.label.includes('Scale') || bar.label.includes('Softmax') ? c.rose : c.amber;
          roundRect(ctx, x, wy, colW, hWst, 5);
          ctx.fill();

          // Subtle animated pulse stripe representing HBM round-trips
          const phase = ((t * 0.9 + i * 0.22) % 1);
          const py = wy + hWst * (1 - phase);
          ctx.fillStyle = 'rgba(255,255,255,0.22)';
          ctx.fillRect(x + 2, py, colW - 4, 3);
        }

        // Value label above bar
        ctx.textAlign = 'center';
        ctx.font = '700 11px Inter, system-ui, sans-serif';
        ctx.fillStyle = bar.isFlash ? c.emerald : c.text;
        ctx.fillText(fmt(total), x + colW / 2, yBase - hTot - 7);

        if (bar.isFlash) {
          ctx.font = '700 10px Inter, system-ui, sans-serif';
          ctx.fillStyle = c.cyan;
          ctx.fillText(`${ratio}× less`, x + colW / 2, yBase - hTot - 22);
        }

        // X labels
        ctx.font = '700 11px Inter, system-ui, sans-serif';
        ctx.fillStyle = bar.isFlash ? c.emerald : c.text;
        ctx.fillText(bar.label, x + colW / 2, yBase + 18);
        ctx.font = '500 10px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.muted;
        ctx.fillText(bar.sub, x + colW / 2, yBase + 33);
      });

      // Tiny footnote inside canvas bottom-left
      ctx.textAlign = 'left';
      ctx.font = '500 10px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText(
        `Unfused total: ${fmt(totalUnfused)} (${fmt(6 * sp)} on S/P alone)  ·  *Ideal floor = read Q, K, V once + write O once (before K/V tile re-reads).`,
        padL,
        h - 10
      );
    }

    return draw;
  }

  /* =========================================================================
   * Scene 2: Inside One SM — Tiled FlashAttention Loop (Tensor + CUDA Cores)
   * ========================================================================= */
  function mountTiledSmFlow(root) {
    const stepNotes = [
      '<strong>Setup:</strong> This SM pins its own <strong>Qᵢ tile</strong> in Shared Memory and initializes running accumulators <strong>Oᵢ = 0, m = -∞, ℓ = 0</strong> in FP32 registers.',
      '<strong>Tile j = 0 → Tensor Cores:</strong> Stream <strong>K₀, V₀</strong> into SRAM. Tensor Cores compute <strong>Sᵢ₀ = QᵢK₀ᵀ</strong> (using <code>mma.sync</code> / <code>wgmma</code> from Part 4). Nothing goes back to HBM.',
      '<strong>Tile j = 0 → CUDA Cores / SFUs:</strong> Scale by 1/√d, apply causal mask, update running <strong>m, ℓ</strong> (online softmax), and form tile weights <strong>P̃ᵢ₀</strong> right on-chip.',
      '<strong>Tile j = 0 → Tensor Cores:</strong> Multiply <strong>P̃ᵢ₀ · V₀</strong> on Tensor Cores and accumulate into FP32 registers <strong>Oᵢ</strong>. Discard <strong>Sᵢ₀, P̃ᵢ₀</strong> immediately.',
      '<strong>Next tiles (j = 1 … 3):</strong> Loop over remaining <strong>Kⱼ, Vⱼ</strong> tiles, rescaling old <strong>Oᵢ</strong> by <code>e^(m_old - m_new)</code> whenever a larger max appears. Still zero <code>N×N</code> HBM writes!',
      '<strong>Done! Write Oᵢ once:</strong> Divide <strong>Oᵢ / ℓ</strong> once at the very end and write the finished <strong>Oᵢ</strong> tile back to HBM — the only attention write ever made.'
    ];

    const { wrap, foot, buttons } = createShell(
      root,
      'Inside 1 SM: Fused FlashAttention Loop (Tensor Cores + CUDA Cores)',
      [
        { id: 'play', label: 'Pause', active: true },
        { id: 'step', label: 'Next Step' },
        { id: 'reset', label: 'Reset' }
      ],
      stepNotes[0]
    );

    const { ctx, state } = setupCanvas(wrap);
    let playing = true;
    let step = 0;
    let timer = 0;
    const STEP_DUR = 2.0;

    function setStep(s) {
      step = ((s % stepNotes.length) + stepNotes.length) % stepNotes.length;
      timer = 0;
      foot.innerHTML = stepNotes[step];
    }

    buttons.play.addEventListener('click', () => {
      playing = !playing;
      buttons.play.textContent = playing ? 'Pause' : 'Play';
      buttons.play.classList.toggle('active', playing);
    });
    buttons.step.addEventListener('click', () => {
      playing = false;
      buttons.play.textContent = 'Play';
      buttons.play.classList.remove('active');
      setStep(step + 1);
    });
    buttons.reset.addEventListener('click', () => setStep(0));

    function box(x, y, w, h, title, sub, stroke, fill, textCol, mutedCol, glow) {
      ctx.save();
      if (glow) {
        ctx.shadowColor = stroke;
        ctx.shadowBlur = 14;
      }
      ctx.fillStyle = fill;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = glow ? 2.5 : 1.5;
      roundRect(ctx, x, y, w, h, 8);
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      ctx.textAlign = 'center';
      ctx.font = '700 11.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = textCol;
      ctx.fillText(title, x + w / 2, y + h / 2 - (sub ? 4 : -4));
      if (sub) {
        ctx.font = '500 10px Inter, system-ui, sans-serif';
        ctx.fillStyle = mutedCol;
        ctx.fillText(sub, x + w / 2, y + h / 2 + 12);
      }
    }

    function draw(dt) {
      if (playing) {
        timer += dt;
        if (timer >= STEP_DUR) setStep(step + 1);
      }
      const dark = isDarkTheme();
      const c = palette(dark);
      const { w, h } = state;

      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = c.bg;
      ctx.fillRect(0, 0, w, h);

      const pad = 18;
      // Left zone: HBM + L2
      const hbmW = Math.max(105, w * 0.16);
      const hbmX = pad;
      const hbmY = 44;
      const hbmH = h - 72;

      ctx.fillStyle = c.panel;
      ctx.strokeStyle = c.panelBorder;
      ctx.lineWidth = 1.5;
      roundRect(ctx, hbmX, hbmY, hbmW, hbmH, 10);
      ctx.fill();
      ctx.stroke();

      ctx.textAlign = 'center';
      ctx.font = '700 11px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText('HBM3 (80 GB)', hbmX + hbmW / 2, hbmY + 20);
      ctx.font = '500 9.5px Inter, system-ui, sans-serif';
      ctx.fillText('3.35 TB/s · slow', hbmX + hbmW / 2, hbmY + 34);

      const hbPad = 10;
      const hbW = hbmW - hbPad * 2;
      box(hbmX + hbPad, hbmY + 50, hbW, 44, 'Qᵢ tile', 'read once', step === 0 ? c.emerald : c.panelBorder, step === 0 ? c.emeraldSoft : c.subtle, c.text, c.muted, step === 0);
      box(hbmX + hbPad, hbmY + 106, hbW, 44, 'Kⱼ tile', 'streamed', (step === 1 || step === 4) ? c.amber : c.panelBorder, (step === 1 || step === 4) ? c.amberSoft : c.subtle, c.text, c.muted, step === 1 || step === 4);
      box(hbmX + hbPad, hbmY + 162, hbW, 44, 'Vⱼ tile', 'streamed', (step === 3 || step === 4) ? c.amber : c.panelBorder, (step === 3 || step === 4) ? c.amberSoft : c.subtle, c.text, c.muted, step === 3 || step === 4);
      box(hbmX + hbPad, hbmY + hbmH - 60, hbW, 44, 'Oᵢ output', 'written once', step === 5 ? c.emerald : c.panelBorder, step === 5 ? c.emeraldSoft : c.subtle, c.text, c.muted, step === 5);

      // Right zone: Inside 1 SM (On-Chip)
      const smX = hbmX + hbmW + Math.max(26, w * 0.045);
      const smW = w - smX - pad;
      const smY = hbmY;
      const smH = hbmH;

      ctx.fillStyle = c.panel;
      ctx.strokeStyle = c.cyan;
      ctx.lineWidth = 1.6;
      roundRect(ctx, smX, smY, smW, smH, 12);
      ctx.fill();
      ctx.stroke();

      ctx.textAlign = 'left';
      ctx.font = '700 11.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.cyan;
      ctx.fillText('Inside 1 SM (On-Chip SRAM + Registers — Zero N×N HBM Writes)', smX + 14, smY + 21);

      // Step pill top right
      ctx.textAlign = 'right';
      ctx.font = '700 10.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText(`Step ${step + 1} / ${stepNotes.length}`, smX + smW - 14, smY + 21);

      // Top row inside SM: Shared Memory staging
      const innerPad = 14;
      const sramY = smY + 38;
      const sramW = smW - innerPad * 2;
      ctx.fillStyle = dark ? 'rgba(56,189,248,0.06)' : 'rgba(2,132,199,0.05)';
      ctx.strokeStyle = c.panelBorder;
      ctx.lineWidth = 1.2;
      roundRect(ctx, smX + innerPad, sramY, sramW, 64, 8);
      ctx.fill();
      ctx.stroke();

      ctx.textAlign = 'left';
      ctx.font = '600 9.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText('Shared Memory (up to 228 KB/SM · XOR swizzled for ldmatrix)', smX + innerPad + 10, sramY + 15);

      const tW = (sramW - 44) / 3;
      box(smX + innerPad + 10, sramY + 22, tW, 34, 'Qᵢ (pinned)', '', step === 0 ? c.emerald : c.cyan, step === 0 ? c.emeraldSoft : c.cyanSoft, c.text, c.muted, false);
      box(smX + innerPad + 22 + tW, sramY + 22, tW, 34, step === 4 ? 'Kⱼ (j=1…3)' : 'K₀', '', (step === 1 || step === 4) ? c.amber : c.panelBorder, (step === 1 || step === 4) ? c.amberSoft : c.subtle, c.text, c.muted, step === 1 || step === 4);
      box(smX + innerPad + 34 + tW * 2, sramY + 22, tW, 34, step === 4 ? 'Vⱼ (j=1…3)' : 'V₀', '', (step === 3 || step === 4) ? c.amber : c.panelBorder, (step === 3 || step === 4) ? c.amberSoft : c.subtle, c.text, c.muted, step === 3 || step === 4);

      // Middle row: Tensor Cores + CUDA Cores / SFUs
      const midY = sramY + 84;
      const midH = 88;
      const halfW = (sramW - 14) / 2;

      const tcActive = step === 1 || step === 3 || step === 4;
      const cudaActive = step === 2 || step === 4 || step === 5;

      box(
        smX + innerPad,
        midY,
        halfW,
        midH,
        step === 1 ? 'Tensor Cores: Sᵢ₀ = QᵢK₀ᵀ' : step === 3 ? 'Tensor Cores: P̃ᵢ₀ · V₀' : step === 4 ? 'Tensor Cores: QᵢKⱼᵀ & P̃ᵢⱼVⱼ' : 'Tensor Cores',
        'mma.sync / wgmma · 989.4 TFLOP/s',
        tcActive ? c.cyan : c.panelBorder,
        tcActive ? c.cyanSoft : c.subtle,
        c.text,
        c.muted,
        tcActive
      );

      box(
        smX + innerPad + halfW + 14,
        midY,
        halfW,
        midH,
        step === 2 ? 'CUDA / SFU: Online Softmax' : step === 5 ? 'CUDA / SFU: Oᵢ ÷ ℓ_final' : 'CUDA Cores / SFUs',
        'scale, mask, max, exp, rescale',
        cudaActive ? c.amber : c.panelBorder,
        cudaActive ? c.amberSoft : c.subtle,
        c.text,
        c.muted,
        cudaActive
      );

      // Arrow between Tensor Cores and CUDA Cores
      if (step === 2 || step === 4) {
        drawArrow(ctx, smX + innerPad + halfW + 2, midY + midH * 0.36, smX + innerPad + halfW + 12, midY + midH * 0.36, c.cyan, 2);
      }
      if (step === 3 || step === 4) {
        drawArrow(ctx, smX + innerPad + halfW + 12, midY + midH * 0.68, smX + innerPad + halfW + 2, midY + midH * 0.68, c.amber, 2);
      }

      // Bottom row: FP32 Register Accumulator
      const regY = midY + midH + 18;
      const regH = smH - (regY - smY) - 16;
      const regActive = step === 3 || step === 4 || step === 5;
      box(
        smX + innerPad,
        regY,
        sramW,
        Math.max(46, regH),
        step === 0 ? 'FP32 Registers: Oᵢ = 0,  m = -∞,  ℓ = 0' : step === 5 ? 'FP32 Registers: Oᵢ = Õᵢ / ℓ → ready for HBM' : 'FP32 Registers: Oᵢ ← Oᵢ · e^(m_old − m_new) + P̃ᵢⱼVⱼ',
        'Running max (m) + running sum (ℓ) + partial Oᵢ stay on-chip the entire loop',
        regActive ? c.emerald : c.panelBorder,
        regActive ? c.emeraldSoft : c.subtle,
        c.text,
        c.muted,
        regActive
      );

      // Arrows across HBM <-> SM bus
      const busL = hbmX + hbmW + 2;
      const busR = smX - 2;
      if (step === 0) drawArrow(ctx, busL, hbmY + 72, busR, sramY + 38, c.emerald, 2.5);
      if (step === 1 || step === 4) drawArrow(ctx, busL, hbmY + 128, busR, sramY + 42, c.amber, 2.5);
      if (step === 3 || step === 4) drawArrow(ctx, busL, hbmY + 184, busR, sramY + 46, c.amber, 2.5);
      if (step === 5) drawArrow(ctx, busR, regY + Math.max(23, regH / 2), busL, hbmY + hbmH - 38, c.emerald, 2.5);

      // Bottom label
      ctx.textAlign = 'center';
      ctx.font = '600 10.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText('Matrix multiplies → Tensor Cores   ·   Softmax / mask / rescale → CUDA Cores & SFUs   ·   Sᵢⱼ & P̃ᵢⱼ discarded on-chip', w / 2, h - 10);
    }

    return draw;
  }

  /* =========================================================================
   * Scene 3: Online Softmax Step-by-Step (Exact Math on 2 Tiles)
   * ========================================================================= */
  function mountOnlineSoftmax(root) {
    // Concrete 1-row example split into two 2-element tiles
    const s1 = [1.0, 2.0], v1 = [10, 20];
    const s2 = [4.0, 0.0], v2 = [30, 40];

    const m1 = Math.max(...s1);
    const p1 = s1.map((x) => Math.exp(x - m1));
    const l1 = p1[0] + p1[1];
    const o1 = p1[0] * v1[0] + p1[1] * v1[1];

    const m2tile = Math.max(...s2);
    const m2 = Math.max(m1, m2tile);
    const alpha = Math.exp(m1 - m2);
    const p2 = s2.map((x) => Math.exp(x - m2));
    const l2 = alpha * l1 + p2[0] + p2[1];
    const o2 = alpha * o1 + p2[0] * v2[0] + p2[1] * v2[1];
    const oFinal = o2 / l2;

    // Exact full-row safe softmax
    const sAll = s1.concat(s2), vAll = v1.concat(v2);
    const mAll = Math.max(...sAll);
    const eAll = sAll.map((x) => Math.exp(x - mAll));
    const sumAll = eAll.reduce((a, b) => a + b, 0);
    const wAll = eAll.map((e) => e / sumAll);
    const exactO = wAll.reduce((a, w, i) => a + w * vAll[i], 0);

    const notes = {
      1: `<strong>Tile 1 (scores [1.0, 2.0]):</strong> Local max <code>m = 2.0</code>, running sum <code>ℓ = ${l1.toFixed(3)}</code>, unnormalized output <code>Õ = ${o1.toFixed(2)}</code>. No second pass needed yet.`,
      2: `<strong>Tile 2 arrives ([4.0, 0.0])!</strong> New max <code>m_new = 4.0 &gt; 2.0</code>. Rescale old <code>ℓ</code> and <code>Õ</code> by <code>α = e^(2−4) = ${alpha.toFixed(3)}</code>, then add Tile 2’s contribution.`,
      3: `<strong>Normalize once at the end:</strong> Divide <code>Õ / ℓ = ${o2.toFixed(2)} / ${l2.toFixed(3)} = ${oFinal.toFixed(2)}</code> — exact match to full-row safe softmax (<strong>${exactO.toFixed(2)}</strong>)!`
    };

    const { wrap, foot, buttons } = createShell(
      root,
      'Online Softmax in Action: 1 Row Split Across 2 Tiles (Zero Approximation)',
      [
        { id: 't1', label: '1. Tile 1', active: true },
        { id: 't2', label: '2. Tile 2 (+ Rescale)', cls: 'warn' },
        { id: 't3', label: '3. Final ÷ ℓ (Compare Exact)', cls: 'good' }
      ],
      notes[1]
    );

    const { ctx, state } = setupCanvas(wrap);
    let stage = 1;

    function setStage(s) {
      stage = s;
      buttons.t1.classList.toggle('active', s === 1);
      buttons.t2.classList.toggle('active', s === 2);
      buttons.t3.classList.toggle('active', s === 3);
      foot.innerHTML = notes[s];
    }

    buttons.t1.addEventListener('click', () => setStage(1));
    buttons.t2.addEventListener('click', () => setStage(2));
    buttons.t3.addEventListener('click', () => setStage(3));

    function card(x, y, w, h, title, val, sub, stroke, fill, c) {
      ctx.fillStyle = fill;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.6;
      roundRect(ctx, x, y, w, h, 8);
      ctx.fill();
      ctx.stroke();

      ctx.textAlign = 'center';
      ctx.font = '600 10.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText(title, x + w / 2, y + 18);

      ctx.font = '700 18px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.text;
      ctx.fillText(val, x + w / 2, y + 44);

      if (sub) {
        ctx.font = '500 9.5px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.muted;
        ctx.fillText(sub, x + w / 2, y + 61);
      }
    }

    function draw() {
      const dark = isDarkTheme();
      const c = palette(dark);
      const { w, h } = state;

      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = c.bg;
      ctx.fillRect(0, 0, w, h);

      const pad = 20;
      const gap = 12;

      // Top row: Input row split into Tile 1 and Tile 2
      ctx.textAlign = 'left';
      ctx.font = '700 11.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.text;
      ctx.fillText('Single Query Row — Scores S & Values V', pad, 24);

      const tileW = (w - pad * 2 - gap) / 2;
      const tileY = 34;
      const tileH = 74;

      // Tile 1 box
      ctx.fillStyle = stage === 1 ? c.cyanSoft : c.panel;
      ctx.strokeStyle = stage === 1 ? c.cyan : c.panelBorder;
      ctx.lineWidth = stage === 1 ? 2 : 1.2;
      roundRect(ctx, pad, tileY, tileW, tileH, 8);
      ctx.fill();
      ctx.stroke();

      ctx.textAlign = 'left';
      ctx.font = '700 11px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.cyan;
      ctx.fillText('Tile 1 (j = 0)', pad + 12, tileY + 19);
      ctx.font = '600 12px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.text;
      ctx.fillText('S = [ 1.0,  2.0 ]', pad + 12, tileY + 41);
      ctx.font = '500 11px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText('V = [  10,   20 ]   ·   local max = 2.0', pad + 12, tileY + 60);

      // Tile 2 box
      const t2x = pad + tileW + gap;
      ctx.fillStyle = stage === 2 ? c.amberSoft : c.panel;
      ctx.strokeStyle = stage === 2 ? c.amber : c.panelBorder;
      ctx.lineWidth = stage === 2 ? 2 : 1.2;
      roundRect(ctx, t2x, tileY, tileW, tileH, 8);
      ctx.fill();
      ctx.stroke();

      ctx.textAlign = 'left';
      ctx.font = '700 11px Inter, system-ui, sans-serif';
      ctx.fillStyle = stage >= 2 ? c.amber : c.muted;
      ctx.fillText(stage === 1 ? 'Tile 2 (not loaded yet)' : 'Tile 2 (j = 1) — New Max!', t2x + 12, tileY + 19);
      ctx.font = '600 12px Inter, system-ui, sans-serif';
      ctx.fillStyle = stage === 1 ? c.muted : c.text;
      ctx.fillText('S = [ 4.0,  0.0 ]', t2x + 12, tileY + 41);
      ctx.font = '500 11px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText('V = [  30,   40 ]   ·   local max = 4.0', t2x + 12, tileY + 60);

      // Middle row: Running Register State (m, l, O_tilde)
      const stY = tileY + tileH + 22;
      ctx.textAlign = 'left';
      ctx.font = '700 11.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.text;
      ctx.fillText('Running Register State (3 values per row)', pad, stY);

      const cardW = (w - pad * 2 - gap * 2) / 3;
      const cardY = stY + 10;
      const cardH = 72;

      const curM = stage === 1 ? m1 : m2;
      const curL = stage === 1 ? l1 : l2;
      const curO = stage === 1 ? o1 : o2;

      card(
        pad, cardY, cardW, cardH,
        'Running max (m)',
        curM.toFixed(1),
        stage === 1 ? 'max(1.0, 2.0)' : `max(2.0, 4.0) → α=${alpha.toFixed(3)}`,
        stage === 2 ? c.amber : c.cyan,
        stage === 2 ? c.amberSoft : c.cyanSoft,
        c
      );
      card(
        pad + cardW + gap, cardY, cardW, cardH,
        'Running sum (ℓ)',
        curL.toFixed(3),
        stage === 1 ? 'e⁻¹ + e⁰' : `${alpha.toFixed(3)}×${l1.toFixed(3)} + e⁰ + e⁻⁴`,
        c.violet,
        c.violetSoft,
        c
      );
      card(
        pad + (cardW + gap) * 2, cardY, cardW, cardH,
        'Unnormalized Õ',
        curO.toFixed(2),
        stage === 1 ? '0.368×10 + 1.000×20' : `${alpha.toFixed(3)}×${o1.toFixed(2)} + 30.73`,
        stage === 3 ? c.emerald : c.panelBorder,
        stage === 3 ? c.emeraldSoft : c.panel,
        c
      );

      // Bottom row: Formula / Exact Comparison Bar
      const botY = cardY + cardH + 22;
      const botH = h - botY - 16;

      ctx.fillStyle = stage === 3 ? c.emeraldSoft : c.panel;
      ctx.strokeStyle = stage === 3 ? c.emerald : c.panelBorder;
      ctx.lineWidth = stage === 3 ? 2 : 1.3;
      roundRect(ctx, pad, botY, w - pad * 2, Math.max(76, botH), 10);
      ctx.fill();
      ctx.stroke();

      if (stage === 1) {
        ctx.textAlign = 'center';
        ctx.font = '700 12.5px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.text;
        ctx.fillText('e^(1.0 − 2.0) = 0.368    ·    e^(2.0 − 2.0) = 1.000    ·    Õ₁ = 23.68', w / 2, botY + 32);
        ctx.font = '500 11px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.muted;
        ctx.fillText('Click “2. Tile 2 (+ Rescale)” above to see what happens when a bigger score (4.0) arrives.', w / 2, botY + 56);
      } else if (stage === 2) {
        ctx.textAlign = 'center';
        ctx.font = '700 12px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.amber;
        ctx.fillText(`Rescale factor α = e^(m_old − m_new) = e^(2.0 − 4.0) = ${alpha.toFixed(3)}`, w / 2, botY + 26);
        ctx.font = '600 11.5px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.text;
        ctx.fillText(`Old Õ (${o1.toFixed(2)}) × ${alpha.toFixed(3)} = ${(alpha * o1).toFixed(2)}   +   Tile 2 (${(p2[0] * v2[0] + p2[1] * v2[1]).toFixed(2)})   =   ${o2.toFixed(2)}`, w / 2, botY + 50);
        ctx.font = '500 10.5px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.muted;
        ctx.fillText('Both old and new terms now share the exact same denominator shift (m = 4.0).', w / 2, botY + 71);
      } else {
        const half = (w - pad * 2 - 20) / 2;
        ctx.textAlign = 'center';
        ctx.font = '700 11.5px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.emerald;
        ctx.fillText('Online Softmax (1 tiled pass)', pad + half / 2, botY + 26);
        ctx.font = '700 22px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.text;
        ctx.fillText(`O = ${oFinal.toFixed(4)}`, pad + half / 2, botY + 54);
        ctx.font = '500 10.5px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.muted;
        ctx.fillText(`${o2.toFixed(3)} ÷ ${l2.toFixed(4)}`, pad + half / 2, botY + 73);

        // Divider
        ctx.strokeStyle = c.emerald;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(w / 2, botY + 14);
        ctx.lineTo(w / 2, botY + Math.max(76, botH) - 14);
        ctx.stroke();

        ctx.font = '700 11.5px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.cyan;
        ctx.fillText('Full-Row Safe Softmax (exact)', w - pad - half / 2, botY + 26);
        ctx.font = '700 22px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.text;
        ctx.fillText(`O = ${exactO.toFixed(4)}`, w - pad - half / 2, botY + 54);
        ctx.font = '500 10.5px Inter, system-ui, sans-serif';
        ctx.fillStyle = c.muted;
        ctx.fillText(`weights: [${wAll.map((x) => x.toFixed(3)).join(', ')}]`, w - pad - half / 2, botY + 73);
      }
    }

    return draw;
  }

  /* =========================================================================
   * Scene 5: Tri Dao–Style Tile Traversal Across Q, K^T, Virtual (S/P), V, O
   * ========================================================================= */
  function mountTileTraversal(root) {
    const TILES = 4;
    let activeI = 2; // Outer loop Q_i (default row 2 so causal skipping & past tiles both show)
    let activeJ = 0; // Inner loop K_j^T, V_j
    let causal = true;
    let playing = true;
    let timer = 0;

    function maxJFor(i) {
      return causal ? i : TILES - 1;
    }

    const controls = [
      { id: 'q0', label: 'Q₀ (SM 0)' },
      { id: 'q1', label: 'Q₁ (SM 1)' },
      { id: 'q2', label: 'Q₂ (SM 2)' },
      { id: 'q3', label: 'Q₃ (SM 3)' },
      { id: 'causal', label: 'Causal: ON', variant: 'good' },
      { id: 'play', label: 'Pause' }
    ];

    const { wrap, buttons, foot } = createShell(
      root,
      'FlashAttention-2 Tile Traversal: Outer Loop (Qᵢ) × Inner Loop (Kⱼᵀ, Vⱼ)',
      controls,
      ''
    );

    const { ctx, state } = setupCanvas(wrap);

    function updateButtonsAndFoot() {
      for (let r = 0; r < TILES; r++) {
        buttons['q' + r].classList.toggle('active', activeI === r);
      }
      buttons.causal.textContent = causal ? 'Causal: ON' : 'Full (No Mask)';
      buttons.causal.classList.toggle('active', causal);
      buttons.play.textContent = playing ? 'Pause' : 'Play';
      buttons.play.classList.toggle('active', !playing);

      const maxJ = maxJFor(activeI);
      const totalSteps = maxJ + 1;
      const skipped = causal ? TILES - 1 - activeI : 0;
      foot.innerHTML =
        `<strong>SM ${activeI} owns Q<sub>${activeI}</sub> &amp; O<sub>${activeI}</sub></strong> — ` +
        `Inner step <strong>j = ${activeJ}</strong> (${activeJ + 1}/${totalSteps}): ` +
        `streams <strong>K<sub>${activeJ}</sub><sup>T</sup></strong> &amp; <strong>V<sub>${activeJ}</sub></strong> from HBM, ` +
        `computes <strong>S<sub>${activeI},${activeJ}</sub> → P̃<sub>${activeI},${activeJ}</sub></strong> on-chip, ` +
        `accumulates into <strong>O<sub>${activeI}</sub></strong> in FP32 registers, and discards S<sub>${activeI},${activeJ}</sub> immediately.` +
        (skipped > 0 ? ` <em>(${skipped} future tile${skipped > 1 ? 's' : ''} skipped via causal mask.)</em>` : '');
    }

    for (let r = 0; r < TILES; r++) {
      buttons['q' + r].addEventListener('click', () => {
        activeI = r;
        activeJ = 0;
        timer = 0;
        updateButtonsAndFoot();
      });
    }
    buttons.causal.addEventListener('click', () => {
      causal = !causal;
      if (activeJ > maxJFor(activeI)) activeJ = 0;
      timer = 0;
      updateButtonsAndFoot();
    });
    buttons.play.addEventListener('click', () => {
      playing = !playing;
      updateButtonsAndFoot();
    });

    updateButtonsAndFoot();

    function draw(dt) {
      if (playing) {
        timer += dt;
        if (timer >= 1.55) {
          timer = 0;
          const maxJ = maxJFor(activeI);
          activeJ = activeJ >= maxJ ? 0 : activeJ + 1;
          updateButtonsAndFoot();
        }
      }

      const dark = isDarkTheme();
      const c = palette(dark);
      const { w, h } = state;

      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = c.bg;
      ctx.fillRect(0, 0, w, h);

      // Responsive layout geometry:
      // [ Q (left) ]  ->  [ K^T (top) / Virtual S,P (4x4 grid) ]  ->  [ V (right-mid) ]  ->  [ O (far right) ]
      const padX = Math.max(14, Math.min(28, w * 0.03));
      const topY = 26;
      const gap = Math.max(14, Math.min(28, w * 0.032));

      const qW = Math.max(54, Math.min(82, w * 0.11));
      const vW = qW;
      const oW = qW;
      const ktH = 54;
      const gridAvailW = w - padX * 2 - qW - vW - oW - gap * 3;
      const gridAvailH = h - topY - ktH - 42;
      const gridSize = Math.max(148, Math.min(248, gridAvailW, gridAvailH));
      const totalUsedW = qW + vW + oW + gridSize + gap * 3;
      const startX = Math.round((w - totalUsedW) / 2);

      const qX = startX;
      const gridX = qX + qW + gap;
      const vX = gridX + gridSize + gap;
      const oX = vX + vW + gap;

      const ktY = topY + 14;
      const gridY = ktY + ktH + 22;
      const cell = gridSize / TILES;
      const cellPad = 3;

      // Section labels
      ctx.textAlign = 'center';
      ctx.font = '700 11.5px Inter, system-ui, sans-serif';

      ctx.fillStyle = c.cyan;
      ctx.fillText('Q (N × d)', qX + qW / 2, gridY - 9);

      ctx.fillStyle = c.amber;
      ctx.fillText('Kᵀ (d × N) — streams left → right (inner loop j)', gridX + gridSize / 2, ktY - 7);

      ctx.fillStyle = c.amber;
      ctx.fillText('V (N × d)', vX + vW / 2, gridY - 9);

      ctx.fillStyle = c.emerald;
      ctx.fillText('O (N × d)', oX + oW / 2, gridY - 9);

      // 1. Draw K^T (Top Row, 4 column tiles)
      for (let col = 0; col < TILES; col++) {
        const x = gridX + col * cell + cellPad;
        const y = ktY;
        const cw = cell - cellPad * 2;
        const isAct = col === activeJ;
        const isSkipped = causal && col > activeI;

        roundRect(ctx, x, y, cw, ktH, 6);
        ctx.fillStyle = isAct ? c.amberSoft : isSkipped ? c.subtle : c.panel;
        ctx.fill();
        ctx.lineWidth = isAct ? 2.2 : 1;
        ctx.strokeStyle = isAct ? c.amber : c.panelBorder;
        ctx.stroke();

        ctx.fillStyle = isAct ? c.amber : isSkipped ? c.muted : c.text;
        ctx.font = isAct ? '700 12px Inter, system-ui, sans-serif' : '600 11px Inter, system-ui, sans-serif';
        ctx.fillText(`K${col}ᵀ`, x + cw / 2, y + ktH / 2 + 4);
      }

      // 2. Draw Q (Left Column, 4 row tiles)
      for (let row = 0; row < TILES; row++) {
        const x = qX;
        const y = gridY + row * cell + cellPad;
        const ch = cell - cellPad * 2;
        const isAct = row === activeI;

        roundRect(ctx, x, y, qW, ch, 6);
        ctx.fillStyle = isAct ? c.cyanSoft : c.panel;
        ctx.fill();
        ctx.lineWidth = isAct ? 2.2 : 1;
        ctx.strokeStyle = isAct ? c.cyan : c.panelBorder;
        ctx.stroke();

        ctx.fillStyle = isAct ? c.cyan : c.text;
        ctx.font = isAct ? '700 12px Inter, system-ui, sans-serif' : '600 11px Inter, system-ui, sans-serif';
        ctx.fillText(`Q${row}`, x + qW / 2, y + ch / 2 + (isAct ? -2 : 4));
        if (isAct) {
          ctx.font = '600 9.5px Inter, system-ui, sans-serif';
          ctx.fillStyle = c.muted;
          ctx.fillText('pinned SRAM', x + qW / 2, y + ch / 2 + 12);
        }
      }

      // 3. Draw Virtual (N x N) Center Grid (S_ij / P_ij — never written to HBM)
      ctx.save();
      ctx.setLineDash([5, 4]);
      roundRect(ctx, gridX - 4, gridY - 4, gridSize + 8, gridSize + 8, 8);
      ctx.strokeStyle = c.panelBorder;
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.restore();

      for (let row = 0; row < TILES; row++) {
        for (let col = 0; col < TILES; col++) {
          const x = gridX + col * cell + cellPad;
          const y = gridY + row * cell + cellPad;
          const sz = cell - cellPad * 2;
          const isMaskSkipped = causal && col > row;
          const isCurrent = row === activeI && col === activeJ;
          const isPast = row === activeI && col < activeJ && !isMaskSkipped;

          roundRect(ctx, x, y, sz, sz, 6);
          if (isCurrent) {
            ctx.fillStyle = c.violetSoft;
            ctx.fill();
            ctx.lineWidth = 2.4;
            ctx.strokeStyle = c.violet;
            ctx.stroke();

            ctx.fillStyle = c.violet;
            ctx.font = '700 11px Inter, system-ui, sans-serif';
            ctx.fillText(`S${row},${col}`, x + sz / 2, y + sz / 2 - 2);
            ctx.font = '600 9.5px Inter, system-ui, sans-serif';
            ctx.fillStyle = c.text;
            ctx.fillText(`→ P̃${row},${col}`, x + sz / 2, y + sz / 2 + 11);
          } else if (isPast) {
            ctx.fillStyle = c.emeraldSoft;
            ctx.fill();
            ctx.save();
            ctx.setLineDash([3, 3]);
            ctx.lineWidth = 1.2;
            ctx.strokeStyle = c.emerald;
            ctx.stroke();
            ctx.restore();

            ctx.fillStyle = c.emerald;
            ctx.font = '600 9.5px Inter, system-ui, sans-serif';
            ctx.fillText('✓ fused', x + sz / 2, y + sz / 2 + 3);
          } else if (isMaskSkipped) {
            ctx.fillStyle = c.subtle;
            ctx.fill();
            ctx.lineWidth = 1;
            ctx.strokeStyle = c.grid;
            ctx.stroke();

            ctx.fillStyle = c.muted;
            ctx.font = '600 9.5px Inter, system-ui, sans-serif';
            ctx.fillText('-∞', x + sz / 2, y + sz / 2 + 3);
          } else {
            ctx.fillStyle = c.panel;
            ctx.fill();
            ctx.lineWidth = 1;
            ctx.strokeStyle = c.grid;
            ctx.stroke();
          }
        }
      }

      // Label under virtual grid
      ctx.font = '600 10.5px Inter, system-ui, sans-serif';
      ctx.fillStyle = c.muted;
      ctx.fillText('Virtual (N × N) tiles — computed in SRAM, never written to HBM', gridX + gridSize / 2, gridY + gridSize + 20);

      // 4. Draw V (Right-Middle Column, 4 row tiles — streams top -> bottom with j)
      for (let row = 0; row < TILES; row++) {
        const x = vX;
        const y = gridY + row * cell + cellPad;
        const ch = cell - cellPad * 2;
        const isAct = row === activeJ;
        const isSkipped = causal && row > activeI;

        roundRect(ctx, x, y, vW, ch, 6);
        ctx.fillStyle = isAct ? c.amberSoft : isSkipped ? c.subtle : c.panel;
        ctx.fill();
        ctx.lineWidth = isAct ? 2.2 : 1;
        ctx.strokeStyle = isAct ? c.amber : c.panelBorder;
        ctx.stroke();

        ctx.fillStyle = isAct ? c.amber : isSkipped ? c.muted : c.text;
        ctx.font = isAct ? '700 12px Inter, system-ui, sans-serif' : '600 11px Inter, system-ui, sans-serif';
        ctx.fillText(`V${row}`, x + vW / 2, y + ch / 2 + (isAct ? -2 : 4));
        if (isAct) {
          ctx.font = '600 9.5px Inter, system-ui, sans-serif';
          ctx.fillStyle = c.muted;
          ctx.fillText('from HBM', x + vW / 2, y + ch / 2 + 12);
        }
      }

      // 5. Draw O (Far-Right Column, 4 row tiles — accumulates row i in FP32 registers)
      for (let row = 0; row < TILES; row++) {
        const x = oX;
        const y = gridY + row * cell + cellPad;
        const ch = cell - cellPad * 2;
        const isAct = row === activeI;

        roundRect(ctx, x, y, oW, ch, 6);
        ctx.fillStyle = isAct ? c.emeraldSoft : c.panel;
        ctx.fill();
        ctx.lineWidth = isAct ? 2.2 : 1;
        ctx.strokeStyle = isAct ? c.emerald : c.panelBorder;
        ctx.stroke();

        ctx.fillStyle = isAct ? c.emerald : c.text;
        ctx.font = isAct ? '700 12px Inter, system-ui, sans-serif' : '600 11px Inter, system-ui, sans-serif';
        ctx.fillText(`O${row}`, x + oW / 2, y + ch / 2 + (isAct ? -2 : 4));
        if (isAct) {
          ctx.font = '600 9.5px Inter, system-ui, sans-serif';
          ctx.fillStyle = c.muted;
          ctx.fillText('FP32 regs', x + oW / 2, y + ch / 2 + 12);
        }
      }

      // 6. Active Dataflow Arrows:
      // Q_i -> S_ij
      const actCellX = gridX + activeJ * cell + cellPad;
      const actCellY = gridY + activeI * cell + cellPad;
      const actCellSz = cell - cellPad * 2;

      drawArrow(ctx, qX + qW + 2, actCellY + actCellSz / 2, actCellX - 2, actCellY + actCellSz / 2, c.cyan, 2.2);
      // K_j^T -> S_ij
      drawArrow(ctx, actCellX + actCellSz / 2, ktY + ktH + 2, actCellX + actCellSz / 2, actCellY - 2, c.amber, 2.2);
      // S_ij (P̃_ij) -> V_j
      const vActY = gridY + activeJ * cell + cellPad + (cell - cellPad * 2) / 2;
      drawArrow(ctx, actCellX + actCellSz + 2, actCellY + actCellSz / 2, vX - 2, vActY, c.violet, 2.0);
      // V_j -> O_i
      const oActY = gridY + activeI * cell + cellPad + (cell - cellPad * 2) / 2;
      drawArrow(ctx, vX + vW + 2, vActY, oX - 2, oActY, c.emerald, 2.2);
    }

    return draw;
  }

  /* =========================================================================
   * 3. Auto-Mount, Visibility Pause, & Theme Sync
   * ========================================================================= */
  const REGISTRY = {
    'transformer-block': mountTransformerBlock,
    'hbm-traffic': mountHbmTraffic,
    'tiled-sm-flow': mountTiledSmFlow,
    'online-softmax': mountOnlineSoftmax,
    'tile-traversal': mountTileTraversal
  };

  const instances = [];

  function init() {
    document.querySelectorAll('.fa-fig[data-scene]').forEach((el) => {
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
