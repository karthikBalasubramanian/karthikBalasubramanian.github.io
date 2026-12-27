/*!
 * floating-point-figs.js — Interactive Floating-Point Explorer (Sign, Window & Buckets).
 * Zero external dependencies. Auto-mounts onto:
 *   <div class="fp-fig" data-scene="window-buckets"></div>
 *   <div class="fp-fig" data-scene="float-converter"></div>
 * Syncs with Chirpy light/dark theme.
 */
(function () {
  'use strict';

  /* =========================================================================
   * 1. Scoped Styles
   * ========================================================================= */
  const STYLE_ID = 'fp-fig-styles';
  if (!document.getElementById(STYLE_ID)) {
    const style = document.createElement('style');
    style.id = STYLE_ID;
    style.textContent = `
      .fp-fig {
        margin: 1.5rem 0 1.85rem;
        border: 1px solid var(--main-border-color, #2a3446);
        border-radius: 0.85rem;
        overflow: hidden;
        background: var(--card-bg, #121824);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.14);
        font-family: 'Inter', 'Source Sans Pro', system-ui, -apple-system, sans-serif;
        color: var(--text-color, #cbd5e1);
      }
      .fp-fig * { box-sizing: border-box; }
      .fp-fig-head {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem 0.75rem;
        padding: 0.7rem 1rem;
        border-bottom: 1px solid var(--main-border-color, #2a3446);
        background: rgba(127, 142, 166, 0.08);
      }
      .fp-fig-title {
        font-size: 0.86rem;
        font-weight: 700;
        color: var(--heading-color, inherit);
        letter-spacing: -0.01em;
      }
      .fp-fig-controls {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.35rem;
      }
      .fp-btn {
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
      .fp-btn:hover { border-color: #0ea5e9; }
      .fp-btn.active {
        background: rgba(14, 165, 233, 0.16);
        border-color: #0284c7;
        color: #0369a1;
      }
      .fp-fig[data-theme="dark"] .fp-btn.active {
        color: #38bdf8;
        border-color: #38bdf8;
      }
      .fp-body {
        padding: 1rem;
      }

      /* Legend */
      .fp-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 0.85rem;
        font-size: 0.76rem;
        margin-bottom: 0.85rem;
        align-items: center;
      }
      .fp-legend-item {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        font-weight: 600;
      }
      .fp-dot {
        width: 10px;
        height: 10px;
        border-radius: 3px;
        display: inline-block;
      }
      .fp-dot.sign { background: #e11d48; }
      .fp-dot.exp  { background: #d97706; }
      .fp-dot.man  { background: #0284c7; }
      .fp-fig[data-theme="dark"] .fp-dot.sign { background: #fb7185; }
      .fp-fig[data-theme="dark"] .fp-dot.exp  { background: #fbbf24; }
      .fp-fig[data-theme="dark"] .fp-dot.man  { background: #38bdf8; }

      /* Bit cells */
      .fp-bits-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        margin: 0.5rem 0;
      }
      .fp-bit-group {
        display: inline-flex;
        flex-wrap: wrap;
        gap: 2px;
        padding: 2px;
        border-radius: 6px;
        background: rgba(127, 142, 166, 0.09);
      }
      .fp-bit {
        width: 21px;
        height: 26px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.78rem;
        font-weight: 700;
        border-radius: 4px;
        border: 1px solid transparent;
        user-select: none;
        transition: transform 0.08s, filter 0.12s;
      }
      .fp-bit.clickable { cursor: pointer; }
      .fp-bit.clickable:hover { transform: translateY(-1px); filter: brightness(1.15); }
      .fp-bit.sign {
        background: rgba(225, 29, 72, 0.14);
        border-color: rgba(225, 29, 72, 0.45);
        color: #be123c;
      }
      .fp-bit.exp {
        background: rgba(217, 119, 6, 0.15);
        border-color: rgba(217, 119, 6, 0.48);
        color: #b45309;
      }
      .fp-bit.man {
        background: rgba(2, 132, 199, 0.14);
        border-color: rgba(2, 132, 199, 0.45);
        color: #0369a1;
      }
      .fp-fig[data-theme="dark"] .fp-bit.sign {
        background: rgba(251, 113, 133, 0.16);
        border-color: rgba(251, 113, 133, 0.45);
        color: #fda4af;
      }
      .fp-fig[data-theme="dark"] .fp-bit.exp {
        background: rgba(251, 191, 36, 0.15);
        border-color: rgba(251, 191, 36, 0.42);
        color: #fcd34d;
      }
      .fp-fig[data-theme="dark"] .fp-bit.man {
        background: rgba(56, 189, 248, 0.15);
        border-color: rgba(56, 189, 248, 0.42);
        color: #7dd3fc;
      }

      /* Canvas container for window-buckets scene */
      .fp-canvas-wrap {
        width: 100%;
        height: 235px;
        position: relative;
        margin-bottom: 0.75rem;
      }
      .fp-canvas-wrap canvas {
        width: 100%;
        height: 100%;
        display: block;
      }
      .fp-summary-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.55rem;
        margin-top: 0.65rem;
      }
      .fp-stat {
        padding: 0.55rem 0.7rem;
        border-radius: 0.55rem;
        border: 1px solid var(--main-border-color, #2a3446);
        background: var(--main-bg, #0d121c);
      }
      .fp-stat-label {
        font-size: 0.69rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.72;
        margin-bottom: 0.15rem;
      }
      .fp-stat-val {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.86rem;
        font-weight: 700;
        color: var(--heading-color, inherit);
        word-break: break-word;
      }
      .fp-formula-bar {
        margin-top: 0.65rem;
        padding: 0.55rem 0.75rem;
        border-radius: 0.55rem;
        background: rgba(127, 142, 166, 0.09);
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.79rem;
        line-height: 1.45;
        overflow-x: auto;
      }

      /* Converter input bar */
      .fp-input-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.85rem;
      }
      .fp-input-wrap {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        flex: 1 1 200px;
      }
      .fp-input-wrap label {
        font-size: 0.8rem;
        font-weight: 700;
        white-space: nowrap;
      }
      .fp-num-input {
        width: 100%;
        max-width: 210px;
        padding: 0.42rem 0.65rem;
        border-radius: 0.5rem;
        border: 1px solid var(--main-border-color, #334361);
        background: var(--main-bg, #0d121c);
        color: var(--heading-color, inherit);
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.95rem;
        font-weight: 700;
        outline: none;
      }
      .fp-num-input:focus {
        border-color: #0ea5e9;
        box-shadow: 0 0 0 2px rgba(14, 165, 233, 0.22);
      }
      .fp-presets {
        display: flex;
        flex-wrap: wrap;
        gap: 0.3rem;
        align-items: center;
      }
      .fp-presets-label {
        font-size: 0.73rem;
        opacity: 0.75;
        margin-right: 0.15rem;
      }

      /* Format cards inside converter */
      .fp-cards {
        display: flex;
        flex-direction: column;
        gap: 0.75rem;
      }
      .fp-card {
        border: 1px solid var(--main-border-color, #2a3446);
        border-radius: 0.65rem;
        padding: 0.75rem 0.9rem;
        background: var(--main-bg, #0d121c);
      }
      .fp-card-top {
        display: flex;
        flex-wrap: wrap;
        align-items: baseline;
        justify-content: space-between;
        gap: 0.35rem 0.75rem;
        margin-bottom: 0.35rem;
      }
      .fp-card-name {
        font-size: 0.88rem;
        font-weight: 700;
        color: var(--heading-color, inherit);
      }
      .fp-card-spec {
        font-size: 0.73rem;
        opacity: 0.75;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      }
      .fp-card-metrics {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem 1rem;
        font-size: 0.77rem;
        margin-top: 0.45rem;
        align-items: center;
      }
      .fp-metric strong {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        color: var(--heading-color, inherit);
      }
      .fp-badge {
        display: inline-block;
        font-size: 0.7rem;
        font-weight: 700;
        padding: 0.12rem 0.48rem;
        border-radius: 999px;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      }
      .fp-badge.ok {
        background: rgba(16, 185, 129, 0.15);
        color: #059669;
      }
      .fp-badge.warn {
        background: rgba(245, 158, 11, 0.16);
        color: #b45309;
      }
      .fp-badge.bad {
        background: rgba(239, 68, 68, 0.15);
        color: #dc2626;
      }
      .fp-fig[data-theme="dark"] .fp-badge.ok { color: #34d399; }
      .fp-fig[data-theme="dark"] .fp-badge.warn { color: #fbbf24; }
      .fp-fig[data-theme="dark"] .fp-badge.bad { color: #f87171; }

      .fp-nvfp4-box {
        margin-top: 0.6rem;
        padding: 0.6rem 0.75rem;
        border-radius: 0.55rem;
        border: 1px dashed var(--main-border-color, #334361);
        background: rgba(14, 165, 233, 0.06);
        font-size: 0.77rem;
      }
      .fp-nvfp4-head {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.4rem;
        margin-bottom: 0.35rem;
      }
      .fp-nvfp4-title {
        font-weight: 700;
        color: var(--heading-color, inherit);
      }
      .fp-nvfp4-ctrl {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
      }
      .fp-small-input {
        width: 82px;
        padding: 0.2rem 0.4rem;
        border-radius: 0.35rem;
        border: 1px solid var(--main-border-color, #334361);
        background: var(--card-bg, #121824);
        color: var(--heading-color, inherit);
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.76rem;
        font-weight: 700;
      }
      .fp-hint {
        font-size: 0.73rem;
        opacity: 0.75;
        margin-top: 0.6rem;
      }
      .fp-reset-link {
        background: none;
        border: none;
        color: #0284c7;
        font-size: 0.72rem;
        font-weight: 700;
        cursor: pointer;
        padding: 0;
        text-decoration: underline;
      }
      .fp-fig[data-theme="dark"] .fp-reset-link { color: #38bdf8; }
    `;
    document.head.appendChild(style);
  }

  /* =========================================================================
   * 2. Theme Sync (Chirpy Light/Dark)
   * ========================================================================= */
  function detectTheme() {
    const mode = document.documentElement.getAttribute('data-mode');
    if (mode === 'dark' || mode === 'light') return mode;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
      ? 'dark'
      : 'light';
  }

  const themedRoots = new Set();
  const themeCallbacks = new Set();
  function syncThemes() {
    const theme = detectTheme();
    themedRoots.forEach((el) => el.setAttribute('data-theme', theme));
    themeCallbacks.forEach((cb) => cb(theme));
  }
  const obs = new MutationObserver(syncThemes);
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-mode'] });
  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    if (mq.addEventListener) mq.addEventListener('change', syncThemes);
  }

  /* =========================================================================
   * 3. Exact Floating-Point Math Engine
   * ========================================================================= */
  const FORMATS = [
    {
      id: 'fp32',
      name: 'FP32 (IEEE 754 Single)',
      shortName: 'FP32',
      bits: 32,
      eBits: 8,
      mBits: 23,
      bias: 127,
      hasInf: true,
      hasNaN: true,
      maxFinite: 3.4028234663852886e38,
    },
    {
      id: 'bf16',
      name: 'BF16 (Brain Float 16)',
      shortName: 'BF16',
      bits: 16,
      eBits: 8,
      mBits: 7,
      bias: 127,
      hasInf: true,
      hasNaN: true,
      maxFinite: 3.3895313892515355e38,
    },
    {
      id: 'fp8_e4m3',
      name: 'FP8 (E4M3 — OCP / ML)',
      shortName: 'FP8 E4M3',
      bits: 8,
      eBits: 4,
      mBits: 3,
      bias: 7,
      hasInf: false, // E4M3 trades Inf for extra finite range up to 448; only S.1111.111 is NaN
      hasNaN: true,
      maxFinite: 448,
    },
    {
      id: 'fp8_e5m2',
      name: 'FP8 (E5M2 — IEEE-style)',
      shortName: 'FP8 E5M2',
      bits: 8,
      eBits: 5,
      mBits: 2,
      bias: 15,
      hasInf: true,
      hasNaN: true,
      maxFinite: 57344,
    },
    {
      id: 'fp4_e2m1',
      name: 'FP4 (E2M1 — NVFP4 Element)',
      shortName: 'FP4 E2M1',
      bits: 4,
      eBits: 2,
      mBits: 1,
      bias: 1,
      hasInf: false, // OCP MXFP4 / NVIDIA NVFP4 E2M1: all 16 bit patterns are finite
      hasNaN: false,
      maxFinite: 6.0,
    },
  ];

  function padBin(n, width) {
    return (n >>> 0).toString(2).padStart(width, '0');
  }

  function bitsToHex(bitStr) {
    const hexLen = Math.ceil(bitStr.length / 4);
    const val = parseInt(bitStr, 2) >>> 0;
    return '0x' + val.toString(16).toUpperCase().padStart(hexLen, '0');
  }

  // Decode any format from (s, eVal, mVal)
  function decodeBits(fmt, s, eVal, mVal) {
    const maxE = (1 << fmt.eBits) - 1;
    const maxM = (1 << fmt.mBits) - 1;
    const sign = s ? -1 : 1;

    if (fmt.hasInf && eVal === maxE) {
      if (mVal === 0) {
        return {
          value: sign * Infinity,
          kind: 'inf',
          windowText: sign < 0 ? '-∞' : '+∞',
          bucketText: 'Infinity',
          step: NaN,
          expUnbiased: null,
        };
      }
      return {
        value: NaN,
        kind: 'nan',
        windowText: 'NaN',
        bucketText: 'Not a Number',
        step: NaN,
        expUnbiased: null,
      };
    }

    if (!fmt.hasInf && fmt.hasNaN && eVal === maxE && mVal === maxM) {
      return {
        value: NaN,
        kind: 'nan',
        windowText: 'NaN',
        bucketText: 'Not a Number (E4M3)',
        step: NaN,
        expUnbiased: null,
      };
    }

    const totalBuckets = Math.pow(2, fmt.mBits);

    if (eVal === 0) {
      const expUnbiased = 1 - fmt.bias;
      const scale = Math.pow(2, expUnbiased);
      const val = sign * (mVal / totalBuckets) * scale;
      const step = scale / totalBuckets;
      return {
        value: val,
        kind: mVal === 0 ? 'zero' : 'subnormal',
        windowText: mVal === 0
          ? (s ? '-0 (Zero)' : '+0 (Zero)')
          : `Subnormal [0, 2^${expUnbiased})`,
        bucketText: mVal === 0 ? '0' : `${mVal} / ${totalBuckets}`,
        step,
        expUnbiased,
      };
    }

    const expUnbiased = eVal - fmt.bias;
    const winStart = Math.pow(2, expUnbiased);
    const winEnd = Math.pow(2, expUnbiased + 1);
    const val = sign * winStart * (1 + mVal / totalBuckets);
    const step = winStart / totalBuckets;

    return {
      value: val,
      kind: 'normal',
      windowText: `[${formatCompactPow2(winStart, expUnbiased)}, ${formatCompactPow2(winEnd, expUnbiased + 1)})`,
      bucketText: `${mVal.toLocaleString()} / ${totalBuckets.toLocaleString()}`,
      step,
      expUnbiased,
      winStart,
      winEnd,
    };
  }

  function formatCompactPow2(val, exp) {
    if (exp >= -3 && exp <= 10) {
      return String(val);
    }
    return `2^${exp}`;
  }

  // Encode JS number to FP32 using DataView
  function encodeFP32(x) {
    const buf = new ArrayBuffer(4);
    const view = new DataView(buf);
    view.setFloat32(0, x, false);
    const u32 = view.getUint32(0, false);
    const s = (u32 >>> 31) & 1;
    const eVal = (u32 >>> 23) & 0xff;
    const mVal = u32 & 0x7fffff;
    return { s, eVal, mVal };
  }

  // Encode JS number to BF16 (round-to-nearest-even from FP32)
  function encodeBF16(x) {
    if (Number.isNaN(x)) return { s: 0, eVal: 0xff, mVal: 0x40 };
    const buf = new ArrayBuffer(4);
    const view = new DataView(buf);
    view.setFloat32(0, x, false);
    const u32 = view.getUint32(0, false);
    const exp32 = (u32 >>> 23) & 0xff;
    let u16;
    if (exp32 === 0xff) {
      // Inf or NaN
      u16 = (u32 >>> 16) & 0xffff;
      if ((u32 & 0x7fffff) !== 0 && (u16 & 0x7f) === 0) u16 |= 1;
    } else {
      const roundingBias = 0x7fff + ((u32 >>> 16) & 1);
      u16 = ((u32 + roundingBias) >>> 16) & 0xffff;
    }
    const s = (u16 >>> 15) & 1;
    const eVal = (u16 >>> 7) & 0xff;
    const mVal = u16 & 0x7f;
    return { s, eVal, mVal };
  }

  // Exact round-to-nearest-even encoder for small formats (FP8 E4M3, FP8 E5M2, FP4 E2M1)
  function encodeSmallFormat(fmt, x) {
    const maxE = (1 << fmt.eBits) - 1;
    const maxM = (1 << fmt.mBits) - 1;

    if (Number.isNaN(x)) {
      if (fmt.hasNaN) return { s: 0, eVal: maxE, mVal: maxM };
      return { s: 0, eVal: 0, mVal: 0 };
    }

    const s = (x < 0 || Object.is(x, -0)) ? 1 : 0;
    const absX = Math.abs(x);

    if (!Number.isFinite(x)) {
      if (fmt.hasInf) return { s, eVal: maxE, mVal: 0 };
      // Saturate to max finite for formats without Inf (E4M3 / E2M1)
      return { s, eVal: maxE, mVal: fmt.hasNaN ? maxM - 1 : maxM };
    }

    if (absX === 0) return { s, eVal: 0, mVal: 0 };

    // Overflow check for formats with Infinity
    if (fmt.hasInf) {
      // Overflow threshold is maxFinite + 0.5 * ULP(maxFinite)
      const topExp = (maxE - 1) - fmt.bias;
      const topUlp = Math.pow(2, topExp - fmt.mBits);
      if (absX >= fmt.maxFinite + 0.5 * topUlp) {
        return { s, eVal: maxE, mVal: 0 };
      }
    }

    // Brute-force exact search across all finite non-negative representable patterns
    // (at most 128 patterns for FP8, 8 for FP4 — instantaneous and 100% exact)
    let bestE = 0;
    let bestM = 0;
    let bestErr = Infinity;

    for (let e = 0; e <= maxE; e++) {
      for (let m = 0; m <= maxM; m++) {
        if (fmt.hasInf && e === maxE) continue;
        if (!fmt.hasInf && fmt.hasNaN && e === maxE && m === maxM) continue;
        const d = decodeBits(fmt, 0, e, m);
        const err = Math.abs(d.value - absX);
        if (err < bestErr) {
          bestErr = err;
          bestE = e;
          bestM = m;
        } else if (err === bestErr) {
          // Tie-break to even LSB of mantissa
          if ((m & 1) === 0 && (bestM & 1) === 1) {
            bestE = e;
            bestM = m;
          }
        }
      }
    }
    return { s, eVal: bestE, mVal: bestM };
  }

  function encodeFormat(fmt, x) {
    if (fmt.id === 'fp32') return encodeFP32(x);
    if (fmt.id === 'bf16') return encodeBF16(x);
    return encodeSmallFormat(fmt, x);
  }

  function formatNumberSmart(v) {
    if (Number.isNaN(v)) return 'NaN';
    if (!Number.isFinite(v)) return v > 0 ? '+Infinity' : '-Infinity';
    if (Object.is(v, -0)) return '-0';
    if (v === 0) return '0';
    const abs = Math.abs(v);
    if (abs >= 1e7 || abs < 1e-4) {
      return v.toExponential(6).replace(/\.?0+e/, 'e');
    }
    // Keep up to 9 significant decimal places without noisy trailing zeros
    const s = Number(v.toPrecision(10)).toString();
    return s;
  }

  function formatStep(step) {
    if (!Number.isFinite(step)) return '—';
    if (step >= 0.001 && step <= 10000) return Number(step.toPrecision(4)).toString();
    return step.toExponential(2);
  }

  /* =========================================================================
   * 4. Scene 1: Window & Buckets Number-Line Visualizer (for 3.14)
   * ========================================================================= */
  function mountWindowBuckets(root) {
    const TARGET = 3.14;
    let activeId = 'fp8_e4m3';

    root.innerHTML = `
      <div class="fp-fig-head">
        <div class="fp-fig-title">Zooming into 3.14: Sign, Window [2, 4), and Buckets</div>
        <div class="fp-fig-controls" role="tablist" aria-label="Floating point format">
          ${FORMATS.map((f) => `<button class="fp-btn${f.id === activeId ? ' active' : ''}" data-fmt="${f.id}">${f.shortName}</button>`).join('')}
        </div>
      </div>
      <div class="fp-body">
        <div class="fp-legend">
          <span class="fp-legend-item"><span class="fp-dot sign"></span>Sign (1 bit)</span>
          <span class="fp-legend-item"><span class="fp-dot exp"></span>Window / Exponent</span>
          <span class="fp-legend-item"><span class="fp-dot man"></span>Buckets / Mantissa</span>
        </div>
        <div class="fp-canvas-wrap"><canvas></canvas></div>
        <div class="fp-bits-row" data-role="bits"></div>
        <div class="fp-summary-grid" data-role="stats"></div>
        <div class="fp-formula-bar" data-role="formula"></div>
      </div>
    `;

    const canvas = root.querySelector('canvas');
    const bitsEl = root.querySelector('[data-role="bits"]');
    const statsEl = root.querySelector('[data-role="stats"]');
    const formulaEl = root.querySelector('[data-role="formula"]');
    const btns = root.querySelectorAll('.fp-btn');

    function drawCanvas(fmt, enc, dec) {
      const rect = canvas.parentElement.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(300, Math.floor(rect.width));
      const H = Math.max(210, Math.floor(rect.height));
      canvas.width = W * dpr;
      canvas.height = H * dpr;
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const isDark = detectTheme() === 'dark';
      const fg = isDark ? '#e2e8f0' : '#1e293b';
      const muted = isDark ? '#94a3b8' : '#64748b';
      const track = isDark ? '#1e293b' : '#e2e8f0';
      const amber = isDark ? '#fbbf24' : '#d97706';
      const amberFill = isDark ? 'rgba(251, 191, 36, 0.22)' : 'rgba(217, 119, 6, 0.16)';
      const cyan = isDark ? '#38bdf8' : '#0284c7';
      const rose = isDark ? '#fb7185' : '#e11d48';
      const emerald = isDark ? '#34d399' : '#059669';

      ctx.clearRect(0, 0, W, H);
      const padX = 28;
      const usableW = W - padX * 2;

      // --- TOP TIER: Power-of-2 Windows ---
      const topY = 44;
      const winBounds = [0.5, 1, 2, 4, 8];
      const segW = usableW / (winBounds.length - 1);

      ctx.font = '700 11px Inter, system-ui, sans-serif';
      ctx.fillStyle = muted;
      ctx.textAlign = 'left';
      ctx.fillText('1. PICK THE WINDOW (Power-of-2 octave containing 3.14)', padX, 18);

      // Highlight [2, 4) which is segment index 2
      const winX1 = padX + segW * 2;
      const winX2 = padX + segW * 3;
      ctx.fillStyle = amberFill;
      ctx.fillRect(winX1, topY - 14, segW, 28);
      ctx.strokeStyle = amber;
      ctx.lineWidth = 2;
      ctx.strokeRect(winX1, topY - 14, segW, 28);

      // Baseline
      ctx.strokeStyle = track;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(padX, topY);
      ctx.lineTo(padX + usableW, topY);
      ctx.stroke();

      winBounds.forEach((b, i) => {
        const x = padX + i * segW;
        ctx.strokeStyle = (i === 2 || i === 3) ? amber : muted;
        ctx.lineWidth = (i === 2 || i === 3) ? 2 : 1.5;
        ctx.beginPath();
        ctx.moveTo(x, topY - 9);
        ctx.lineTo(x, topY + 9);
        ctx.stroke();

        ctx.fillStyle = (i === 2 || i === 3) ? amber : muted;
        ctx.font = '700 11px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(String(b), x, topY + 24);
      });

      // Target 3.14 dot in top bar
      const topTargetX = winX1 + ((TARGET - 2) / 2) * segW;
      ctx.fillStyle = rose;
      ctx.beginPath();
      ctx.arc(topTargetX, topY, 4.5, 0, Math.PI * 2);
      ctx.fill();

      // Zoom trapezoid lines connecting [2, 4) to bottom bar
      const botY = 160;
      ctx.strokeStyle = isDark ? 'rgba(251, 191, 36, 0.35)' : 'rgba(217, 119, 6, 0.32)';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(winX1, topY + 14);
      ctx.lineTo(padX, botY - 22);
      ctx.moveTo(winX2, topY + 14);
      ctx.lineTo(padX + usableW, botY - 22);
      ctx.stroke();
      ctx.setLineDash([]);

      // --- BOTTOM TIER: Buckets inside [2, 4) ---
      const totalBuckets = Math.pow(2, fmt.mBits);
      ctx.font = '700 11px Inter, system-ui, sans-serif';
      ctx.fillStyle = muted;
      ctx.textAlign = 'left';
      ctx.fillText(
        `2. SLICE [2, 4) INTO ${totalBuckets.toLocaleString()} BUCKETS (${fmt.mBits} mantissa bit${fmt.mBits === 1 ? '' : 's'}, step = ${formatStep(dec.step)})`,
        padX,
        118
      );

      // Bar background
      ctx.fillStyle = track;
      ctx.fillRect(padX, botY - 10, usableW, 20);

      // Draw bucket ticks
      if (totalBuckets <= 128) {
        const stepPx = usableW / totalBuckets;
        for (let i = 0; i <= totalBuckets; i++) {
          const x = padX + i * stepPx;
          const isChosen = i === enc.mVal;
          ctx.strokeStyle = isChosen ? emerald : cyan;
          ctx.lineWidth = isChosen ? 2.5 : (totalBuckets <= 16 ? 1.5 : 0.8);
          const tickH = isChosen ? 18 : (totalBuckets <= 16 ? 13 : 9);
          ctx.beginPath();
          ctx.moveTo(x, botY - tickH);
          ctx.lineTo(x, botY + tickH);
          ctx.stroke();

          if (totalBuckets <= 8 && i < totalBuckets) {
            const val = 2 + (i / totalBuckets) * 2;
            ctx.fillStyle = isChosen ? emerald : muted;
            ctx.font = `${isChosen ? '700' : '500'} 10.5px ui-monospace, Menlo, monospace`;
            ctx.textAlign = 'center';
            ctx.fillText(val.toFixed(totalBuckets === 8 ? 2 : 1), x, botY + 30);
          }
        }
        // Always label right endpoint 4.0
        if (totalBuckets <= 8) {
          ctx.fillStyle = muted;
          ctx.font = '500 10.5px ui-monospace, Menlo, monospace';
          ctx.textAlign = 'center';
          ctx.fillText('4.0', padX + usableW, botY + 30);
        } else {
          ctx.fillStyle = muted;
          ctx.font = '600 10.5px ui-monospace, Menlo, monospace';
          ctx.textAlign = 'left';
          ctx.fillText('2.0', padX, botY + 29);
          ctx.textAlign = 'right';
          ctx.fillText('4.0', padX + usableW, botY + 29);
        }
      } else {
        // FP32: 8,388,608 buckets -> render continuous dense gradient bar
        const grad = ctx.createLinearGradient(padX, 0, padX + usableW, 0);
        grad.addColorStop(0, isDark ? 'rgba(56,189,248,0.45)' : 'rgba(2,132,199,0.35)');
        grad.addColorStop(0.5, isDark ? 'rgba(56,189,248,0.75)' : 'rgba(2,132,199,0.65)');
        grad.addColorStop(1, isDark ? 'rgba(56,189,248,0.45)' : 'rgba(2,132,199,0.35)');
        ctx.fillStyle = grad;
        ctx.fillRect(padX, botY - 8, usableW, 16);

        ctx.fillStyle = muted;
        ctx.font = '600 10.5px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'left';
        ctx.fillText('2.0', padX, botY + 29);
        ctx.textAlign = 'center';
        ctx.fillText('8,388,608 microscopic buckets (too dense to draw!)', padX + usableW / 2, botY + 29);
        ctx.textAlign = 'right';
        ctx.fillText('4.0', padX + usableW, botY + 29);
      }

      // Draw exact 3.14 marker and snapped bucket marker
      const exactX = padX + ((TARGET - 2) / 2) * usableW;
      const snappedX = padX + ((dec.value - 2) / 2) * usableW;

      // Rounding arrow if visible distance
      if (Math.abs(snappedX - exactX) > 4) {
        ctx.strokeStyle = emerald;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(exactX, botY - 26);
        ctx.lineTo(snappedX, botY - 26);
        ctx.stroke();
      }

      // Exact 3.14 dot
      ctx.fillStyle = rose;
      ctx.beginPath();
      ctx.arc(exactX, botY, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = '700 11px ui-monospace, Menlo, monospace';
      ctx.textAlign = exactX > snappedX ? 'left' : 'right';
      const exactLabelX = Math.abs(snappedX - exactX) < 35 ? exactX - 10 : exactX;
      ctx.fillText('exact 3.14', exactLabelX, botY - 31);

      // Snapped bucket marker
      ctx.fillStyle = emerald;
      ctx.beginPath();
      ctx.arc(snappedX, botY, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.textAlign = snappedX >= exactX ? 'left' : 'right';
      const snapLabelX = Math.abs(snappedX - exactX) < 35 ? snappedX + 10 : snappedX;
      ctx.fillText(`stored ${formatNumberSmart(dec.value)}`, snapLabelX, botY - 14);
    }

    function render() {
      const fmt = FORMATS.find((f) => f.id === activeId);
      const enc = encodeFormat(fmt, TARGET);
      const dec = decodeBits(fmt, enc.s, enc.eVal, enc.mVal);
      const err = dec.value - TARGET;
      const relPct = (Math.abs(err) / TARGET) * 100;

      const sStr = String(enc.s);
      const eStr = padBin(enc.eVal, fmt.eBits);
      const mStr = padBin(enc.mVal, fmt.mBits);

      bitsEl.innerHTML = `
        <div class="fp-bit-group" title="Sign bit">${sStr.split('').map((b) => `<span class="fp-bit sign">${b}</span>`).join('')}</div>
        <div class="fp-bit-group" title="Window (Exponent) bits">${eStr.split('').map((b) => `<span class="fp-bit exp">${b}</span>`).join('')}</div>
        <div class="fp-bit-group" title="Bucket (Mantissa) bits">${mStr.split('').map((b) => `<span class="fp-bit man">${b}</span>`).join('')}</div>
      `;

      statsEl.innerHTML = `
        <div class="fp-stat">
          <div class="fp-stat-label">Window (Exponent)</div>
          <div class="fp-stat-val">[2, 4) · e=${enc.eVal} (bias ${fmt.bias})</div>
        </div>
        <div class="fp-stat">
          <div class="fp-stat-label">Bucket (Mantissa)</div>
          <div class="fp-stat-val">${dec.bucketText}</div>
        </div>
        <div class="fp-stat">
          <div class="fp-stat-label">Stored Value</div>
          <div class="fp-stat-val">${formatNumberSmart(dec.value)}</div>
        </div>
        <div class="fp-stat">
          <div class="fp-stat-label">Rounding Error</div>
          <div class="fp-stat-val">${err >= 0 ? '+' : ''}${formatNumberSmart(err)} (${relPct < 0.001 ? '<0.001' : relPct.toFixed(2)}%)</div>
        </div>
      `;

      const totalBuckets = Math.pow(2, fmt.mBits);
      formulaEl.textContent =
        `value = (+1) × 2^(${enc.eVal} − ${fmt.bias}) × (1 + ${enc.mVal.toLocaleString()} / ${totalBuckets.toLocaleString()}) = 2 × (1 + ${(enc.mVal / totalBuckets).toFixed(fmt.mBits <= 3 ? 3 : 6)}) = ${formatNumberSmart(dec.value)}`;

      drawCanvas(fmt, enc, dec);
    }

    btns.forEach((btn) => {
      btn.addEventListener('click', () => {
        activeId = btn.dataset.fmt;
        btns.forEach((b) => b.classList.toggle('active', b.dataset.fmt === activeId));
        render();
      });
    });

    themeCallbacks.add(render);
    window.addEventListener('resize', render);
    render();
  }

  /* =========================================================================
   * 5. Scene 2: Full Interactive Float-to-Bits Converter + Bit Flipper
   * ========================================================================= */
  function mountFloatConverter(root) {
    const PRESETS = [
      { label: '3.14', val: '3.14' },
      { label: '-0.1', val: '-0.1' },
      { label: '0.15625', val: '0.15625' },
      { label: '42.5', val: '42.5' },
      { label: '500', val: '500' },
      { label: '0.0001', val: '0.0001' },
    ];

    let inputValue = 3.14;
    let customAmax = null; // null means auto (= max(|inputValue|, 6) if > 6, else |inputValue|)
    // Store per-format bit arrays so users can click any bit to flip it
    const state = {};

    function resetAllBitsFromInput() {
      FORMATS.forEach((fmt) => {
        const enc = encodeFormat(fmt, inputValue);
        const bitStr = String(enc.s) + padBin(enc.eVal, fmt.eBits) + padBin(enc.mVal, fmt.mBits);
        state[fmt.id] = {
          bits: bitStr.split('').map(Number),
          modified: false,
        };
      });
    }

    resetAllBitsFromInput();

    root.innerHTML = `
      <div class="fp-fig-head">
        <div class="fp-fig-title">Interactive Float-to-Bits Converter (FP32 · BF16 · FP8 · NVFP4)</div>
      </div>
      <div class="fp-body">
        <div class="fp-input-bar">
          <div class="fp-input-wrap">
            <label for="fp-user-num">Number:</label>
            <input id="fp-user-num" class="fp-num-input" type="text" value="3.14" inputmode="decimal" aria-label="Floating point number" />
          </div>
          <div class="fp-presets">
            <span class="fp-presets-label">Try:</span>
            ${PRESETS.map((p) => `<button class="fp-btn" data-preset="${p.val}">${p.label}</button>`).join('')}
          </div>
        </div>
        <div class="fp-legend">
          <span class="fp-legend-item"><span class="fp-dot sign"></span>Sign</span>
          <span class="fp-legend-item"><span class="fp-dot exp"></span>Window (Exponent)</span>
          <span class="fp-legend-item"><span class="fp-dot man"></span>Buckets (Mantissa)</span>
          <span style="opacity:0.7;font-size:0.74rem;">· Click any bit below to flip it</span>
        </div>
        <div class="fp-cards" data-role="cards"></div>
      </div>
    `;

    const inputEl = root.querySelector('#fp-user-num');
    const cardsEl = root.querySelector('[data-role="cards"]');

    function parseBitsState(fmt, bitsArr) {
      const s = bitsArr[0];
      let eVal = 0;
      for (let i = 0; i < fmt.eBits; i++) {
        eVal = (eVal << 1) | bitsArr[1 + i];
      }
      let mVal = 0;
      for (let i = 0; i < fmt.mBits; i++) {
        mVal = (mVal << 1) | bitsArr[1 + fmt.eBits + i];
      }
      return { s, eVal, mVal };
    }

    function errorBadge(val, target) {
      if (Number.isNaN(val) && Number.isNaN(target)) return `<span class="fp-badge ok">exact NaN</span>`;
      if (val === target) return `<span class="fp-badge ok">exact</span>`;
      if (!Number.isFinite(val) || Number.isNaN(val)) return `<span class="fp-badge bad">overflow / special</span>`;
      const absErr = Math.abs(val - target);
      if (target === 0) return `<span class="fp-badge warn">err ${formatNumberSmart(absErr)}</span>`;
      const rel = (absErr / Math.abs(target)) * 100;
      const cls = rel < 0.1 ? 'ok' : (rel < 5 ? 'warn' : 'bad');
      const relStr = rel < 0.0001 ? '<0.0001%' : `${rel.toFixed(rel < 1 ? 3 : 2)}%`;
      return `<span class="fp-badge ${cls}">err ${relStr}</span>`;
    }

    function renderNVFP4Block(x) {
      if (!Number.isFinite(x) || x === 0) {
        return `
          <div class="fp-nvfp4-box">
            <div class="fp-nvfp4-head">
              <span class="fp-nvfp4-title">NVFP4 Microscaling (16-element block + shared FP8 E4M3 scale)</span>
            </div>
            <div>Zero or non-finite input — block scaling is not needed.</div>
          </div>
        `;
      }

      const absX = Math.abs(x);
      const effectiveAmax = (customAmax !== null && customAmax >= absX) ? customAmax : absX;
      const fp8Fmt = FORMATS.find((f) => f.id === 'fp8_e4m3');
      const fp4Fmt = FORMATS.find((f) => f.id === 'fp4_e2m1');

      // In NVFP4, block scale maps block amax -> 6.0 (max E2M1 value), stored in FP8 E4M3
      const rawScale = effectiveAmax / 6.0;
      const scaleEnc = encodeSmallFormat(fp8Fmt, rawScale);
      const scaleDec = decodeBits(fp8Fmt, scaleEnc.s, scaleEnc.eVal, scaleEnc.mVal);
      const fp8Scale = scaleDec.value;

      let scaledVal = fp8Scale > 0 ? x / fp8Scale : 0;
      const elemEnc = encodeSmallFormat(fp4Fmt, scaledVal);
      const elemDec = decodeBits(fp4Fmt, elemEnc.s, elemEnc.eVal, elemEnc.mVal);
      const reconstructed = elemDec.value * fp8Scale;

      const scaleBits = `${scaleEnc.s} ${padBin(scaleEnc.eVal, 4)} ${padBin(scaleEnc.mVal, 3)}`;
      const elemBits = `${elemEnc.s} ${padBin(elemEnc.eVal, 2)} ${padBin(elemEnc.mVal, 1)}`;

      return `
        <div class="fp-nvfp4-box">
          <div class="fp-nvfp4-head">
            <span class="fp-nvfp4-title">NVFP4 Microscaling (E2M1 value × shared FP8 E4M3 block scale)</span>
            <span class="fp-nvfp4-ctrl">
              <label for="fp-nvfp4-amax">Block max (≥|x|):</label>
              <input id="fp-nvfp4-amax" class="fp-small-input" type="text" value="${formatNumberSmart(effectiveAmax)}" />
            </span>
          </div>
          <div class="fp-card-metrics" style="margin-top:0.25rem;">
            <span class="fp-metric">FP8 Scale: <strong>${formatNumberSmart(fp8Scale)}</strong> (<code>${scaleBits}</code>)</span>
            <span class="fp-metric">Scaled FP4: <strong>${formatNumberSmart(elemDec.value)}</strong> (<code>${elemBits}</code>)</span>
            <span class="fp-metric">Reconstructed: <strong>${formatNumberSmart(reconstructed)}</strong></span>
            ${errorBadge(reconstructed, x)}
          </div>
        </div>
      `;
    }

    function renderCards() {
      cardsEl.innerHTML = FORMATS.map((fmt) => {
        const st = state[fmt.id];
        const { s, eVal, mVal } = parseBitsState(fmt, st.bits);
        const dec = decodeBits(fmt, s, eVal, mVal);
        const hex = bitsToHex(st.bits.join(''));

        const signBitHtml = `<span class="fp-bit sign clickable" data-fmt="${fmt.id}" data-idx="0" title="Click to flip Sign bit">${st.bits[0]}</span>`;
        const expBitsHtml = st.bits
          .slice(1, 1 + fmt.eBits)
          .map((b, i) => `<span class="fp-bit exp clickable" data-fmt="${fmt.id}" data-idx="${1 + i}" title="Click to flip Exponent bit">${b}</span>`)
          .join('');
        const manBitsHtml = st.bits
          .slice(1 + fmt.eBits)
          .map((b, i) => `<span class="fp-bit man clickable" data-fmt="${fmt.id}" data-idx="${1 + fmt.eBits + i}" title="Click to flip Mantissa bit">${b}</span>`)
          .join('');

        return `
          <div class="fp-card" data-card="${fmt.id}">
            <div class="fp-card-top">
              <div>
                <span class="fp-card-name">${fmt.name}</span>
                ${st.modified ? `<button class="fp-reset-link" data-reset="${fmt.id}" style="margin-left:0.5rem;">Reset</button>` : ''}
              </div>
              <span class="fp-card-spec">1S · ${fmt.eBits}E (bias ${fmt.bias}) · ${fmt.mBits}M · ${hex}</span>
            </div>
            <div class="fp-bits-row">
              <div class="fp-bit-group">${signBitHtml}</div>
              <div class="fp-bit-group">${expBitsHtml}</div>
              <div class="fp-bit-group">${manBitsHtml}</div>
            </div>
            <div class="fp-card-metrics">
              <span class="fp-metric">Decoded: <strong>${formatNumberSmart(dec.value)}</strong></span>
              <span class="fp-metric">Window: <strong>${dec.windowText}</strong></span>
              <span class="fp-metric">Bucket: <strong>${dec.bucketText}</strong></span>
              ${Number.isFinite(dec.step) ? `<span class="fp-metric">Step: <strong>${formatStep(dec.step)}</strong></span>` : ''}
              ${errorBadge(dec.value, inputValue)}
            </div>
            ${fmt.id === 'fp4_e2m1' ? renderNVFP4Block(inputValue) : ''}
          </div>
        `;
      }).join('');

      // Attach bit flip listeners
      cardsEl.querySelectorAll('.fp-bit.clickable').forEach((el) => {
        el.addEventListener('click', () => {
          const id = el.dataset.fmt;
          const idx = Number(el.dataset.idx);
          state[id].bits[idx] = state[id].bits[idx] ? 0 : 1;
          state[id].modified = true;
          renderCards();
        });
      });

      // Attach reset listeners
      cardsEl.querySelectorAll('[data-reset]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const id = btn.dataset.reset;
          const fmt = FORMATS.find((f) => f.id === id);
          const enc = encodeFormat(fmt, inputValue);
          const bitStr = String(enc.s) + padBin(enc.eVal, fmt.eBits) + padBin(enc.mVal, fmt.mBits);
          state[id] = { bits: bitStr.split('').map(Number), modified: false };
          renderCards();
        });
      });

      // Attach NVFP4 block max listener
      const amaxInput = cardsEl.querySelector('#fp-nvfp4-amax');
      if (amaxInput) {
        amaxInput.addEventListener('change', () => {
          const parsed = Number(amaxInput.value.trim());
          if (Number.isFinite(parsed) && parsed > 0) {
            customAmax = Math.max(parsed, Math.abs(inputValue));
          } else {
            customAmax = null;
          }
          renderCards();
        });
      }
    }

    function handleInputChange(raw) {
      const trimmed = raw.trim();
      if (trimmed === '' || trimmed === '-' || trimmed === '.' || trimmed === '-.') return;
      let parsed;
      if (/^[+-]?inf(inity)?$/i.test(trimmed)) {
        parsed = trimmed.startsWith('-') ? -Infinity : Infinity;
      } else if (/^nan$/i.test(trimmed)) {
        parsed = NaN;
      } else {
        parsed = Number(trimmed);
        if (Number.isNaN(parsed)) return;
      }
      inputValue = parsed;
      customAmax = null;
      resetAllBitsFromInput();
      renderCards();
    }

    inputEl.addEventListener('input', (e) => handleInputChange(e.target.value));

    root.querySelectorAll('[data-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        inputEl.value = btn.dataset.preset;
        handleInputChange(btn.dataset.preset);
      });
    });

    renderCards();
  }

  /* =========================================================================
   * 6. Auto-Mount
   * ========================================================================= */
  function init() {
    document.querySelectorAll('.fp-fig').forEach((root) => {
      if (root.dataset.mounted === '1') return;
      root.dataset.mounted = '1';
      themedRoots.add(root);
      root.setAttribute('data-theme', detectTheme());
      const scene = root.dataset.scene;
      if (scene === 'window-buckets') {
        mountWindowBuckets(root);
      } else if (scene === 'float-converter') {
        mountFloatConverter(root);
      }
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
