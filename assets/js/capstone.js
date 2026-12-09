(() => {
  'use strict';

  const tbody = document.querySelector('#kbCapRooflineTable tbody');
  const svg = document.getElementById('kbCapAiChart');
  const caption = document.getElementById('kbCapChartCaption');
  const controls = document.getElementById('kbCapGpuControls');
  if (!tbody || !svg || !caption || !controls) return;

  const MODES = {
    h100_bf16: { label: 'NVIDIA H100 SXM5 · BF16 (2 B/param)', peakTF: 989.5, bwGBs: 3350, bpp: 2.0 },
    h100_fp8:  { label: 'NVIDIA H100 SXM5 · FP8 (1 B/param)',  peakTF: 1979.0, bwGBs: 3350, bpp: 1.0 },
    b100_bf16: { label: 'NVIDIA B100 SXM · BF16 (2 B/param)',  peakTF: 1750.0, bwGBs: 8000, bpp: 2.0 },
    b200_bf16: { label: 'NVIDIA B200 SXM · BF16 (2 B/param)',  peakTF: 2250.0, bwGBs: 8000, bpp: 2.0 },
    b200_fp8:  { label: 'NVIDIA B200 SXM · FP8 (1 B/param)',   peakTF: 4500.0, bwGBs: 8000, bpp: 1.0 },
    b200_fp4:  { label: 'NVIDIA B200 SXM · NVFP4 (0.56 B/param)', peakTF: 9000.0, bwGBs: 8000, bpp: 0.5625 }
  };

  const BATCHES = [1, 4, 10, 32, 64];
  const ACTIVE_B = 3.8;
  const NUM_EXP = 256;
  const TOP_K = 8;
  const DENSE_B = 2.8;
  const PER_EXP_B = 1.0 / 8;

  let activeMode = 'h100_bf16';

  function isDark() {
    const mode = document.documentElement.getAttribute('data-mode');
    if (mode === 'dark') return true;
    if (mode === 'light') return false;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  }

  function computeRow(B, cfg) {
    const flopsGF = 2 * ACTIVE_B * B;
    const uniqExp = NUM_EXP * (1 - Math.pow(1 - TOP_K / NUM_EXP, B));
    const activeWtB = DENSE_B + uniqExp * PER_EXP_B;
    const wtGB = activeWtB * cfg.bpp;
    const ai = flopsGF / wtGB;
    const ridge = (cfg.peakTF * 1000) / cfg.bwGBs;
    const mfuPct = Math.min(100, (ai / ridge) * 100);
    const solMs = (wtGB / cfg.bwGBs) * 1000;
    const solTokS = 1000 / solMs;
    return { B, uniqExp, flopsGF, wtGB, ai, ridge, mfuPct, solMs, solTokS };
  }

  function render(modeKey) {
    activeMode = modeKey;
    const cfg = MODES[modeKey];
    const rows = BATCHES.map((B) => computeRow(B, cfg));

    tbody.innerHTML = rows
      .map(
        (r) => `
      <tr class="${r.B === 1 || r.B === 10 ? 'is-highlight' : ''}">
        <td><strong>B = ${r.B}</strong> ${r.B === 1 ? '(Single User)' : r.B === 10 ? '(10 Users)' : 'Users'}</td>
        <td class="num">${r.uniqExp.toFixed(1)} / 256</td>
        <td class="num">${r.flopsGF.toFixed(1)} GF</td>
        <td class="num">${r.wtGB.toFixed(2)} GB</td>
        <td class="num kb-cap-text-accent">${r.ai.toFixed(2)} F/B</td>
        <td class="num ${r.mfuPct < 5 ? 'kb-cap-text-rose' : 'kb-cap-text-amber'}">${r.mfuPct.toFixed(2)}%</td>
        <td class="num">${r.solMs.toFixed(2)} ms</td>
        <td class="num kb-cap-text-green">${r.solTokS.toFixed(0)} tok/s</td>
      </tr>
    `
      )
      .join('');

    const dark = isDark();
    const textCol = dark ? '#e2e8f0' : '#0f172a';
    const mutedCol = dark ? '#94a3b8' : '#475569';
    const subCol = dark ? '#64748b' : '#64748b';
    const axisCol = dark ? '#2a374b' : '#cbd5e1';
    const roseCol = dark ? '#fb7185' : '#e11d48';
    const amberCol = dark ? '#fbbf24' : '#d97706';
    const accentCol = dark ? '#38bdf8' : '#0284c7';

    const maxBar = Math.max(rows[rows.length - 1].ai * 1.25, 25);
    const ridge = rows[0].ridge;
    const W = 860;
    const H = 250;
    const padL = 50;
    const padR = 30;
    const padT = 32;
    const padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const barW = 86;
    const gap = (plotW - barW * rows.length) / (rows.length + 1);

    let markup = `
      <text x="${padL}" y="18" fill="${mutedCol}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12" font-weight="600">
        Arithmetic Intensity (FLOPs/Byte) across Batch Sizes — Ridge I_ridge = ${ridge.toFixed(0)} FLOPs/Byte (${cfg.label})
      </text>
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="${axisCol}" stroke-width="1.5"/>
    `;

    rows.forEach((r, i) => {
      const x = padL + gap + i * (barW + gap);
      const h = Math.max(6, (r.ai / maxBar) * plotH);
      const y = padT + plotH - h;
      const fill = r.B === 1 ? roseCol : r.B === 10 ? amberCol : accentCol;

      markup += `
        <rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="6" fill="${fill}" fill-opacity="0.88"/>
        <text x="${x + barW / 2}" y="${y - 8}" text-anchor="middle" fill="${textCol}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12" font-weight="700">${r.ai.toFixed(2)} F/B</text>
        <text x="${x + barW / 2}" y="${padT + plotH + 18}" text-anchor="middle" fill="${mutedCol}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12" font-weight="600">B = ${r.B}</text>
        <text x="${x + barW / 2}" y="${padT + plotH + 34}" text-anchor="middle" fill="${subCol}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10">MFU ≤ ${r.mfuPct.toFixed(2)}%</text>
      `;
    });

    svg.innerHTML = markup;
    caption.textContent =
      `Even at B = 10 users, Qwen4-35B-A3B activates ~${rows[2].uniqExp.toFixed(0)} of 256 experts per layer, keeping Arithmetic Intensity at ${rows[2].ai.toFixed(2)} FLOPs/Byte — ${(ridge / rows[2].ai).toFixed(0)}× below ${cfg.label}'s ridge point (${ridge.toFixed(0)} FLOPs/Byte).`;
  }

  controls.querySelectorAll('.kb-cap-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      controls.querySelectorAll('.kb-cap-pill').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      render(btn.dataset.mode);
    });
  });

  // Re-render SVG when Chirpy's light/dark toggle changes
  new MutationObserver(() => render(activeMode)).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['data-mode']
  });

  render(activeMode);
})();
