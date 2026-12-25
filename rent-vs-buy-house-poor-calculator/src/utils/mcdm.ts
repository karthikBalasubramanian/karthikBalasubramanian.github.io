/**
 * Generic Multi-Criteria Decision Making (MCDM) & Diversity Re-Ranking primitives:
 *  - TOPSIS (Hwang & Yoon, 1981): Technique for Order of Preference by Similarity to Ideal Solution
 *  - Pareto Frontier / Skyline (Börzsönyi et al., 2001): Non-dominated trade-off identification
 *  - MMR (Carbonell & Goldstein, 1998): Maximal Marginal Relevance diversity re-ranking
 */

export type CriterionDirection = 'max' | 'min';

export interface TopsisCriterion<T> {
  weight: number;
  direction: CriterionDirection;
  value: (item: T) => number;
}

/**
 * Computes TOPSIS relative closeness scores in [0, 100] for each item.
 * Handles edge cases (0 items, 1 item, or constant columns where norm === 0).
 */
export function computeTopsisScores<T>(items: T[], criteria: TopsisCriterion<T>[]): number[] {
  const n = items.length;
  if (n === 0) return [];
  if (n === 1) return [100];

  const m = criteria.length;
  const totalWeight = criteria.reduce((s, c) => s + c.weight, 0) || 1;
  const weights = criteria.map((c) => c.weight / totalWeight);

  // Extract raw matrix (shifted to strictly positive if a column has negative values so vector norm preserves ordering)
  const rawCols: number[][] = criteria.map((c) => items.map((item) => c.value(item)));
  const shiftedCols: number[][] = rawCols.map((col) => {
    const minVal = Math.min(...col);
    const shift = minVal < 0 ? -minVal + 1 : 0;
    return col.map((v) => v + shift);
  });

  // Vector normalization + weighting
  const weightedCols: number[][] = shiftedCols.map((col, j) => {
    const norm = Math.sqrt(col.reduce((s, v) => s + v * v, 0));
    if (norm === 0) return col.map(() => 0);
    const w = weights[j];
    return col.map((v) => (v / norm) * w);
  });

  // Positive Ideal (A+) and Negative Ideal (A-)
  const idealBest = weightedCols.map((col, j) =>
    criteria[j].direction === 'max' ? Math.max(...col) : Math.min(...col)
  );
  const idealWorst = weightedCols.map((col, j) =>
    criteria[j].direction === 'max' ? Math.min(...col) : Math.max(...col)
  );

  // Euclidean distances to A+ and A- -> relative closeness C_i = D- / (D+ + D-)
  const scores: number[] = new Array(n);
  for (let i = 0; i < n; i++) {
    let dPlusSq = 0;
    let dMinusSq = 0;
    for (let j = 0; j < m; j++) {
      const v = weightedCols[j][i];
      dPlusSq += (v - idealBest[j]) ** 2;
      dMinusSq += (v - idealWorst[j]) ** 2;
    }
    const dPlus = Math.sqrt(dPlusSq);
    const dMinus = Math.sqrt(dMinusSq);
    const denom = dPlus + dMinus;
    scores[i] = denom > 0 ? Math.round((dMinus / denom) * 100) : 50;
  }

  return scores;
}

/**
 * Returns a Set of indices that lie on the Pareto Frontier (non-dominated Skyline).
 * Item A dominates B if A is at least as good on all objectives and strictly better on at least one.
 */
export function findParetoOptimalIndices<T>(
  items: T[],
  objectives: { direction: CriterionDirection; value: (item: T) => number }[]
): Set<number> {
  const n = items.length;
  const vals = items.map((it) => objectives.map((o) => o.value(it)));
  const pareto = new Set<number>();

  for (let i = 0; i < n; i++) {
    let dominated = false;
    for (let k = 0; k < n; k++) {
      if (i === k) continue;
      let atLeastAsGood = true;
      let strictlyBetter = false;
      for (let j = 0; j < objectives.length; j++) {
        const vk = vals[k][j];
        const vi = vals[i][j];
        if (objectives[j].direction === 'max') {
          if (vk < vi) { atLeastAsGood = false; break; }
          if (vk > vi) strictlyBetter = true;
        } else {
          if (vk > vi) { atLeastAsGood = false; break; }
          if (vk < vi) strictlyBetter = true;
        }
      }
      if (atLeastAsGood && strictlyBetter) {
        dominated = true;
        break;
      }
    }
    if (!dominated) pareto.add(i);
  }

  return pareto;
}

/**
 * Maximal Marginal Relevance (MMR) greedy selection for relevance + diversity.
 * scoreFn should return normalized relevance in [0, 1]; similarityFn should return similarity in [0, 1].
 */
export function selectWithMmr<T>(
  candidates: T[],
  limit: number,
  lambda: number,
  scoreFn: (item: T) => number,
  similarityFn: (a: T, b: T) => number
): T[] {
  if (candidates.length <= limit) return [...candidates];

  const remaining = [...candidates];
  const selected: T[] = [];

  while (selected.length < limit && remaining.length > 0) {
    let bestIdx = 0;
    let bestMmr = -Infinity;

    for (let i = 0; i < remaining.length; i++) {
      const cand = remaining[i];
      const rel = scoreFn(cand);
      let maxSim = 0;
      for (let s = 0; s < selected.length; s++) {
        const sim = similarityFn(cand, selected[s]);
        if (sim > maxSim) maxSim = sim;
      }
      const mmr = lambda * rel - (1 - lambda) * maxSim;
      if (mmr > bestMmr) {
        bestMmr = mmr;
        bestIdx = i;
      }
    }

    selected.push(remaining[bestIdx]);
    remaining.splice(bestIdx, 1);
  }

  return selected;
}
