import rawCounties from './redfinCountyAffordability.json' with { type: 'json' };
import rawZipToCounty from './zipToCountyIndex.json' with { type: 'json' };

export interface CountyAffordabilityTier {
  incomeReq: number;
  shareOfInc: number;
  affShare: number;
  yrsToSave: number;
  monthlyPay: number;
}

export interface CountyAffordabilityRecord {
  name: string;
  state: string;
  date: string;
  medianPrice: number;
  medianIncomeAll: number;
  medianIncomeHomeowner: number;
  medianIncomeRenter: number;
  homesSold: number;
  tiers: Record<string, CountyAffordabilityTier>;
}

export const COUNTY_AFFORDABILITY_DATA = rawCounties as CountyAffordabilityRecord[];
const ZIP_TO_COUNTY_INDEX = rawZipToCounty as Record<string, number>;

/**
 * Exact 5-digit ZIP -> Redfin County Affordability lookup.
 * Returns null if the ZIP code does not belong to any county in our Redfin affordability dataset.
 */
export function findCountyForZip(zip: string): CountyAffordabilityRecord | null {
  const cleanZip = (zip || '').trim();
  if (!/^\d{5}$/.test(cleanZip)) return null;
  const idx = ZIP_TO_COUNTY_INDEX[cleanZip];
  if (idx === undefined) return null;
  return COUNTY_AFFORDABILITY_DATA[idx] || null;
}

export function getClosestDownPaymentTier(
  county: CountyAffordabilityRecord,
  downPaymentPercent: number
): { dpKey: string; tier: CountyAffordabilityTier } {
  const available = [3.5, 5, 10, 15, 20].filter((d) => county.tiers[String(d)]);
  const target = available.reduce(
    (prev, curr) =>
      Math.abs(curr - downPaymentPercent) < Math.abs(prev - downPaymentPercent) ? curr : prev,
    available[available.length - 1] ?? 20
  );
  const dpKey = String(target);
  return { dpKey, tier: county.tiers[dpKey] };
}
