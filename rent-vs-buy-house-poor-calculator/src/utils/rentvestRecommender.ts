import type { UserHousingInputs } from '../types';
import { REDFIN_ZIP_DATA, STATE_DEFAULT_TAX_RATES } from '../data/zipDatabase';
import { findCountyForZip } from '../data/countyAffordability';
import rawZipCoords from '../data/zipCoords.json' with { type: 'json' };
import { computePropertyPiti, sumLifestyleExpenses } from './calculator';

const ZIP_COORDS = rawZipCoords as Record<string, number[]>;

export type RentvestStrategy = 'balanced' | 'cashflow' | 'appreciation';

export interface RentvestRecommendation {
  zip: string;
  city: string;
  state: string;
  countyName: string | null;
  medianPrice: number;
  ppsf: number;
  propertyTaxRate: number;
  estimatedInsuranceAnnual: number;
  downPaymentNeeded: number;
  estimatedMonthlyRent: number;
  monthlyPiti: number;
  netMonthlyCarry: number; // Negative = cashflow positive!
  capRatePercent: number;
  cashOnCashPercent: number;
  priceYoyPercent: number;
  medianDom: number;
  saleToListRatio: number;
  monthsOfSupply: number;
  valueScore: number; // 0-100
  mlsUrl: string;
}

export interface RentvestRecommendationOptions {
  strategy: RentvestStrategy;
  limit: 5 | 10;
  stateFilter: string; // 'ALL' or 2-letter state code
  maxPriceCap?: number; // optional upper price filter
}

/**
 * Estimates realistic monthly market rent for a ZIP using an inverse price-tier yield curve
 * (lower-priced markets typically yield ~0.78%/mo; high-priced markets ~0.44%/mo) lightly blended with PPSF.
 */
export function estimateMonthlyRentForZip(medianPrice: number, ppsf: number): number {
  const clampedPrice = Math.min(900000, Math.max(150000, medianPrice));
  const t = (clampedPrice - 150000) / (900000 - 150000); // 0 at $150k -> 1 at $900k
  const monthlyGrossYield = 0.0080 - t * 0.0036; // 0.80% down to 0.44%
  const priceBasedRent = medianPrice * monthlyGrossYield;
  const ppsfBasedRent = ppsf * 5.2;
  const blended = priceBasedRent * 0.8 + ppsfBasedRent * 0.2;
  return Math.round(blended / 25) * 25; // Clean $25 increments
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

export function getAvailableRentvestStates(): string[] {
  const states = new Set<string>();
  for (const rec of Object.values(REDFIN_ZIP_DATA)) {
    if (rec.state && rec.city && rec.medianPrice >= 150000 && rec.yoy !== undefined && rec.mos !== undefined) {
      states.add(rec.state);
    }
  }
  return [...states].sort();
}

export function recommendTopRentvestZips(
  inputs: UserHousingInputs,
  options: RentvestRecommendationOptions
): {
  availableMonthlySurplus: number;
  recommendations: RentvestRecommendation[];
  totalEligibleCount: number;
} {
  const totalLifestyle = sumLifestyleExpenses(inputs.lifestyle);
  const localRent = inputs.currentRent || 3000;
  const rainyDayTarget = inputs.rainyDayBufferTarget ?? 500;
  const availableMonthlySurplus = Math.max(
    0,
    (inputs.monthlyTakeHome || 9048) - totalLifestyle - localRent - rainyDayTarget
  );

  const downPct = Math.min(100, Math.max(0, inputs.rentvestDownPaymentPercent ?? 20));
  const rate = inputs.rentvestInterestRate ?? 7.0;
  const term = inputs.rentvestLoanTermYears || 30;
  const maintPct = inputs.rentvestMaintenancePercentAnnual ?? 1.0;
  const vacancyPct = Math.min(50, Math.max(0, inputs.rentvestVacancyPercent ?? 6));
  const mgmtPct = Math.min(30, Math.max(0, inputs.rentvestPropertyMgmtPercent ?? 10));

  const weights =
    options.strategy === 'cashflow'
      ? { yield: 0.58, apprec: 0.14, leverage: 0.16, liquidity: 0.12 }
      : options.strategy === 'appreciation'
      ? { yield: 0.20, apprec: 0.52, leverage: 0.14, liquidity: 0.14 }
      : { yield: 0.38, apprec: 0.28, leverage: 0.18, liquidity: 0.16 };

  const candidates: RentvestRecommendation[] = [];

  for (const [zip, rec] of Object.entries(REDFIN_ZIP_DATA)) {
    // Require solid, fresh, non-outlier market data
    if (!rec.city || !rec.state) continue;
    if (options.stateFilter !== 'ALL' && rec.state !== options.stateFilter) continue;
    if (rec.medianPrice < 160000 || rec.medianPrice > 950000) continue;
    if (options.maxPriceCap && rec.medianPrice > options.maxPriceCap) continue;
    if (rec.ppsf < 75 || rec.ppsf > 900) continue;
    if (rec.yoy === undefined || rec.mos === undefined || rec.saleToList === undefined || rec.dom === undefined) continue;
    // Filter out thin/erratic rural ZIPs with extreme swings or illiquid markets
    if (rec.yoy < -10 || rec.yoy > 18) continue;
    if (rec.mos < 1.2 || rec.mos > 12) continue;
    if (rec.dom < 5 || rec.dom > 150) continue;

    // Require membership in a tracked Redfin county for liquidity & institutional signal quality
    const county = findCountyForZip(zip);
    if (!county || county.homesSold < 150) continue;

    const stateInfo = STATE_DEFAULT_TAX_RATES[rec.state] || STATE_DEFAULT_TAX_RATES.OTHER;
    const taxRate = stateInfo.propertyTaxRate;
    const price = rec.medianPrice;
    const estimatedInsuranceAnnual = Math.round(price * 0.005);

    const piti = computePropertyPiti({
      price,
      downPct,
      interestRate: rate,
      loanTermYears: term,
      propertyTaxRate: taxRate,
      annualInsurance: estimatedInsuranceAnnual,
      pmiAnnualRate: 0.0085,
      maintenancePercentAnnual: maintPct,
    });

    const estimatedMonthlyRent = estimateMonthlyRentForZip(price, rec.ppsf);
    const effectiveRent = estimatedMonthlyRent * (1 - vacancyPct / 100) * (1 - mgmtPct / 100);
    const netMonthlyCarry = Math.round(piti.totalMonthlyPiti - effectiveRent);

    // Must fit comfortably inside the user's remaining monthly surplus after local rent + lifestyle + rainy-day buffer
    if (netMonthlyCarry > availableMonthlySurplus) continue;

    const monthlyOpex = piti.monthlyPropertyTax + piti.monthlyInsurance + piti.monthlyMaintenance + (estimatedMonthlyRent - effectiveRent);
    const annualNoi = (estimatedMonthlyRent - monthlyOpex) * 12;
    const capRatePercent = Math.round((annualNoi / price) * 1000) / 10;

    const totalCashIn = piti.downPaymentAmount + price * 0.03;
    const cashOnCashPercent = totalCashIn > 0
      ? Math.round(((-netMonthlyCarry * 12) / totalCashIn) * 1000) / 10
      : 0;

    // Component sub-scores normalized to [0, 1]
    const yieldScore = clamp01((capRatePercent - 2.5) / 4.5); // 2.5% -> 0, 7.0%+ -> 1
    const apprecScore = clamp01((rec.yoy + 2) / 12); // -2% -> 0, +10%+ -> 1
    // Buyer negotiation leverage: sweet spot around 3.5-7.5 months supply & sale-to-list <= 99%
    const mosScore = rec.mos >= 3.5 && rec.mos <= 7.5 ? 1 : clamp01(1 - Math.abs(rec.mos - 5.5) / 6);
    const stlScore = clamp01((101.5 - rec.saleToList) / 5.5);
    const leverageScore = mosScore * 0.55 + stlScore * 0.45;
    // Market liquidity & demand stability (county homes sold + healthy DOM 20-75d)
    const soldScore = clamp01(Math.log10(county.homesSold / 150) / 1.4);
    const domScore = rec.dom >= 20 && rec.dom <= 75 ? 1 : clamp01(1 - Math.abs(rec.dom - 45) / 80);
    const liquidityScore = soldScore * 0.6 + domScore * 0.4;

    const valueScore = Math.round(
      (yieldScore * weights.yield +
        apprecScore * weights.apprec +
        leverageScore * weights.leverage +
        liquidityScore * weights.liquidity) *
        100
    );

    candidates.push({
      zip,
      city: rec.city,
      state: rec.state,
      countyName: county.name,
      medianPrice: price,
      ppsf: rec.ppsf,
      propertyTaxRate: taxRate,
      estimatedInsuranceAnnual,
      downPaymentNeeded: Math.round(piti.downPaymentAmount),
      estimatedMonthlyRent,
      monthlyPiti: Math.round(piti.totalMonthlyPiti),
      netMonthlyCarry,
      capRatePercent,
      cashOnCashPercent,
      priceYoyPercent: rec.yoy,
      medianDom: rec.dom,
      saleToListRatio: rec.saleToList,
      monthsOfSupply: rec.mos,
      valueScore,
      mlsUrl: `https://www.redfin.com/zipcode/${zip}`,
    });
  }

  candidates.sort((a, b) => b.valueScore - a.valueScore || a.netMonthlyCarry - b.netMonthlyCarry);

  // Enforce metro diversity: at most 2 ZIPs per metro city so Top 5/10 span distinct markets
  const metroCounts: Record<string, number> = {};
  const diversified: RentvestRecommendation[] = [];
  for (const item of candidates) {
    const metroKey = `${item.city},${item.state}`;
    const count = metroCounts[metroKey] || 0;
    if (count >= 2) continue;
    metroCounts[metroKey] = count + 1;
    diversified.push(item);
    if (diversified.length >= options.limit) break;
  }

  return {
    availableMonthlySurplus: Math.round(availableMonthlySurplus),
    recommendations: diversified,
    totalEligibleCount: candidates.length,
  };
}

export interface NearbyAffordableZip {
  zip: string;
  city: string;
  state: string;
  countyName: string | null;
  distanceMiles: number;
  estCommuteMinLow: number;
  estCommuteMinHigh: number;
  medianPrice: number;
  ppsf: number;
  propertyTaxRate: number;
  estimatedMonthlyPiti: number;
  monthlyBufferLeft: number;
  isStretch: boolean; // true if 0-10% above strict PITI budget
  priceYoyPercent?: number;
  monthsOfSupply?: number;
  saleToListRatio?: number;
  mapsUrl: string;
  schoolsUrl: string;
  mlsUrl: string;
}

export interface NearbyAffordableOptions {
  originZip: string;
  radiusMiles: 15 | 30 | 45 | 60;
  limit: 5 | 10;
  includeStretch: boolean;
}

function haversineMiles(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const R = 3958.8;
  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
  return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

export function recommendNearbyAffordableZips(
  inputs: UserHousingInputs,
  options: NearbyAffordableOptions
): {
  originFound: boolean;
  maxAffordablePiti: number;
  recommendations: NearbyAffordableZip[];
  totalFoundInRadius: number;
} {
  const cleanOrigin = (options.originZip || inputs.zipCode || '').trim();
  const originCoord = ZIP_COORDS[cleanOrigin];
  const totalLifestyle = sumLifestyleExpenses(inputs.lifestyle);
  const rainyDayTarget = inputs.rainyDayBufferTarget ?? 500;
  const maxAffordablePiti = Math.max(0, (inputs.monthlyTakeHome || 9048) - totalLifestyle - rainyDayTarget);

  if (!originCoord) {
    return { originFound: false, maxAffordablePiti: Math.round(maxAffordablePiti), recommendations: [], totalFoundInRadius: 0 };
  }

  const [oLat, oLng] = originCoord;
  const downPct = Math.min(100, Math.max(0, inputs.downPaymentPercent ?? 20));
  const rate = inputs.interestRate || 6.5;
  const term = inputs.loanTermYears || 30;
  const hoa = (inputs.hasHoa ?? true) ? (inputs.hoaMonthly || 0) : 0;
  const maintPct = (inputs.includeMaintenanceInPiti ?? true) ? (inputs.maintenancePercentAnnual ?? 1.0) : 0;
  const maxAllowedPiti = options.includeStretch ? maxAffordablePiti * 1.1 : maxAffordablePiti;

  // Quick bounding box pre-filter (~69 mi per degree lat)
  const latDelta = options.radiusMiles / 68.5;
  const lngDelta = options.radiusMiles / (Math.cos((oLat * Math.PI) / 180) * 68.5 || 50);

  const candidates: NearbyAffordableZip[] = [];

  for (const [zip, rec] of Object.entries(REDFIN_ZIP_DATA)) {
    if (zip === cleanOrigin) continue;
    if (!rec.city || !rec.state || !rec.medianPrice || rec.medianPrice < 120000) continue;
    if (rec.date && rec.date < '2026-09-01') continue;

    const coord = ZIP_COORDS[zip];
    if (!coord) continue;
    const [lat, lng] = coord;
    if (Math.abs(lat - oLat) > latDelta || Math.abs(lng - oLng) > lngDelta) continue;

    const dist = haversineMiles(oLat, oLng, lat, lng);
    if (dist > options.radiusMiles) continue;

    const stateInfo = STATE_DEFAULT_TAX_RATES[rec.state] || STATE_DEFAULT_TAX_RATES.OTHER;
    const taxRate = stateInfo.propertyTaxRate;
    const price = rec.medianPrice;
    const piti = computePropertyPiti({
      price,
      downPct,
      interestRate: rate,
      loanTermYears: term,
      propertyTaxRate: taxRate,
      annualInsurance: Math.round(price * 0.0045),
      pmiAnnualRate: 0.0075,
      monthlyHoa: hoa,
      maintenancePercentAnnual: maintPct,
    });
    const estimatedMonthlyPiti = Math.round(piti.totalMonthlyPiti);

    if (estimatedMonthlyPiti > maxAllowedPiti) continue;

    const roadMiles = Math.max(2, dist * 1.25);
    const estCommuteMinLow = Math.max(8, Math.round((roadMiles / 42) * 60));
    const estCommuteMinHigh = Math.max(estCommuteMinLow + 5, Math.round((roadMiles / 24) * 60));
    const county = findCountyForZip(zip);

    candidates.push({
      zip,
      city: rec.city || `ZIP ${zip}`,
      state: rec.state,
      countyName: county?.name || null,
      distanceMiles: Math.round(dist * 10) / 10,
      estCommuteMinLow,
      estCommuteMinHigh,
      medianPrice: price,
      ppsf: rec.ppsf,
      propertyTaxRate: taxRate,
      estimatedMonthlyPiti,
      monthlyBufferLeft: Math.round((inputs.monthlyTakeHome || 9048) - totalLifestyle - estimatedMonthlyPiti),
      isStretch: estimatedMonthlyPiti > maxAffordablePiti,
      priceYoyPercent: rec.yoy,
      monthsOfSupply: rec.mos,
      saleToListRatio: rec.saleToList,
      mapsUrl: `https://www.google.com/maps/dir/?api=1&origin=${zip}&destination=${cleanOrigin}`,
      schoolsUrl: `https://www.greatschools.org/search/search.zipcode?zip=${zip}`,
      mlsUrl: `https://www.redfin.com/zipcode/${zip}`,
    });
  }

  // Prefer strictly affordable first, then closer commute distance, then higher monthly buffer
  candidates.sort(
    (a, b) =>
      Number(a.isStretch) - Number(b.isStretch) ||
      a.distanceMiles - b.distanceMiles ||
      b.monthlyBufferLeft - a.monthlyBufferLeft
  );

  return {
    originFound: true,
    maxAffordablePiti: Math.round(maxAffordablePiti),
    recommendations: candidates.slice(0, options.limit),
    totalFoundInRadius: candidates.length,
  };
}
