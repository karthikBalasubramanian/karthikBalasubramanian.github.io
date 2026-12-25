import type { UserHousingInputs } from '../types';
import { REDFIN_ZIP_DATA, STATE_DEFAULT_TAX_RATES, type RedfinZipRecord } from '../data/zipDatabase';
import { findCountyForZip, type CountyAffordabilityRecord } from '../data/countyAffordability';
import rawZipCoords from '../data/zipCoords.json' with { type: 'json' };
import { computePropertyPiti, getPropertyTypeProfile, getSafeHousingPitiCap, sumLifestyleExpenses } from './calculator';
import { computeTopsisScores, findParetoOptimalIndices, selectWithMmr } from './mcdm';

const ZIP_COORDS = rawZipCoords as Record<string, number[]>;

/**
 * Shared statistical outlier & liquidity gate used by both Rentvest and Nearby Home recommenders.
 * Rejects thin, stale, or anomalous micro-ZIPs (e.g. 1-2 ranch/mobile-home sales skewing $/sqft or YoY).
 */
function getReliableCountyIfValidZip(zip: string, rec: RedfinZipRecord): CountyAffordabilityRecord | null {
  if (!rec.city || !rec.state) return null;
  if (rec.date && rec.date < '2026-09-01') return null;
  if (!rec.medianPrice || rec.medianPrice < 150000 || !rec.ppsf || rec.ppsf < 75 || rec.ppsf > 1200) return null;
  if (rec.yoy === undefined || rec.mos === undefined || rec.saleToList === undefined || rec.dom === undefined) return null;

  // Reject noisy low-volume YoY swings, illiquid DOM/supply, and distorted implied home sizes
  if (rec.yoy < -12 || rec.yoy > 15) return null;
  if (rec.mos < 1.2 || rec.mos > 12) return null;
  if (rec.dom < 7 || rec.dom > 130) return null;
  if (rec.saleToList < 88 || rec.saleToList > 112) return null;

  const impliedSqFt = rec.medianPrice / rec.ppsf;
  if (impliedSqFt < 850 || impliedSqFt > 3200) return null;

  // Require an active Redfin county and reject micro-ZIPs priced <45% of their own county's median
  const county = findCountyForZip(zip);
  if (!county || county.homesSold < 150) return null;
  if (county.medianPrice > 0 && rec.medianPrice < county.medianPrice * 0.45) return null;

  return county;
}

export type RentvestStrategy = 'balanced' | 'cashflow' | 'appreciation';
export type NearbyPriority = 'balanced' | 'value' | 'commute';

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
  valueScore: number; // TOPSIS score 0-100
  isParetoOptimal: boolean;
  mlsUrl: string;
}

export interface RentvestRecommendationOptions {
  strategy: RentvestStrategy;
  limit: 5 | 10;
  stateFilter: string; // 'ALL' or 2-letter state code
  maxPriceCap?: number;
}

export function estimateMonthlyRentForZip(medianPrice: number, ppsf: number): number {
  const clampedPrice = Math.min(900000, Math.max(150000, medianPrice));
  const t = (clampedPrice - 150000) / (900000 - 150000);
  const monthlyGrossYield = 0.0080 - t * 0.0036;
  const priceBasedRent = medianPrice * monthlyGrossYield;
  const ppsfBasedRent = ppsf * 5.2;
  const blended = priceBasedRent * 0.8 + ppsfBasedRent * 0.2;
  return Math.round(blended / 25) * 25;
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

function geoSimilarity(zipA: string, cityA: string, stateA: string, zipB: string, cityB: string, stateB: string): number {
  if (cityA === cityB && stateA === stateB) return 0.92;
  const cA = ZIP_COORDS[zipA];
  const cB = ZIP_COORDS[zipB];
  if (!cA || !cB) return stateA === stateB ? 0.35 : 0;
  const d = haversineMiles(cA[0], cA[1], cB[0], cB[1]);
  return Math.exp(-d / 14); // 0 mi -> 1.0, 14 mi -> 0.37, 30 mi -> 0.12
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
      ? { yield: 0.55, apprec: 0.15, leverage: 0.15, liquidity: 0.15 }
      : options.strategy === 'appreciation'
      ? { yield: 0.20, apprec: 0.50, leverage: 0.15, liquidity: 0.15 }
      : { yield: 0.38, apprec: 0.28, leverage: 0.18, liquidity: 0.16 };

  const candidates: (RentvestRecommendation & { homesSold: number })[] = [];

  for (const [zip, rec] of Object.entries(REDFIN_ZIP_DATA)) {
    if (options.stateFilter !== 'ALL' && rec.state !== options.stateFilter) continue;
    if (rec.medianPrice < 160000 || rec.medianPrice > 950000) continue;
    if (options.maxPriceCap && rec.medianPrice > options.maxPriceCap) continue;
    if (rec.ppsf > 900) continue;

    const county = getReliableCountyIfValidZip(zip, rec);
    if (!county) continue;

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

    if (netMonthlyCarry > availableMonthlySurplus) continue;

    const monthlyOpex = piti.monthlyPropertyTax + piti.monthlyInsurance + piti.monthlyMaintenance + (estimatedMonthlyRent - effectiveRent);
    const annualNoi = (estimatedMonthlyRent - monthlyOpex) * 12;
    const capRatePercent = Math.round((annualNoi / price) * 1000) / 10;

    const totalCashIn = piti.downPaymentAmount + price * 0.03;
    const cashOnCashPercent = totalCashIn > 0
      ? Math.round(((-netMonthlyCarry * 12) / totalCashIn) * 1000) / 10
      : 0;

    candidates.push({
      zip,
      city: rec.city!,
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
      priceYoyPercent: rec.yoy!,
      medianDom: rec.dom!,
      saleToListRatio: rec.saleToList!,
      monthsOfSupply: rec.mos!,
      valueScore: 0,
      isParetoOptimal: false,
      mlsUrl: `https://www.redfin.com/zipcode/${zip}`,
      homesSold: county.homesSold,
    });
  }

  // 1. TOPSIS multi-criteria scoring
  const topsisScores = computeTopsisScores(candidates, [
    { weight: weights.yield, direction: 'max', value: (c) => c.capRatePercent },
    { weight: weights.apprec, direction: 'max', value: (c) => Math.min(12, Math.max(-5, c.priceYoyPercent)) },
    { weight: weights.leverage, direction: 'min', value: (c) => c.saleToListRatio },
    { weight: weights.liquidity, direction: 'max', value: (c) => Math.log10(c.homesSold) },
  ]);

  // 2. Pareto frontier on (Cap Rate max, YoY max, Net Carry min)
  const paretoSet = findParetoOptimalIndices(candidates, [
    { direction: 'max', value: (c) => c.capRatePercent },
    { direction: 'max', value: (c) => Math.min(12, c.priceYoyPercent) },
    { direction: 'min', value: (c) => c.netMonthlyCarry },
  ]);

  candidates.forEach((c, idx) => {
    c.valueScore = topsisScores[idx];
    c.isParetoOptimal = paretoSet.has(idx);
  });

  candidates.sort((a, b) => b.valueScore - a.valueScore || a.netMonthlyCarry - b.netMonthlyCarry);

  // 3. MMR geographic diversity over top 150 candidates
  const topPool = candidates.slice(0, 150);
  const diversified = selectWithMmr(
    topPool,
    options.limit,
    0.72,
    (c) => c.valueScore / 100,
    (a, b) => geoSimilarity(a.zip, a.city, a.state, b.zip, b.city, b.state)
  );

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
  estimatedSpecPrice: number; // Price scaled to user's minSqFt * ppsf
  ppsf: number;
  propertyTaxRate: number;
  estimatedMonthlyPiti: number;
  monthlyBufferLeft: number;
  isStretch: boolean;
  topsisScore: number; // 0-100
  isParetoOptimal: boolean;
  priceYoyPercent?: number;
  monthsOfSupply?: number;
  saleToListRatio?: number;
  mapsUrl: string;
  schoolsUrl: string;
  mlsUrl: string;
}

export interface NearbyRelaxationHint {
  nearestMatchingRadiusMiles: number | null;
  maxAffordableSqFtInRadius: number | null;
}

export interface NearbyAffordableOptions {
  originZip: string;
  radiusMiles: 15 | 30 | 45 | 60 | 90;
  limit: 5 | 10;
  priority: NearbyPriority;
  includeStretch: boolean;
}

export function recommendNearbyAffordableZips(
  inputs: UserHousingInputs,
  options: NearbyAffordableOptions
): {
  originFound: boolean;
  targetSqFt: number;
  maxSafePiti: number;
  recommendations: NearbyAffordableZip[];
  totalFoundInRadius: number;
  relaxationHint: NearbyRelaxationHint;
} {
  const cleanOrigin = (options.originZip || inputs.zipCode || '').trim();
  const originCoord = ZIP_COORDS[cleanOrigin];
  const monthlyTakeHome = inputs.monthlyTakeHome || 9048;
  const totalLifestyle = sumLifestyleExpenses(inputs.lifestyle);
  const rainyDayTarget = inputs.rainyDayBufferTarget ?? 500;
  const targetSqFt = Math.max(800, inputs.minSqFt || 1800);

  // Safe PITI ceiling: respects BOTH rainy-day buffer AND the 45% House-Poor guardrail
  const maxSafePiti = Math.round(getSafeHousingPitiCap(monthlyTakeHome, totalLifestyle, rainyDayTarget));

  if (!originCoord) {
    return {
      originFound: false,
      targetSqFt,
      maxSafePiti,
      recommendations: [],
      totalFoundInRadius: 0,
      relaxationHint: { nearestMatchingRadiusMiles: null, maxAffordableSqFtInRadius: null },
    };
  }

  const [oLat, oLng] = originCoord;
  const propertyProfile = getPropertyTypeProfile(inputs.propertyType);
  const downPct = Math.min(100, Math.max(0, inputs.downPaymentPercent ?? 20));
  const rate = inputs.interestRate || 6.5;
  const term = inputs.loanTermYears || 30;
  const hoa = (inputs.hasHoa ?? propertyProfile.defaultHasHoa) ? (inputs.hoaMonthly || 0) : 0;
  const maintPct = (inputs.includeMaintenanceInPiti ?? true)
    ? (inputs.maintenancePercentAnnual ?? propertyProfile.defaultMaintenancePct)
    : 0;
  const maxAllowedPiti = options.includeStretch ? maxSafePiti * 1.1 : maxSafePiti;

  // Scan up to max(radiusMiles, 120) so we can also provide exact Constraint Relaxation hints if radiusMiles has 0 matches
  const scanRadius = Math.max(options.radiusMiles, 120);
  const latDelta = scanRadius / 68.5;
  const lngDelta = scanRadius / (Math.cos((oLat * Math.PI) / 180) * 68.5 || 50);

  const candidates: NearbyAffordableZip[] = [];
  let nearestMatchingRadiusMiles: number | null = null;
  let lowestPpsfInRadius = Infinity;

  for (const [zip, rec] of Object.entries(REDFIN_ZIP_DATA)) {
    if (zip === cleanOrigin) continue;
    const county = getReliableCountyIfValidZip(zip, rec);
    if (!county) continue;

    const coord = ZIP_COORDS[zip];
    if (!coord) continue;
    const [lat, lng] = coord;
    if (Math.abs(lat - oLat) > latDelta || Math.abs(lng - oLng) > lngDelta) continue;

    const dist = haversineMiles(oLat, oLng, lat, lng);
    if (dist > scanRadius) continue;

    const typeAdjustedMedian = Math.round(rec.medianPrice * propertyProfile.priceMultiplier);
    const typeAdjustedPpsf = Math.round(rec.ppsf * propertyProfile.priceMultiplier);

    if (dist <= options.radiusMiles && typeAdjustedPpsf < lowestPpsfInRadius) {
      lowestPpsfInRadius = typeAdjustedPpsf;
    }

    // Conservative property-type & spec-matched price:
    // - Scales ZIP all-residential median & $/sqft by property type (SFH / Townhouse / Condo / Multi-Family)
    // - Scales UP (targetSqFt * adjustedPpsf) when user wants a larger home than typical
    // - Floors at typeAdjustedMedian when user wants a smaller home (avoids unrealistic sub-median prices)
    const estimatedSpecPrice = Math.max(typeAdjustedMedian, Math.round(targetSqFt * typeAdjustedPpsf));
    const stateInfo = STATE_DEFAULT_TAX_RATES[rec.state] || STATE_DEFAULT_TAX_RATES.OTHER;
    const taxRate = stateInfo.propertyTaxRate;

    const piti = computePropertyPiti({
      price: estimatedSpecPrice,
      downPct,
      interestRate: rate,
      loanTermYears: term,
      propertyTaxRate: taxRate,
      annualInsurance: Math.round(estimatedSpecPrice * 0.0045),
      pmiAnnualRate: 0.0075,
      monthlyHoa: hoa,
      maintenancePercentAnnual: maintPct,
    });
    const estimatedMonthlyPiti = Math.round(piti.totalMonthlyPiti);

    if (estimatedMonthlyPiti > maxAllowedPiti) continue;

    // Track nearest matching distance even beyond current radius for Constraint Relaxation
    if (nearestMatchingRadiusMiles === null || dist < nearestMatchingRadiusMiles) {
      nearestMatchingRadiusMiles = Math.ceil(dist);
    }

    if (dist > options.radiusMiles) continue;

    const roadMiles = Math.max(2, dist * 1.25);
    const estCommuteMinLow = Math.max(8, Math.round((roadMiles / 42) * 60));
    const estCommuteMinHigh = Math.max(estCommuteMinLow + 5, Math.round((roadMiles / 24) * 60));

    candidates.push({
      zip,
      city: rec.city!,
      state: rec.state,
      countyName: county.name,
      distanceMiles: Math.round(dist * 10) / 10,
      estCommuteMinLow,
      estCommuteMinHigh,
      medianPrice: typeAdjustedMedian,
      estimatedSpecPrice,
      ppsf: typeAdjustedPpsf,
      propertyTaxRate: taxRate,
      estimatedMonthlyPiti,
      monthlyBufferLeft: Math.round(monthlyTakeHome - totalLifestyle - estimatedMonthlyPiti),
      isStretch: estimatedMonthlyPiti > maxSafePiti,
      topsisScore: 0,
      isParetoOptimal: false,
      priceYoyPercent: rec.yoy,
      monthsOfSupply: rec.mos,
      saleToListRatio: rec.saleToList,
      mapsUrl: `https://www.google.com/maps/dir/?api=1&origin=${zip}&destination=${cleanOrigin}`,
      schoolsUrl: `https://www.greatschools.org/search/search.zipcode?zip=${zip}`,
      mlsUrl: `https://www.redfin.com/zipcode/${zip}/filter/${propertyProfile.redfinFilter}`,
    });
  }

  // Constraint Relaxation: compute max affordable sqft inside current radius using lowest $/sqft ZIP
  let maxAffordableSqFtInRadius: number | null = null;
  if (candidates.length === 0 && Number.isFinite(lowestPpsfInRadius) && maxSafePiti > 0) {
    const unitPiti = computePropertyPiti({
      price: 100000,
      downPct,
      interestRate: rate,
      loanTermYears: term,
      propertyTaxRate: (STATE_DEFAULT_TAX_RATES[inputs.state] || STATE_DEFAULT_TAX_RATES.OTHER).propertyTaxRate,
      annualInsurance: 450,
      pmiAnnualRate: 0.0075,
      maintenancePercentAnnual: maintPct,
    }).totalMonthlyPiti;
    const pitiPerDollar = unitPiti / 100000;
    const maxPrice = pitiPerDollar > 0 ? Math.max(0, (maxSafePiti - hoa) / pitiPerDollar) : 0;
    const estSqFt = Math.floor(maxPrice / lowestPpsfInRadius / 50) * 50;
    if (estSqFt >= 600) maxAffordableSqFtInRadius = estSqFt;
  }

  // 1. TOPSIS multi-criteria scoring
  const weights =
    options.priority === 'commute'
      ? { buffer: 0.22, commute: 0.50, ppsf: 0.18, yoy: 0.10 }
      : options.priority === 'value'
      ? { buffer: 0.35, commute: 0.12, ppsf: 0.38, yoy: 0.15 }
      : { buffer: 0.32, commute: 0.30, ppsf: 0.26, yoy: 0.12 };

  const topsisScores = computeTopsisScores(candidates, [
    { weight: weights.buffer, direction: 'max', value: (c) => c.monthlyBufferLeft },
    { weight: weights.commute, direction: 'min', value: (c) => c.distanceMiles },
    { weight: weights.ppsf, direction: 'min', value: (c) => c.ppsf },
    { weight: weights.yoy, direction: 'max', value: (c) => Math.min(12, Math.max(-5, c.priceYoyPercent ?? 0)) },
  ]);

  // 2. Pareto Frontier (Skyline) on (Distance min, Spec-Matched PITI min, YoY max)
  const paretoSet = findParetoOptimalIndices(candidates, [
    { direction: 'min', value: (c) => c.distanceMiles },
    { direction: 'min', value: (c) => c.estimatedSpecPrice },
  ]);

  candidates.forEach((c, idx) => {
    // Slight tie-breaker penalty for stretch picks so strictly safe ZIPs rank cleanly ahead
    c.topsisScore = Math.max(0, topsisScores[idx] - (c.isStretch ? 6 : 0));
    c.isParetoOptimal = paretoSet.has(idx);
  });

  candidates.sort((a, b) => b.topsisScore - a.topsisScore || a.distanceMiles - b.distanceMiles);

  // 3. MMR Geographic Diversity Re-Ranking (prevents 5 adjacent ZIPs in the same city!)
  const diversified = selectWithMmr(
    candidates.slice(0, 120),
    options.limit,
    0.70,
    (c) => c.topsisScore / 100,
    (a, b) => geoSimilarity(a.zip, a.city, a.state, b.zip, b.city, b.state)
  );

  return {
    originFound: true,
    targetSqFt,
    maxSafePiti,
    recommendations: diversified,
    totalFoundInRadius: candidates.length,
    relaxationHint: {
      nearestMatchingRadiusMiles,
      maxAffordableSqFtInRadius,
    },
  };
}
