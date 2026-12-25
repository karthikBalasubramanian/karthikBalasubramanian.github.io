import type {
  UserHousingInputs,
  LifestyleExpenses,
  MortgageBreakdown,
  HousePoorAnalysis,
  HedonicSpecMapping,
  ExpenseOptimizationRecommendation,
  StressTestMetrics,
  InstitutionalAnalysis,
  RentvestAnalysis,
  BigPurchaseAnalysis,
  PropertyType,
} from '../types';
import { lookupZipCode } from '../data/zipDatabase';

export interface PropertyTypeProfile {
  id: PropertyType;
  label: string;
  shortLabel: string;
  priceMultiplier: number; // Relative to ZIP all-residential median
  defaultHasHoa: boolean;
  defaultHoaMonthly: number;
  defaultMaintenancePct: number;
  defaultMinSqFt: number;
  redfinFilter: string;
}

export const PROPERTY_TYPE_PROFILES: Record<PropertyType, PropertyTypeProfile> = {
  single_family: {
    id: 'single_family',
    label: 'Single-Family Home',
    shortLabel: 'Single-Family',
    priceMultiplier: 1.05,
    defaultHasHoa: false,
    defaultHoaMonthly: 0,
    defaultMaintenancePct: 1.0,
    defaultMinSqFt: 1800,
    redfinFilter: 'property-type=house',
  },
  townhouse: {
    id: 'townhouse',
    label: 'Townhouse',
    shortLabel: 'Townhouse',
    priceMultiplier: 0.90,
    defaultHasHoa: true,
    defaultHoaMonthly: 350,
    defaultMaintenancePct: 0.75,
    defaultMinSqFt: 1450,
    redfinFilter: 'property-type=townhouse',
  },
  condo: {
    id: 'condo',
    label: 'Condo / Apartment',
    shortLabel: 'Condo / Apt',
    priceMultiplier: 0.72,
    defaultHasHoa: true,
    defaultHoaMonthly: 550,
    defaultMaintenancePct: 0.5,
    defaultMinSqFt: 1050,
    redfinFilter: 'property-type=condo',
  },
  multi_family: {
    id: 'multi_family',
    label: 'Multi-Family (2–4 Unit)',
    shortLabel: 'Multi-Family',
    priceMultiplier: 1.15,
    defaultHasHoa: false,
    defaultHoaMonthly: 0,
    defaultMaintenancePct: 1.25,
    defaultMinSqFt: 2200,
    redfinFilter: 'property-type=multifamily',
  },
};

export function getPropertyTypeProfile(type?: PropertyType): PropertyTypeProfile {
  return PROPERTY_TYPE_PROFILES[type || 'single_family'] || PROPERTY_TYPE_PROFILES.single_family;
}

export function sumLifestyleExpenses(l: LifestyleExpenses): number {
  return (
    (l.groceries || 0) +
    (l.utilities || 0) +
    (l.carPaymentInsurance || 0) +
    (l.subscriptionsStreaming || 0) +
    (l.diningOutEntertainment || 0) +
    (l.healthMedical || 0) +
    (l.otherMisc || 0)
  );
}

/**
 * Single source of truth for the maximum cashflow-safe monthly housing PITI:
 * based on actual liquid cashflow after lifestyle expenses and rainy-day buffer
 * (concentration risk is reported separately via housingRiskTier rather than hard-clamped).
 */
export function getSafeHousingPitiCap(
  monthlyNetTakeHome: number,
  totalLifestyle: number,
  rainyDayBuffer: number
): number {
  return Math.max(0, monthlyNetTakeHome - totalLifestyle - rainyDayBuffer);
}

export function calcMonthlyPayment(principal: number, annualRatePct: number, termYears: number): number {
  if (principal <= 0 || termYears <= 0) return 0;
  const n = termYears * 12;
  const r = annualRatePct / 100 / 12;
  if (r <= 0) return principal / n;
  return (principal * (r * Math.pow(1 + r, n))) / (Math.pow(1 + r, n) - 1);
}

export interface PropertyPitiParams {
  price: number;
  downPct: number;
  interestRate: number;
  loanTermYears: number;
  propertyTaxRate: number;
  annualInsurance: number;
  pmiAnnualRate?: number; // e.g. 0.0075 for primary, 0.0085 for investment
  customPmiPercent?: number;
  monthlyHoa?: number;
  maintenancePercentAnnual?: number;
}

export function computePropertyPiti(params: PropertyPitiParams): MortgageBreakdown {
  const price = Math.max(0, params.price);
  const downPct = Math.min(100, Math.max(0, params.downPct));
  const downPaymentAmount = price * (downPct / 100);
  const loanAmount = Math.max(0, price - downPaymentAmount);

  const monthlyPrincipalAndInterest = calcMonthlyPayment(loanAmount, params.interestRate, params.loanTermYears);
  const monthlyPropertyTax = (price * (params.propertyTaxRate / 100)) / 12;
  const monthlyInsurance = params.annualInsurance / 12;

  let monthlyPmi = 0;
  if (params.customPmiPercent !== undefined) {
    monthlyPmi = (loanAmount * (params.customPmiPercent / 100)) / 12;
  } else if (downPct < 20) {
    monthlyPmi = (loanAmount * (params.pmiAnnualRate ?? 0.0075)) / 12;
  }

  const monthlyHoa = params.monthlyHoa || 0;
  const monthlyMaintenance = (price * ((params.maintenancePercentAnnual ?? 0) / 100)) / 12;
  const totalMonthlyPiti =
    monthlyPrincipalAndInterest +
    monthlyPropertyTax +
    monthlyInsurance +
    monthlyPmi +
    monthlyHoa +
    monthlyMaintenance;

  return {
    loanAmount,
    downPaymentAmount,
    monthlyPrincipalAndInterest,
    monthlyPropertyTax,
    monthlyInsurance,
    monthlyPmi,
    monthlyHoa,
    monthlyMaintenance,
    totalMonthlyPiti,
  };
}

function calcRemainingBalance(principal: number, annualRatePct: number, termYears: number, monthsElapsed: number): number {
  if (principal <= 0 || termYears <= 0) return 0;
  const n = termYears * 12;
  if (monthsElapsed >= n) return 0;
  const r = annualRatePct / 100 / 12;
  if (r <= 0) return principal * (1 - monthsElapsed / n);
  const factor = Math.pow(1 + r, n);
  const elapsedFactor = Math.pow(1 + r, monthsElapsed);
  return Math.max(0, principal * ((factor - elapsedFactor) / (factor - 1)));
}

export function calculateRentvestBreakdown(inputs: UserHousingInputs): RentvestAnalysis {
  const price = Math.max(0, inputs.rentvestPropertyPrice || 425000);
  const downPct = Math.min(100, Math.max(0, inputs.rentvestDownPaymentPercent ?? 20));
  const closingCosts = Math.round(price * 0.03);
  const rate = inputs.rentvestInterestRate ?? 7.0;
  const term = inputs.rentvestLoanTermYears || 30;
  const zipData = lookupZipCode(inputs.rentvestZipCode || '78704', inputs.state);
  const taxRate = inputs.rentvestPropertyTaxRate ?? zipData.propertyTaxRate;

  const piti = computePropertyPiti({
    price,
    downPct,
    interestRate: rate,
    loanTermYears: term,
    propertyTaxRate: taxRate,
    annualInsurance: inputs.rentvestInsuranceAnnual ?? Math.round(price * 0.005),
    pmiAnnualRate: 0.0085,
    monthlyHoa: inputs.rentvestHoaMonthly || 0,
    maintenancePercentAnnual: inputs.rentvestMaintenancePercentAnnual ?? 1.0,
  });

  const {
    downPaymentAmount,
    loanAmount,
    monthlyPrincipalAndInterest,
    monthlyPropertyTax,
    monthlyInsurance,
    monthlyPmi,
    monthlyHoa,
    monthlyMaintenance,
    totalMonthlyPiti: totalPropertyPiti,
  } = piti;
  const totalCashInvested = downPaymentAmount + closingCosts;

  const grossMonthlyRent = Math.max(0, inputs.rentvestExpectedMonthlyRent || 0);
  const vacancyPct = Math.min(50, Math.max(0, inputs.rentvestVacancyPercent ?? 6));
  const mgmtPct = Math.min(30, Math.max(0, inputs.rentvestPropertyMgmtPercent ?? 10));

  const vacancyLossMonthly = grossMonthlyRent * (vacancyPct / 100);
  const collectedRent = Math.max(0, grossMonthlyRent - vacancyLossMonthly);
  const propertyMgmtMonthly = collectedRent * (mgmtPct / 100);
  const effectiveMonthlyRent = Math.max(0, collectedRent - propertyMgmtMonthly);

  // Positive = out-of-pocket monthly top-up; Negative = positive cashflow reducing total housing cost
  const netMonthlyPropertyCarry = totalPropertyPiti - effectiveMonthlyRent;
  const localRent = inputs.currentRent || 3000;
  const combinedMonthlyHousingCost = Math.max(0, localRent + netMonthlyPropertyCarry);

  // Operating NOI (excludes debt service)
  const monthlyOperatingExpenses = monthlyPropertyTax + monthlyInsurance + monthlyHoa + monthlyMaintenance + vacancyLossMonthly + propertyMgmtMonthly;
  const annualNoi = (grossMonthlyRent - monthlyOperatingExpenses) * 12;
  const capRatePercent = price > 0 ? Math.round((annualNoi / price) * 1000) / 10 : 0;

  const annualNetCashflow = -netMonthlyPropertyCarry * 12;
  const cashOnCashReturnPercent = totalCashInvested > 0
    ? Math.round((annualNetCashflow / totalCashInvested) * 1000) / 10
    : 0;

  // 10-Yr Net Worth: Rentvest (Property Equity + Reinvested Positive Cashflow) vs Rent Locally + Invest in S&P 500 (7%)
  const rMkt = 0.07;
  const rHome = 0.035; // Conservative 3.5% out-of-area appreciation
  const propVal10Yr = price * Math.pow(1 + rHome, 10);
  const remBalance10Yr = calcRemainingBalance(loanAmount, rate, term, 120);
  const propEquity10Yr = Math.max(0, propVal10Yr * 0.94 - remBalance10Yr);

  const positiveMonthlyCf = Math.max(0, -netMonthlyPropertyCarry);
  const positiveCfFv = (positiveMonthlyCf * 12) * ((Math.pow(1 + rMkt, 10) - 1) / rMkt);
  const positiveCfInvested = positiveMonthlyCf * 120;
  const positiveCfPostTax = positiveCfInvested + Math.max(0, positiveCfFv - positiveCfInvested) * 0.85;
  const rentvestNetWorth10Yr = Math.round(propEquity10Yr + positiveCfPostTax);

  // Alternative: Keep renting locally and invest the down payment + closing costs + any monthly top-up in S&P 500
  const monthlyTopUp = Math.max(0, netMonthlyPropertyCarry);
  const spxUpfront10Yr = totalCashInvested * Math.pow(1 + rMkt, 10);
  const spxTopUpFv = (monthlyTopUp * 12) * ((Math.pow(1 + rMkt, 10) - 1) / rMkt);
  const spxTotalInvested = totalCashInvested + monthlyTopUp * 120;
  const spxGross10Yr = spxUpfront10Yr + spxTopUpFv;
  const rentAndInvestSpx10Yr = Math.round(spxTotalInvested + Math.max(0, spxGross10Yr - spxTotalInvested) * 0.85);

  // Stress test: if vacancy doubles
  const stressedVacancy = grossMonthlyRent * (Math.min(50, vacancyPct * 2) / 100);
  const stressedCollected = Math.max(0, grossMonthlyRent - stressedVacancy);
  const stressedEffective = Math.max(0, stressedCollected * (1 - mgmtPct / 100));
  const stressedMonthlyCarryIfVacancyDoubles = Math.round(totalPropertyPiti - stressedEffective);

  return {
    propertyPrice: price,
    downPaymentAmount,
    closingCosts,
    totalCashInvested,
    loanAmount,
    monthlyPrincipalAndInterest,
    monthlyPropertyTax,
    monthlyInsurance,
    monthlyPmi,
    monthlyHoa,
    monthlyMaintenance,
    totalPropertyPiti,
    grossMonthlyRent,
    vacancyLossMonthly,
    propertyMgmtMonthly,
    effectiveMonthlyRent,
    netMonthlyPropertyCarry,
    combinedMonthlyHousingCost,
    capRatePercent,
    cashOnCashReturnPercent,
    rentvestNetWorth10Yr,
    rentAndInvestSpx10Yr,
    netWorthDelta10Yr: rentvestNetWorth10Yr - rentAndInvestSpx10Yr,
    stressedMonthlyCarryIfVacancyDoubles,
  };
}

export function calculateBigPurchaseBreakdown(inputs: UserHousingInputs): BigPurchaseAnalysis {
  const price = Math.max(0, inputs.bigPurchasePrice || 55000);
  const isCashPurchase = inputs.bigPurchaseFinancing === 'cash';
  const downPct = isCashPurchase ? 100 : Math.min(100, Math.max(0, inputs.bigPurchaseDownPaymentPercent ?? 20));
  const downPaymentAmount = price * (downPct / 100);
  const loanAmount = isCashPurchase ? 0 : Math.max(0, price - downPaymentAmount);

  const rate = inputs.bigPurchaseInterestRate ?? 6.5;
  const term = inputs.bigPurchaseLoanTermYears || 5;
  const monthlyLoanPayment = isCashPurchase ? 0 : calcMonthlyPayment(loanAmount, rate, term);

  const monthlyUpkeep = Math.max(0, inputs.bigPurchaseMonthlyUpkeep || 0);
  const monthlyIncomeOffset = Math.max(0, inputs.bigPurchaseMonthlyIncomeOffset || 0);
  const netMonthlyPurchaseCost = Math.max(0, monthlyLoanPayment + monthlyUpkeep - monthlyIncomeOffset);
  const baselineHousing = inputs.currentRent || 3000;
  const combinedMonthlyHousingAndPurchase = baselineHousing + netMonthlyPurchaseCost;

  const totalLifestyle = sumLifestyleExpenses(inputs.lifestyle);
  const currentMonthlySurplus = Math.max(100, (inputs.monthlyTakeHome || 9048) - totalLifestyle - baselineHousing);
  const monthsToSaveUpfrontCash = Math.ceil(downPaymentAmount / currentMonthlySurplus);

  // 5-Yr & 10-Yr Cash Outlay, Residual Value & Opportunity Cost (S&P 500 at 7%)
  const loanMonths5Yr = Math.min(60, term * 12);
  const loanMonths10Yr = Math.min(120, term * 12);
  const netUpkeepMonthly = monthlyUpkeep - monthlyIncomeOffset;

  const totalCashOutlay5Yr = Math.round(downPaymentAmount + monthlyLoanPayment * loanMonths5Yr + netUpkeepMonthly * 60);
  const totalCashOutlay10Yr = Math.round(downPaymentAmount + monthlyLoanPayment * loanMonths10Yr + netUpkeepMonthly * 120);

  // Positive depreciation shrinks value; negative depreciation means appreciation
  const depRate = (inputs.bigPurchaseAnnualDepreciationPercent ?? 12) / 100;
  const growthFactor = Math.max(0.05, 1 - depRate);
  const estimatedResidualValue5Yr = Math.round(price * Math.pow(growthFactor, 5));
  const estimatedResidualValue10Yr = Math.round(price * Math.pow(growthFactor, 10));
  const remLoan5Yr = isCashPurchase ? 0 : calcRemainingBalance(loanAmount, rate, term, 60);
  const trueNetCost5Yr = Math.round(totalCashOutlay5Yr - Math.max(0, estimatedResidualValue5Yr - remLoan5Yr));

  // S&P 500 Opportunity Cost (7% annual compounded monthly)
  const rMo = 0.07 / 12;
  let spx5 = downPaymentAmount;
  let spx10 = downPaymentAmount;
  for (let m = 1; m <= 120; m++) {
    const monthlyOutflow = (m <= term * 12 ? monthlyLoanPayment : 0) + Math.max(0, netUpkeepMonthly);
    if (m <= 60) {
      spx5 = spx5 * (1 + rMo) + monthlyOutflow;
    }
    spx10 = spx10 * (1 + rMo) + monthlyOutflow;
  }

  return {
    purchaseName: inputs.bigPurchaseName || 'Big Purchase',
    purchasePrice: price,
    isCashPurchase,
    downPaymentAmount,
    loanAmount,
    monthlyLoanPayment,
    monthlyUpkeep,
    monthlyIncomeOffset,
    netMonthlyPurchaseCost,
    combinedMonthlyHousingAndPurchase,
    monthsToSaveUpfrontCash,
    totalCashOutlay5Yr,
    estimatedResidualValue5Yr,
    trueNetCost5Yr,
    opportunityCostSpx5Yr: Math.round(spx5),
    totalCashOutlay10Yr,
    estimatedResidualValue10Yr,
    opportunityCostSpx10Yr: Math.round(spx10),
  };
}

export function calculateMortgagePiti(inputs: UserHousingInputs): MortgageBreakdown {
  const homePrice = inputs.targetHomePrice || 850000;
  const zipData = lookupZipCode(inputs.zipCode, inputs.state);
  return computePropertyPiti({
    price: homePrice,
    downPct: inputs.downPaymentPercent ?? 20,
    interestRate: inputs.interestRate || 6.5,
    loanTermYears: inputs.loanTermYears || 30,
    propertyTaxRate: inputs.propertyTaxRate || zipData.propertyTaxRate,
    annualInsurance: inputs.homeInsuranceAnnual || Math.round(homePrice * 0.0045),
    pmiAnnualRate: 0.0075,
    customPmiPercent: inputs.customPmiPercent,
    monthlyHoa: (inputs.hasHoa ?? true) ? (inputs.hoaMonthly || 0) : 0,
    maintenancePercentAnnual: (inputs.includeMaintenanceInPiti ?? true) ? (inputs.maintenancePercentAnnual ?? 1.0) : 0,
  });
}

export function generateRedfinMlsUrl(
  zipCode: string,
  beds: number,
  baths: number,
  maxPrice: number,
  propertyType?: PropertyType
): string {
  const cleanZip = zipCode.trim() || '95113';
  const typeFilter = propertyType ? `${getPropertyTypeProfile(propertyType).redfinFilter},` : '';
  return `https://www.redfin.com/zipcode/${cleanZip}/filter/${typeFilter}bedrooms=${beds},baths-min=${baths},max-price=${Math.round(maxPrice)}`;
}

export function analyzeHousePoorStatus(inputs: UserHousingInputs): HousePoorAnalysis {
  const mode = inputs.assetType || 'primary_home';
  const monthlyNetTakeHome = inputs.monthlyTakeHome || 9048;
  const rainyDayBufferTarget = inputs.rainyDayBufferTarget ?? 500;
  const salaryRaisePct = inputs.annualSalaryRaisePercent ?? 3.0;

  // 1. Total Non-Housing Lifestyle Expenses
  const l = inputs.lifestyle;
  const totalLifestyleExpenses = sumLifestyleExpenses(l);

  const surplusCashBeforeHousing = Math.max(0, monthlyNetTakeHome - totalLifestyleExpenses);

  // 2. Mode-specific monthly cost & asset breakdown
  const mortgage = calculateMortgagePiti(inputs);
  const rentvest = mode === 'rentvest' ? calculateRentvestBreakdown(inputs) : undefined;
  const bigPurchase = mode === 'big_purchase' ? calculateBigPurchaseBreakdown(inputs) : undefined;

  const monthlyRentHousingCost = inputs.currentRent || 3000;
  const monthlyBuyHousingCost =
    mode === 'rentvest' && rentvest
      ? rentvest.combinedMonthlyHousingCost
      : mode === 'big_purchase' && bigPurchase
      ? bigPurchase.combinedMonthlyHousingAndPurchase
      : mortgage.totalMonthlyPiti;

  const leftoverCashBufferBuy = surplusCashBeforeHousing - monthlyBuyHousingCost;
  const housingNetPercentBuy = monthlyNetTakeHome > 0 ? (monthlyBuyHousingCost / monthlyNetTakeHome) * 100 : 0;
  const monthlyRsuNet = Math.max(0, Math.min(monthlyNetTakeHome, Math.round(inputs.monthlyRsuNet || 0)));
  const baseMonthlyNetTakeHome = Math.max(0, monthlyNetTakeHome - monthlyRsuNet);
  const baseOnlyLeftoverCashBufferBuy = baseMonthlyNetTakeHome - totalLifestyleExpenses - monthlyBuyHousingCost;

  // Separate Cashflow Affordability from Concentration Risk:
  // - Comfortable: buffer met & <= 35% of net take-home
  // - HCOL Stretch: buffer met & 35%–55% of net take-home (common in Bay Area / NYC)
  // - House-Poor: below rainy-day buffer OR > 55% of net take-home
  const housingRiskTier: 'comfortable' | 'hcol_stretch' | 'house_poor' =
    leftoverCashBufferBuy < rainyDayBufferTarget || housingNetPercentBuy > 55
      ? 'house_poor'
      : housingNetPercentBuy > 35
      ? 'hcol_stretch'
      : 'comfortable';
  const isHousePoorBuy = housingRiskTier === 'house_poor';
  const isReadyToBuyToday = leftoverCashBufferBuy >= rainyDayBufferTarget;

  // 3. Baseline Housing (Renting / Before Purchase) Buffer
  const leftoverCashBufferRent = surplusCashBeforeHousing - monthlyRentHousingCost;
  const housingNetPercentRent = monthlyNetTakeHome > 0 ? (monthlyRentHousingCost / monthlyNetTakeHome) * 100 : 0;

  // Monthly Cash Flow Difference vs Baseline Housing
  const monthlyRentSavings = monthlyBuyHousingCost - monthlyRentHousingCost;

  // 4. Multi-Year Readiness Simulation (Years 0 to 7)
  const currentYear = new Date().getFullYear();
  const activePrice =
    mode === 'rentvest' && rentvest
      ? rentvest.propertyPrice
      : mode === 'big_purchase' && bigPurchase
      ? bigPurchase.purchasePrice
      : (inputs.targetHomePrice || 850000);
  const baseDownPayment =
    mode === 'rentvest' && rentvest
      ? rentvest.downPaymentAmount
      : mode === 'big_purchase' && bigPurchase
      ? bigPurchase.downPaymentAmount
      : mortgage.downPaymentAmount;
  const monthlySavingsWhileWaiting =
    inputs.monthlyDownPaymentSavings ??
    Math.max(500, leftoverCashBufferRent > 0 ? Math.min(leftoverCashBufferRent, 1500) : 500);

  const readinessTimeline = [];
  let readinessYear = 0;
  let foundReadiness = false;

  for (let yr = 0; yr <= 7; yr++) {
    const simTakeHome = Math.round(monthlyNetTakeHome * Math.pow(1 + salaryRaisePct / 100, yr));
    const extraDownPayment = yr * 12 * monthlySavingsWhileWaiting;
    const simTotalDownPayment = baseDownPayment + extraDownPayment;
    const simLoanAmount = Math.max(0, activePrice - simTotalDownPayment);

    let simMonthlyObligation = 0;
    if (mode === 'rentvest' && rentvest) {
      const simPi = calcMonthlyPayment(simLoanAmount, inputs.rentvestInterestRate ?? 7.0, inputs.rentvestLoanTermYears || 30);
      const simPmi = activePrice > 0 && simTotalDownPayment / activePrice < 0.2 ? (simLoanAmount * 0.0085) / 12 : 0;
      const simPropPiti = simPi + rentvest.monthlyPropertyTax + rentvest.monthlyInsurance + simPmi + rentvest.monthlyHoa + rentvest.monthlyMaintenance;
      simMonthlyObligation = Math.round(Math.max(0, monthlyRentHousingCost + (simPropPiti - rentvest.effectiveMonthlyRent)));
    } else if (mode === 'big_purchase' && bigPurchase) {
      const simLoanPay = bigPurchase.isCashPurchase
        ? 0
        : calcMonthlyPayment(simLoanAmount, inputs.bigPurchaseInterestRate ?? 6.5, inputs.bigPurchaseLoanTermYears || 5);
      const simNetPurchase = Math.max(0, simLoanPay + bigPurchase.monthlyUpkeep - bigPurchase.monthlyIncomeOffset);
      simMonthlyObligation = Math.round(monthlyRentHousingCost + simNetPurchase);
    } else {
      const simPi = calcMonthlyPayment(simLoanAmount, inputs.interestRate || 6.5, inputs.loanTermYears || 30);
      const zipData = lookupZipCode(inputs.zipCode, inputs.state);
      const simTax = (activePrice * ((inputs.propertyTaxRate || zipData.propertyTaxRate) / 100)) / 12;
      const simIns = (inputs.homeInsuranceAnnual || Math.round(activePrice * 0.0045)) / 12;
      const simPmi = activePrice > 0 && simTotalDownPayment / activePrice < 0.2 ? (simLoanAmount * 0.0075) / 12 : 0;
      const simHoa = (inputs.hasHoa ?? true) ? (inputs.hoaMonthly || 0) : 0;
      const simMaint = (inputs.includeMaintenanceInPiti ?? true) ? (activePrice * ((inputs.maintenancePercentAnnual ?? 1.0) / 100)) / 12 : 0;
      simMonthlyObligation = Math.round(simPi + simTax + simIns + simPmi + simHoa + simMaint);
    }

    const simSurplus = Math.round(simTakeHome - totalLifestyleExpenses - simMonthlyObligation);
    const isReady = simSurplus >= rainyDayBufferTarget;

    if (isReady && !foundReadiness) {
      readinessYear = yr;
      foundReadiness = true;
    }

    readinessTimeline.push({
      year: yr,
      calendarYear: currentYear + yr,
      monthlyTakeHome: simTakeHome,
      totalDownPaymentSaved: Math.round(simTotalDownPayment),
      loanAmount: Math.round(simLoanAmount),
      monthlyPiti: simMonthlyObligation,
      lifestyleExpenses: totalLifestyleExpenses,
      monthlyCashflowSurplus: simSurplus,
      isReadyToBuy: isReady,
    });
  }

  if (!foundReadiness) {
    readinessYear = 7;
  }

  // 5. Mode-Aware Decision Verdict Logic
  let verdictStatus: 'buy' | 'caution' | 'rent_recommended' = 'buy';
  let verdictTitle = '';
  let verdictMessage = '';

  if (mode === 'rentvest' && rentvest) {
    if (isReadyToBuyToday) {
      verdictStatus = 'buy';
      verdictTitle = rentvest.netMonthlyPropertyCarry <= 0
        ? '🟢 RENTVESTING WORKS TODAY (CASHFLOW POSITIVE!)'
        : '🟢 RENTVESTING FITS YOUR BUDGET TODAY!';
      verdictMessage = rentvest.netMonthlyPropertyCarry <= 0
        ? `Keeping your $${Math.round(monthlyRentHousingCost).toLocaleString()}/mo local rent and buying in ${inputs.rentvestZipCode} generates +$${Math.round(-rentvest.netMonthlyPropertyCarry).toLocaleString()}/mo net rental cashflow — leaving a +$${Math.round(leftoverCashBufferBuy).toLocaleString()}/mo total buffer!`
        : `Keeping your $${Math.round(monthlyRentHousingCost).toLocaleString()}/mo local rent plus a $${Math.round(rentvest.netMonthlyPropertyCarry).toLocaleString()}/mo out-of-area property top-up still leaves +$${Math.round(leftoverCashBufferBuy).toLocaleString()}/mo in cashflow buffer (above your $${rainyDayBufferTarget}/mo target).`;
    } else if (foundReadiness) {
      verdictStatus = 'caution';
      verdictTitle = `🎯 RENTVEST ROADMAP: READY IN YEAR ${readinessYear} (${currentYear + readinessYear})`;
      verdictMessage = `Covering local rent + this out-of-area property today leaves $${Math.round(leftoverCashBufferBuy).toLocaleString()}/mo buffer. With ${salaryRaisePct}% annual raises and extra down payment savings, you hit comfortable cashflow in Year ${readinessYear} (${currentYear + readinessYear}).`;
    } else {
      verdictStatus = 'rent_recommended';
      verdictTitle = '⚠️ TIGHT CASHFLOW — LOWER PRICE OR HIGHER YIELD NEEDED';
      verdictMessage = `Local rent ($${Math.round(monthlyRentHousingCost).toLocaleString()}/mo) plus this property's $${Math.round(rentvest.netMonthlyPropertyCarry).toLocaleString()}/mo monthly top-up squeezes your buffer to $${Math.round(leftoverCashBufferBuy).toLocaleString()}/mo. Look for a higher rent-to-price market or larger down payment.`;
    }
  } else if (mode === 'big_purchase' && bigPurchase) {
    if (isReadyToBuyToday) {
      verdictStatus = 'buy';
      verdictTitle = `🟢 "${bigPurchase.purchaseName.toUpperCase()}" FITS YOUR CASHFLOW TODAY!`;
      verdictMessage = bigPurchase.isCashPurchase
        ? `Paying cash keeps your monthly impact to $${Math.round(bigPurchase.netMonthlyPurchaseCost).toLocaleString()}/mo (upkeep), leaving +$${Math.round(leftoverCashBufferBuy).toLocaleString()}/mo buffer. At your current surplus, you can save the $${Math.round(bigPurchase.downPaymentAmount).toLocaleString()} cash price in ~${bigPurchase.monthsToSaveUpfrontCash} months.`
        : `Adding $${Math.round(bigPurchase.netMonthlyPurchaseCost).toLocaleString()}/mo on top of your $${Math.round(monthlyRentHousingCost).toLocaleString()}/mo housing still leaves +$${Math.round(leftoverCashBufferBuy).toLocaleString()}/mo in rainy-day buffer (above your $${rainyDayBufferTarget}/mo target).`;
    } else if (foundReadiness) {
      verdictStatus = 'caution';
      verdictTitle = `🎯 WAIT & SAVE: COMFORTABLE IN YEAR ${readinessYear} (${currentYear + readinessYear})`;
      verdictMessage = `Adding $${Math.round(bigPurchase.netMonthlyPurchaseCost).toLocaleString()}/mo today drops your cash buffer to $${Math.round(leftoverCashBufferBuy).toLocaleString()}/mo. Waiting until Year ${readinessYear} (${currentYear + readinessYear}) with a bigger down payment keeps your lifestyle and savings intact.`;
    } else {
      verdictStatus = 'rent_recommended';
      verdictTitle = `🚨 OVER-EXTENDED — SCALE DOWN "${bigPurchase.purchaseName.toUpperCase()}"`;
      verdictMessage = `On top of your $${Math.round(monthlyRentHousingCost).toLocaleString()}/mo housing and $${Math.round(totalLifestyleExpenses).toLocaleString()}/mo lifestyle, this purchase leaves $${Math.round(leftoverCashBufferBuy).toLocaleString()}/mo buffer. Consider a lower price point or paying more upfront.`;
    }
  } else {
    if (isReadyToBuyToday) {
      verdictStatus = 'buy';
      verdictTitle = '🟢 YOU ARE READY TO BUY TODAY!';
      verdictMessage = `Buying this home leaves you with a healthy +$${Math.round(leftoverCashBufferBuy).toLocaleString()}/mo cashflow surplus after all PITI and lifestyle expenses (exceeding your $${rainyDayBufferTarget}/mo rainy day buffer target)!`;
    } else if (foundReadiness) {
      verdictStatus = 'caution';
      verdictTitle = `🎯 HUMBLE ROADMAP: READY TO BUY IN YEAR ${readinessYear} (${currentYear + readinessYear})`;
      verdictMessage = `Buying today leaves only $${Math.round(leftoverCashBufferBuy).toLocaleString()}/mo in cash buffer. But with ${salaryRaisePct}% annual salary raises and saving while renting, you will be 100% ready to buy comfortably in Year ${readinessYear} (${currentYear + readinessYear}) with a +$${Math.round(readinessTimeline[readinessYear]?.monthlyCashflowSurplus || 0).toLocaleString()}/mo surplus!`;
    } else {
      verdictStatus = 'rent_recommended';
      verdictTitle = '🏠 RENT TODAY & BUILD DOWN PAYMENT';
      verdictMessage = `Buying today leaves your monthly cashflow tight ($${Math.round(leftoverCashBufferBuy).toLocaleString()}/mo buffer). We recommend renting today while accumulating a larger down payment to reach comfortable ownership!`;
    }
  }

  // 6. Max Safe Purchase Price calculation
  let maxSafeHomePrice = 0;
  if (mode === 'rentvest' && rentvest) {
    const maxAffordableTopUp = Math.max(0, surplusCashBeforeHousing - monthlyRentHousingCost - rainyDayBufferTarget);
    const maxAffordablePropertyPiti = Math.max(500, rentvest.effectiveMonthlyRent + maxAffordableTopUp);
    maxSafeHomePrice = Math.round(rentvest.propertyPrice * (maxAffordablePropertyPiti / Math.max(1, rentvest.totalPropertyPiti)));
  } else if (mode === 'big_purchase' && bigPurchase) {
    const maxAffordablePurchaseMonthly = Math.max(0, surplusCashBeforeHousing - monthlyRentHousingCost - rainyDayBufferTarget);
    if (bigPurchase.isCashPurchase) {
      maxSafeHomePrice = Math.round(maxAffordablePurchaseMonthly * 24); // 2-year cash savings capacity benchmark
    } else {
      const maxLoanMonthly = Math.max(0, maxAffordablePurchaseMonthly - bigPurchase.monthlyUpkeep + bigPurchase.monthlyIncomeOffset);
      const monthlyPerDollar = calcMonthlyPayment(1 - (inputs.bigPurchaseDownPaymentPercent ?? 20) / 100, inputs.bigPurchaseInterestRate ?? 6.5, inputs.bigPurchaseLoanTermYears || 5);
      maxSafeHomePrice = monthlyPerDollar > 0 ? Math.round(maxLoanMonthly / monthlyPerDollar) : 0;
    }
  } else {
    const targetMaxMonthlyPiti = Math.max(1000, getSafeHousingPitiCap(monthlyNetTakeHome, totalLifestyleExpenses, rainyDayBufferTarget));
    maxSafeHomePrice = Math.round((inputs.targetHomePrice || 850000) * (targetMaxMonthlyPiti / Math.max(1, monthlyBuyHousingCost)));
  }

  // 7. Stage 1 & 2: Hedonic Physical Spec Mapping (uses out-of-area ZIP in rentvest mode)
  const activeZip = mode === 'rentvest' ? (inputs.rentvestZipCode || '78704') : inputs.zipCode;
  const zipRegionData = lookupZipCode(activeZip, inputs.state);
  const ppsqft = zipRegionData.avgPricePerSqFt || 450;
  const affordableSqFt = Math.round(maxSafeHomePrice / ppsqft);
  let estimatedBeds = 3;
  let estimatedBaths = 2;

  if (affordableSqFt < 1000) {
    estimatedBeds = 1;
    estimatedBaths = 1;
  } else if (affordableSqFt < 1400) {
    estimatedBeds = 2;
    estimatedBaths = 2;
  } else if (affordableSqFt < 2000) {
    estimatedBeds = 3;
    estimatedBaths = 2;
  } else if (affordableSqFt < 2800) {
    estimatedBeds = 4;
    estimatedBaths = 2.5;
  } else {
    estimatedBeds = 4;
    estimatedBaths = 3.5;
  }

  const hedonicSpecMapping: HedonicSpecMapping = {
    affordableSqFt,
    estimatedBeds,
    estimatedBaths,
    pricePerSqFt: ppsqft,
    zipCode: zipRegionData.zip,
    cityName: zipRegionData.city,
  };

  // 8. Stage 3: Lifestyle Expense Optimization Matrix
  const monthlyPaymentGap = Math.max(0, monthlyBuyHousingCost + rainyDayBufferTarget - surplusCashBeforeHousing);
  const discretionaryCategories = [
    { category: 'diningOutEntertainment', label: 'Dining Out & Entertainment', currentAmount: l.diningOutEntertainment || 0 },
    { category: 'subscriptionsStreaming', label: 'Subscriptions & Streaming', currentAmount: l.subscriptionsStreaming || 0 },
    { category: 'otherMisc', label: 'Other Miscellaneous Spend', currentAmount: l.otherMisc || 0 },
    { category: 'groceries', label: 'Groceries (Optimization)', currentAmount: l.groceries || 0 },
  ];

  let remainingGapToBridge = monthlyPaymentGap;
  const categoryTrims = [];
  let totalTrimmed = 0;

  for (const cat of discretionaryCategories) {
    if (remainingGapToBridge <= 0 || cat.currentAmount <= 0) {
      categoryTrims.push({
        ...cat,
        recommendedTrim: 0,
        newAmount: cat.currentAmount,
      });
      continue;
    }

    const maxTrimPossible = Math.round(cat.currentAmount * 0.6);
    const trimAmount = Math.min(remainingGapToBridge, maxTrimPossible);
    remainingGapToBridge -= trimAmount;
    totalTrimmed += trimAmount;

    categoryTrims.push({
      ...cat,
      recommendedTrim: trimAmount,
      newAmount: cat.currentAmount - trimAmount,
    });
  }

  const expenseOptimization: ExpenseOptimizationRecommendation = {
    monthlyPaymentGap: Math.round(monthlyPaymentGap),
    categoryTrims,
    totalTrimmed: Math.round(totalTrimmed),
    canBridgeGap100Percent: remainingGapToBridge <= 0,
  };

  // 9. Stage 4: Stress Test & Reserve Buffer Metrics
  const grossMonthlyIncomeEst = monthlyNetTakeHome / 0.70;
  const housingExpenseRatio = (monthlyBuyHousingCost / grossMonthlyIncomeEst) * 100;
  const totalMonthlyLivingCost = monthlyBuyHousingCost + totalLifestyleExpenses;
  const reserveBufferMonths = leftoverCashBufferBuy > 0 ? (leftoverCashBufferBuy * 12) / totalMonthlyLivingCost : 0;

  let riskLevel: 'low' | 'moderate' | 'house_poor' = 'low';
  let riskLabel = 'Low Risk — Safe Cash Cushion';

  if (leftoverCashBufferBuy < 0 || housingExpenseRatio > 45) {
    riskLevel = 'house_poor';
    riskLabel = 'High Risk — Cashflow Deficit / House Poor';
  } else if (leftoverCashBufferBuy < rainyDayBufferTarget || housingExpenseRatio > 35) {
    riskLevel = 'moderate';
    riskLabel = 'Moderate Risk — Tight Daily Buffer';
  }

  const stressTestMetrics: StressTestMetrics = {
    reserveBufferMonths: Math.round(reserveBufferMonths * 10) / 10,
    housingExpenseRatio: Math.round(housingExpenseRatio * 10) / 10,
    riskLevel,
    riskLabel,
  };

  // 10. 5 Institutional Financial Engineering Layers (Primary Home)
  const homePrice = inputs.targetHomePrice || 850000;
  // Layer 1: Unrecoverable Costs Equation
  const interestYear1Monthly = (mortgage.loanAmount * ((inputs.interestRate || 6.5) / 100)) / 12;
  const principalYear1Monthly = Math.max(0, mortgage.monthlyPrincipalAndInterest - interestYear1Monthly);
  const capitalOpportunityCostMonthly = Math.round((mortgage.downPaymentAmount + (homePrice * 0.03)) * (0.05 / 12)); // 5% net forgone yield / 12
  const unrecoverableBuyMonthly = Math.round(
    interestYear1Monthly +
    mortgage.monthlyPropertyTax +
    mortgage.monthlyInsurance +
    mortgage.monthlyHoa +
    mortgage.monthlyMaintenance +
    mortgage.monthlyPmi +
    capitalOpportunityCostMonthly
  );
  const unrecoverableRentMonthly = Math.round(monthlyRentHousingCost);
  const unrecoverableDeltaMonthly = unrecoverableBuyMonthly - unrecoverableRentMonthly;

  // Layer 2: Dynamic Tax Shield Engine
  const annualInterest = interestYear1Monthly * 12;
  const annualPropertyTax = mortgage.monthlyPropertyTax * 12;
  const itemizedDeductionsAnnual = annualInterest + Math.min(annualPropertyTax, 10000); // SALT $10k cap
  const standardDeduction = 14600; // Federal Standard Deduction
  const marginalTaxRate = 0.32; // Combined Federal + State marginal rate
  const taxShieldAnnualRefund = Math.max(0, itemizedDeductionsAnnual - standardDeduction) * marginalTaxRate;
  const taxShieldMonthlyRefund = Math.round(taxShieldAnnualRefund / 12);
  const afterTaxMonthlyPiti = Math.max(0, monthlyBuyHousingCost - taxShieldMonthlyRefund);

  // Layer 3: Crossover Horizon (T*) Break-Even Solver
  let crossoverBreakEvenYear = 4;
  let cumUnrecBuy = 0;
  let cumRent = 0;
  for (let yr = 1; yr <= 15; yr++) {
    const yrRent = monthlyRentHousingCost * 12 * Math.pow(1.035, yr - 1);
    const yrUnrecBuy = unrecoverableBuyMonthly * 12 * Math.pow(1.02, yr - 1);
    cumRent += yrRent;
    cumUnrecBuy += yrUnrecBuy;
    if (cumUnrecBuy <= cumRent && crossoverBreakEvenYear === 4) {
      crossoverBreakEvenYear = yr;
    }
  }

  // Layer 4: Terminal Net Worth NPV Differential (10-Yr)
  const rMkt = 0.07;
  const rHome = 0.04;
  const upfrontCapital = mortgage.downPaymentAmount + Math.round(homePrice * 0.03);

  // Rent Portfolio calculation (Upfront capital + monthly savings invested in stocks)
  const rentMonthlySavings = Math.max(0, monthlyRentSavings);
  const rentAnnualSavings = rentMonthlySavings * 12;
  const rentSavingsFv = rMkt > 0 
    ? rentAnnualSavings * ((Math.pow(1 + rMkt, 10) - 1) / rMkt)
    : rentAnnualSavings * 10;
  const upfrontCap10Yr = upfrontCapital * Math.pow(1 + rMkt, 10);
  const totalRentVal = upfrontCap10Yr + rentSavingsFv;
  const totalRentCapitalInvested = upfrontCapital + (rentAnnualSavings * 10);
  const rentCapGains = Math.max(0, totalRentVal - totalRentCapitalInvested);
  const terminalNetWorthRent10Yr = Math.round(totalRentCapitalInvested + (rentCapGains * 0.85));

  // Buy Portfolio calculation (Home equity post-selling fee + buy monthly savings if rent > buy)
  const homeVal10Yr = homePrice * Math.pow(1 + rHome, 10);
  const buyEquity10Yr = (homeVal10Yr * 0.94) - (mortgage.loanAmount * 0.78);
  const buyMonthlySavings = Math.max(0, -monthlyRentSavings);
  const buyAnnualSavings = buyMonthlySavings * 12;
  const buySavingsFv = rMkt > 0 
    ? buyAnnualSavings * ((Math.pow(1 + rMkt, 10) - 1) / rMkt)
    : buyAnnualSavings * 10;
  const buyCapGains = Math.max(0, buySavingsFv - (buyAnnualSavings * 10));
  const buySavingsPostTax = (buyAnnualSavings * 10) + (buyCapGains * 0.85);
  const terminalNetWorthBuy10Yr = Math.round(buyEquity10Yr + buySavingsPostTax);
  const terminalNetWorthDelta10Yr = terminalNetWorthBuy10Yr - terminalNetWorthRent10Yr;

  // Layer 5: Monte Carlo Simulation (1,000 Iterations)
  let monteCarloWins = 0;
  const iterations = 1000;
  for (let i = 0; i < iterations; i++) {
    // Random home appreciation: mu = 4.0%, std = 3.5%
    const randApprec = 0.04 + (Math.random() - 0.5) * 0.07;
    // Random market return: mu = 7.0%, std = 10.0%
    const randMkt = Math.max(-0.05, 0.07 + (Math.random() - 0.5) * 0.20);
    // Random repair shock: 15% probability of a $4,000 repair shock
    const repairShock = Math.random() < 0.15 ? 4000 : 0;

    // Rent Simulation with market return
    const simRentUpfront = upfrontCapital * Math.pow(1 + randMkt, 10);
    const simRentSavingsFv = randMkt !== 0
      ? rentAnnualSavings * ((Math.pow(1 + randMkt, 10) - 1) / randMkt)
      : rentAnnualSavings * 10;
    const simRentTotal = simRentUpfront + simRentSavingsFv;
    const simRentCapGains = Math.max(0, simRentTotal - totalRentCapitalInvested);
    const simRentNw = totalRentCapitalInvested + (simRentCapGains * 0.85);

    // Buy Simulation with home appreciation and stock return on surplus cash
    const simBuyHomeVal = homePrice * Math.pow(1 + randApprec, 10);
    const simBuyEquity = (simBuyHomeVal * 0.94) - (mortgage.loanAmount * 0.78) - repairShock;
    const simBuySavingsFv = randMkt !== 0
      ? buyAnnualSavings * ((Math.pow(1 + randMkt, 10) - 1) / randMkt)
      : buyAnnualSavings * 10;
    const simBuyCapGains = Math.max(0, simBuySavingsFv - (buyAnnualSavings * 10));
    const simBuySavingsPostTax = (buyAnnualSavings * 10) + (simBuyCapGains * 0.85);
    const simBuyNw = simBuyEquity + simBuySavingsPostTax;

    if (simBuyNw >= simRentNw) {
      monteCarloWins++;
    }
  }
  const monteCarloConfidenceScore = Math.round((monteCarloWins / iterations) * 100);

  const institutional: InstitutionalAnalysis = {
    unrecoverableBuyMonthly,
    unrecoverableRentMonthly,
    unrecoverableDeltaMonthly,
    capitalOpportunityCostMonthly: Math.round(capitalOpportunityCostMonthly),
    principalEquityPaydownMonthly: Math.round(principalYear1Monthly),
    taxShieldMonthlyRefund,
    afterTaxMonthlyPiti,
    crossoverBreakEvenYear,
    terminalNetWorthBuy10Yr,
    terminalNetWorthRent10Yr,
    terminalNetWorthDelta10Yr,
    monteCarloConfidenceScore,
    monteCarloIterations: iterations,
  };

  const mlsSearchUrl = generateRedfinMlsUrl(
    mode === 'rentvest' ? (inputs.rentvestZipCode || '78704') : inputs.zipCode,
    inputs.targetBeds,
    inputs.targetBaths,
    mode === 'rentvest' ? (inputs.rentvestPropertyPrice || 425000) : inputs.targetHomePrice,
    mode === 'primary_home' ? inputs.propertyType : undefined
  );

  return {
    monthlyNetTakeHome,
    totalLifestyleExpenses,
    surplusCashBeforeHousing,
    rainyDayBufferTarget,
    monthlyBuyHousingCost,
    leftoverCashBufferBuy,
    housingNetPercentBuy,
    isHousePoorBuy,
    housingRiskTier,
    monthlyRsuNet,
    baseMonthlyNetTakeHome,
    baseOnlyLeftoverCashBufferBuy,
    monthlyRentHousingCost,
    leftoverCashBufferRent,
    housingNetPercentRent,
    monthlyRentSavings,
    verdictStatus,
    verdictTitle,
    verdictMessage,
    isReadyToBuyToday,
    readinessYear,
    readinessTimeline,
    hedonicSpecMapping,
    expenseOptimization,
    stressTestMetrics,
    institutional,
    rentvest,
    bigPurchase,
    maxSafeHomePrice,
    mlsSearchUrl,
  };
}
