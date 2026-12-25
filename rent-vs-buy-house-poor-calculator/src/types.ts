export interface LifestyleExpenses {
  groceries: number;
  utilities: number;
  carPaymentInsurance: number;
  subscriptionsStreaming: number;
  diningOutEntertainment: number;
  healthMedical: number;
  otherMisc: number;
}

export type AssetCategory = 'primary_home' | 'rentvest' | 'big_purchase';
export type PropertyType = 'single_family' | 'townhouse' | 'condo' | 'multi_family';
export type BigPurchasePreset = 'vehicle' | 'renovation' | 'second_home' | 'custom';

export interface UserHousingInputs {
  monthlyTakeHome: number; // Total liquid net cash in hand per month (Base + Bonus + RSU net)
  monthlyRsuNet?: number; // Portion of monthlyTakeHome coming from vested RSU net cash
  payFrequency: 'monthly' | 'biweekly';
  state: string;

  // Selected Planning Mode
  assetType: AssetCategory;

  // Baseline Housing (Rent in primary_home/rentvest; Rent or Current Mortgage in big_purchase)
  isRenter: boolean;
  currentRent: number;

  // Mode 1: Primary Home Specs
  propertyType?: PropertyType;
  zipCode: string;
  cityName?: string;
  targetBeds: number;
  targetBaths: number;
  minSqFt: number;
  minLotSqFt: number;
  
  targetHomePrice: number;
  downPaymentPercent: number; // e.g. 20
  interestRate: number; // e.g. 6.5
  loanTermYears: number; // 15, 20, or 30 (default 30)
  
  propertyTaxRate: number; // e.g. 1.25 for 1.25%
  homeInsuranceAnnual: number;
  hasHoa: boolean; // default true/false
  hoaMonthly: number;
  includeMaintenanceInPiti: boolean; // default true
  maintenancePercentAnnual: number; // e.g. 1.0%
  customPmiPercent?: number; // optional custom PMI % override

  // Mode 2: Rentvesting (Rent Locally + Buy Outside City)
  rentvestZipCode: string;
  rentvestCityName: string;
  rentvestPropertyPrice: number;
  rentvestDownPaymentPercent: number;
  rentvestInterestRate: number;
  rentvestLoanTermYears: number;
  rentvestPropertyTaxRate: number;
  rentvestInsuranceAnnual: number;
  rentvestHoaMonthly: number;
  rentvestMaintenancePercentAnnual: number;
  rentvestExpectedMonthlyRent: number;
  rentvestPropertyMgmtPercent: number;
  rentvestVacancyPercent: number;

  // Mode 3: Big Purchase Stress-Test (Additive on top of current housing)
  bigPurchasePreset: BigPurchasePreset;
  bigPurchaseName: string;
  bigPurchasePrice: number;
  bigPurchaseFinancing: 'loan' | 'cash';
  bigPurchaseDownPaymentPercent: number;
  bigPurchaseInterestRate: number;
  bigPurchaseLoanTermYears: number;
  bigPurchaseMonthlyUpkeep: number;
  bigPurchaseMonthlyIncomeOffset: number;
  bigPurchaseAnnualDepreciationPercent: number; // positive = depreciates, negative = appreciates

  // Non-Housing Lifestyle Expenses
  lifestyle: LifestyleExpenses;

  // Readiness Levers
  rainyDayBufferTarget?: number; // default $500 or $1000
  annualSalaryRaisePercent?: number; // default 3%
  monthlyDownPaymentSavings?: number; // monthly savings toward goal
}

export interface HomeReadinessPoint {
  year: number;
  calendarYear: number;
  monthlyTakeHome: number;
  totalDownPaymentSaved: number;
  loanAmount: number;
  monthlyPiti: number;
  lifestyleExpenses: number;
  monthlyCashflowSurplus: number; // Take Home - Lifestyle - PITI
  isReadyToBuy: boolean;
}

export interface MortgageBreakdown {
  loanAmount: number;
  downPaymentAmount: number;
  monthlyPrincipalAndInterest: number;
  monthlyPropertyTax: number;
  monthlyInsurance: number;
  monthlyPmi: number;
  monthlyHoa: number;
  monthlyMaintenance: number;
  totalMonthlyPiti: number;
}

export interface HousePoorAnalysis {
  monthlyNetTakeHome: number;
  totalLifestyleExpenses: number;
  surplusCashBeforeHousing: number;

  // Rainy Day Buffer Target
  rainyDayBufferTarget: number;

  // Buying metrics
  monthlyBuyHousingCost: number;
  leftoverCashBufferBuy: number;
  housingNetPercentBuy: number;
  isHousePoorBuy: boolean;
  housingRiskTier: 'comfortable' | 'hcol_stretch' | 'house_poor';

  // RSU vs Base-Pay Stress Test
  monthlyRsuNet: number;
  baseMonthlyNetTakeHome: number;
  baseOnlyLeftoverCashBufferBuy: number;

  // Renting metrics
  monthlyRentHousingCost: number;
  leftoverCashBufferRent: number;
  housingNetPercentRent: number;

  // Monthly savings of renting vs buying
  monthlyRentSavings: number; // buy cost - rent cost

  // Recommendation status
  verdictStatus: 'buy' | 'caution' | 'rent_recommended';
  verdictTitle: string;
  verdictMessage: string;

  // Readiness Roadmap
  isReadyToBuyToday: boolean;
  readinessYear: number; // 0 = today, 1 = year 1, etc.
  readinessTimeline: HomeReadinessPoint[];

  // 4-Stage Multi-Variable Model Metrics
  hedonicSpecMapping: HedonicSpecMapping;
  expenseOptimization: ExpenseOptimizationRecommendation;
  stressTestMetrics: StressTestMetrics;

  // 5 Institutional-Grade Layers (Primary Home)
  institutional: InstitutionalAnalysis;

  // Mode-specific breakdowns
  rentvest?: RentvestAnalysis;
  bigPurchase?: BigPurchaseAnalysis;

  // Safe Max Purchase Price
  maxSafeHomePrice: number;

  // Live MLS URL
  mlsSearchUrl: string;
}

export interface RentvestAnalysis {
  propertyPrice: number;
  downPaymentAmount: number;
  closingCosts: number;
  totalCashInvested: number;
  loanAmount: number;
  monthlyPrincipalAndInterest: number;
  monthlyPropertyTax: number;
  monthlyInsurance: number;
  monthlyPmi: number;
  monthlyHoa: number;
  monthlyMaintenance: number;
  totalPropertyPiti: number;

  grossMonthlyRent: number;
  vacancyLossMonthly: number;
  propertyMgmtMonthly: number;
  effectiveMonthlyRent: number;

  // Positive = out-of-pocket monthly top-up; Negative = net positive cashflow!
  netMonthlyPropertyCarry: number;
  combinedMonthlyHousingCost: number; // Local Rent + Net Property Carry

  capRatePercent: number;
  cashOnCashReturnPercent: number;
  rentvestNetWorth10Yr: number;
  rentAndInvestSpx10Yr: number;
  netWorthDelta10Yr: number;
  stressedMonthlyCarryIfVacancyDoubles: number;
}

export interface BigPurchaseAnalysis {
  purchaseName: string;
  purchasePrice: number;
  isCashPurchase: boolean;
  downPaymentAmount: number;
  loanAmount: number;
  monthlyLoanPayment: number;
  monthlyUpkeep: number;
  monthlyIncomeOffset: number;
  netMonthlyPurchaseCost: number;
  combinedMonthlyHousingAndPurchase: number; // Baseline housing + net purchase cost
  monthsToSaveUpfrontCash: number;

  // 5-Yr & 10-Yr True Cost & Opportunity Cost
  totalCashOutlay5Yr: number;
  estimatedResidualValue5Yr: number;
  trueNetCost5Yr: number;
  opportunityCostSpx5Yr: number;
  totalCashOutlay10Yr: number;
  estimatedResidualValue10Yr: number;
  opportunityCostSpx10Yr: number;
}

export interface InstitutionalAnalysis {
  // Layer 1: Unrecoverable Costs
  unrecoverableBuyMonthly: number;
  unrecoverableRentMonthly: number;
  unrecoverableDeltaMonthly: number; // Buy Unrecoverable - Rent Unrecoverable
  capitalOpportunityCostMonthly: number;
  principalEquityPaydownMonthly: number; // Forced Savings

  // Layer 2: Dynamic Tax Shield
  taxShieldMonthlyRefund: number;
  afterTaxMonthlyPiti: number;

  // Layer 3: Crossover Horizon (T*)
  crossoverBreakEvenYear: number;

  // Layer 4: Terminal Net Worth NPV Differential (10-Yr)
  terminalNetWorthBuy10Yr: number;
  terminalNetWorthRent10Yr: number;
  terminalNetWorthDelta10Yr: number;

  // Layer 5: Monte Carlo Simulation
  monteCarloConfidenceScore: number; // e.g. 86 (%)
  monteCarloIterations: number; // 1000
}

export interface HedonicSpecMapping {
  affordableSqFt: number;
  estimatedBeds: number;
  estimatedBaths: number;
  pricePerSqFt: number;
  zipCode: string;
  cityName: string;
}

export interface CategoryTrimRecommendation {
  category: string;
  label: string;
  currentAmount: number;
  recommendedTrim: number;
  newAmount: number;
}

export interface ExpenseOptimizationRecommendation {
  monthlyPaymentGap: number;
  categoryTrims: CategoryTrimRecommendation[];
  totalTrimmed: number;
  canBridgeGap100Percent: boolean;
}

export interface StressTestMetrics {
  reserveBufferMonths: number;
  housingExpenseRatio: number; // HER = PITI / Gross
  riskLevel: 'low' | 'moderate' | 'house_poor';
  riskLabel: string;
}
