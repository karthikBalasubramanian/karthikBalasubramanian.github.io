import { useState, useEffect, useMemo } from 'react';
import type { UserHousingInputs } from './types';
import { analyzeHousePoorStatus } from './utils/calculator';
import { Header } from './components/Header';
import { NetTakeHomeBanner } from './components/NetTakeHomeBanner';
import { AssetTypeSelector } from './components/AssetTypeSelector';
import { LifestyleBudgetInputs } from './components/LifestyleBudgetInputs';
import { RentvestRecommenderCard } from './components/RentvestRecommenderCard';
import { PropertySearchInputs } from './components/PropertySearchInputs';
import { HousePoorDiagnosisCard } from './components/HousePoorDiagnosisCard';
import { NearbyAffordableZipsCard } from './components/NearbyAffordableZipsCard';
import { LocalBuyerBracketCard } from './components/LocalBuyerBracketCard';
import { BuyOptimizationEngine } from './components/BuyOptimizationEngine';
import { InstitutionalDecisionEngine } from './components/InstitutionalDecisionEngine';
import { HomeReadinessTimelineChart } from './components/HomeReadinessTimelineChart';
import { Step3ChildPlannerCTA } from './components/Step3ChildPlannerCTA';

const STORAGE_KEY = 'kb_rent_vs_buy_v1';

const DEFAULT_HOUSING_INPUTS: UserHousingInputs = {
  monthlyTakeHome: 9048, // Default $9,048/mo net cash
  monthlyRsuNet: 0,
  payFrequency: 'biweekly',
  state: 'CA',

  assetType: 'primary_home',
  propertyType: 'single_family',

  isRenter: true,
  currentRent: 3000,

  zipCode: '95113',
  cityName: 'San Jose',
  targetBeds: 3,
  targetBaths: 2,
  minSqFt: 1800,
  minLotSqFt: 5000,

  targetHomePrice: 850000,
  downPaymentPercent: 20,
  interestRate: 6.5,
  loanTermYears: 30,
  propertyTaxRate: 1.25,
  homeInsuranceAnnual: 3800,
  hasHoa: false,
  hoaMonthly: 0,
  includeMaintenanceInPiti: true,
  maintenancePercentAnnual: 1.0,

  // Mode 2: Rentvesting (Rent Locally + Buy Outside City)
  rentvestZipCode: '78704',
  rentvestCityName: 'Austin',
  rentvestPropertyPrice: 425000,
  rentvestDownPaymentPercent: 20,
  rentvestInterestRate: 7.0,
  rentvestLoanTermYears: 30,
  rentvestPropertyTaxRate: 1.8,
  rentvestInsuranceAnnual: 2200,
  rentvestHoaMonthly: 0,
  rentvestMaintenancePercentAnnual: 1.0,
  rentvestExpectedMonthlyRent: 2800,
  rentvestPropertyMgmtPercent: 10,
  rentvestVacancyPercent: 6,

  // Mode 3: Big Purchase Stress-Test (Additive on top of current housing)
  bigPurchasePreset: 'vehicle',
  bigPurchaseName: 'Family SUV / EV',
  bigPurchasePrice: 55000,
  bigPurchaseFinancing: 'loan',
  bigPurchaseDownPaymentPercent: 20,
  bigPurchaseInterestRate: 6.5,
  bigPurchaseLoanTermYears: 5,
  bigPurchaseMonthlyUpkeep: 250,
  bigPurchaseMonthlyIncomeOffset: 0,
  bigPurchaseAnnualDepreciationPercent: 12,

  rainyDayBufferTarget: 500,
  annualSalaryRaisePercent: 3.0,

  lifestyle: {
    groceries: 1000,
    utilities: 350,
    carPaymentInsurance: 600,
    subscriptionsStreaming: 150,
    diningOutEntertainment: 500,
    healthMedical: 200,
    otherMisc: 200,
  },
};

function sanitizeObject<T extends Record<string, any>>(
  raw: unknown,
  defaults: T,
  ranges: Partial<Record<keyof T, [number, number]>> = {}
): T {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return { ...defaults };
  const src = raw as Record<string, unknown>;
  const out = { ...defaults } as Record<string, any>;
  for (const key of Object.keys(defaults)) {
    const defVal = defaults[key];
    const val = src[key];
    if (typeof defVal === 'number' && typeof val === 'number' && Number.isFinite(val)) {
      const bounds = ranges[key as keyof T];
      out[key] = bounds ? Math.min(bounds[1], Math.max(bounds[0], val)) : val;
    } else if (typeof defVal === 'string' && typeof val === 'string') {
      out[key] = val.slice(0, 64);
    } else if (typeof defVal === 'boolean' && typeof val === 'boolean') {
      out[key] = val;
    }
  }
  return out as T;
}

const HOUSING_RANGES: Partial<Record<keyof UserHousingInputs, [number, number]>> = {
  monthlyTakeHome: [0, 1000000],
  monthlyRsuNet: [0, 1000000],
  currentRent: [0, 100000],
  targetBeds: [0, 20],
  targetBaths: [0, 20],
  minSqFt: [0, 50000],
  minLotSqFt: [0, 1000000],
  targetHomePrice: [0, 100000000],
  downPaymentPercent: [0, 100],
  interestRate: [0, 30],
  loanTermYears: [1, 50],
  propertyTaxRate: [0, 15],
  homeInsuranceAnnual: [0, 200000],
  hoaMonthly: [0, 50000],
  maintenancePercentAnnual: [0, 20],
  rentvestPropertyPrice: [0, 50000000],
  rentvestDownPaymentPercent: [0, 100],
  rentvestInterestRate: [0, 30],
  rentvestLoanTermYears: [1, 50],
  rentvestPropertyTaxRate: [0, 15],
  rentvestInsuranceAnnual: [0, 100000],
  rentvestHoaMonthly: [0, 20000],
  rentvestMaintenancePercentAnnual: [0, 20],
  rentvestExpectedMonthlyRent: [0, 100000],
  rentvestPropertyMgmtPercent: [0, 30],
  rentvestVacancyPercent: [0, 50],
  bigPurchasePrice: [0, 50000000],
  bigPurchaseDownPaymentPercent: [0, 100],
  bigPurchaseInterestRate: [0, 30],
  bigPurchaseLoanTermYears: [1, 40],
  bigPurchaseMonthlyUpkeep: [0, 100000],
  bigPurchaseMonthlyIncomeOffset: [0, 100000],
  bigPurchaseAnnualDepreciationPercent: [-20, 50],
  rainyDayBufferTarget: [0, 100000],
  annualSalaryRaisePercent: [-20, 50],
};

function parseHousingInputs(raw: unknown): UserHousingInputs {
  const src = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  const base = sanitizeObject(src, DEFAULT_HOUSING_INPUTS, HOUSING_RANGES);
  // Migrate legacy assetType values from older localStorage/share links
  if (base.assetType !== 'primary_home' && base.assetType !== 'rentvest' && base.assetType !== 'big_purchase') {
    base.assetType = (src.assetType === 'second_home' ? 'rentvest' : 'big_purchase') as UserHousingInputs['assetType'];
  }
  if (
    base.propertyType !== 'single_family' &&
    base.propertyType !== 'townhouse' &&
    base.propertyType !== 'condo' &&
    base.propertyType !== 'multi_family'
  ) {
    base.propertyType = 'single_family';
  }
  base.lifestyle = sanitizeObject(src.lifestyle, DEFAULT_HOUSING_INPUTS.lifestyle, {
    groceries: [0, 100000],
    utilities: [0, 100000],
    carPaymentInsurance: [0, 100000],
    subscriptionsStreaming: [0, 100000],
    diningOutEntertainment: [0, 100000],
    healthMedical: [0, 100000],
    otherMisc: [0, 100000],
  });
  return base;
}

function loadInitialHousingInputs(): UserHousingInputs {
  try {
    const s = new URLSearchParams(window.location.search).get('s');
    if (s && s.length < 8192) {
      return parseHousingInputs(JSON.parse(atob(s)));
    }
  } catch { /* ignore invalid share param */ }
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) return parseHousingInputs(JSON.parse(saved));
  } catch { /* storage unavailable */ }
  return DEFAULT_HOUSING_INPUTS;
}

export default function App() {
  const [fromPaycheckApp, setFromPaycheckApp] = useState(false);
  const [inputs, setInputs] = useState<UserHousingInputs>(loadInitialHousingInputs);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(inputs));
    } catch { /* ignore */ }
  }, [inputs]);

  // Auto-read URL query parameters passed from Microsite 1 (Paycheck Allocator)
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const monthlyNetParam = params.get('monthlyNet') || params.get('net');
    const rsuMonthlyNetParam = params.get('rsuMonthlyNet');
    const stateParam = params.get('state');

    if (monthlyNetParam) {
      const parsedNet = parseFloat(monthlyNetParam);
      const parsedRsu = rsuMonthlyNetParam ? parseFloat(rsuMonthlyNetParam) : 0;
      if (!isNaN(parsedNet) && parsedNet > 0) {
        const roundedTotal = Math.round(parsedNet);
        const roundedRsu = !isNaN(parsedRsu) && parsedRsu > 0 ? Math.min(roundedTotal, Math.round(parsedRsu)) : 0;
        setInputs((prev) => ({
          ...prev,
          monthlyTakeHome: roundedTotal,
          monthlyRsuNet: roundedRsu,
          state: stateParam ? stateParam.toUpperCase() : prev.state,
        }));
        setFromPaycheckApp(true);
      }
    }
  }, []);

  const handleInputChange = (updated: Partial<UserHousingInputs>) => {
    setInputs((prev) => ({ ...prev, ...updated }));
  };

  const handleReset = () => {
    try { localStorage.removeItem(STORAGE_KEY); } catch { /* ignore */ }
    if (window.location.search) window.history.replaceState({}, '', window.location.pathname);
    setFromPaycheckApp(false);
    setInputs(DEFAULT_HOUSING_INPUTS);
  };

  const handleShare = () => {
    try {
      const encoded = btoa(JSON.stringify(inputs));
      const url = `${window.location.origin}${window.location.pathname}?s=${encodeURIComponent(encoded)}`;
      navigator.clipboard?.writeText(url);
      window.history.replaceState({}, '', `?s=${encodeURIComponent(encoded)}`);
    } catch { /* ignore */ }
  };

  const analysis = useMemo(() => analyzeHousePoorStatus(inputs), [inputs]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 font-sans antialiased pb-20">
      {/* App Header with 3-Step Navigation */}
      <Header onShare={handleShare} onReset={handleReset} />

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-6 space-y-6">
        
        {/* Step 1 Handoff Data Banner */}
        <NetTakeHomeBanner
          inputs={inputs}
          onChange={handleInputChange}
          fromPaycheckApp={fromPaycheckApp}
        />

        {/* Big Purchase Asset Category Selector (Homes, 2nd Homes, Cars, Yachts) */}
        <AssetTypeSelector
          inputs={inputs}
          onChange={handleInputChange}
        />

        {/* Non-Housing Lifestyle Budget Inputs */}
        <LifestyleBudgetInputs
          inputs={inputs}
          onChange={handleInputChange}
        />

        {/* Proactive Rentvesting Top 5 / Top 10 ZIP Recommender (Rentvest Mode Only) */}
        <RentvestRecommenderCard
          inputs={inputs}
          onChange={handleInputChange}
        />

        {/* Property & Location Search Inputs */}
        <PropertySearchInputs
          inputs={inputs}
          onChange={handleInputChange}
        />

        {/* Primary Decision Engine: House Poor Diagnosis Card */}
        <HousePoorDiagnosisCard
          inputs={inputs}
          analysis={analysis}
          onChange={handleInputChange}
        />

        {/* Nearby Affordable ZIPs + Commute & Schools (Primary Home Mode Only) */}
        <NearbyAffordableZipsCard
          inputs={inputs}
          analysis={analysis}
          onChange={handleInputChange}
        />

        {/* Local Buyer Affordability Bracket (Redfin County Affordability Tracker) */}
        <LocalBuyerBracketCard
          inputs={inputs}
          analysis={analysis}
        />

        {/* 4-Stage Buy-Optimization & Sensitivity Engine */}
        <BuyOptimizationEngine
          inputs={inputs}
          analysis={analysis}
          onChange={handleInputChange}
        />

        {/* 5 Wall-Street Institutional Decision Engine */}
        <InstitutionalDecisionEngine
          inputs={inputs}
          analysis={analysis}
        />

        {/* Homeownership Readiness & Cashflow Roadmap Chart */}
        <HomeReadinessTimelineChart
          inputs={inputs}
          analysis={analysis}
        />

        {/* Step 3 Cue Banner -> Child Financial Investment Planner */}
        <Step3ChildPlannerCTA inputs={inputs} analysis={analysis} />

      </main>
    </div>
  );
}
