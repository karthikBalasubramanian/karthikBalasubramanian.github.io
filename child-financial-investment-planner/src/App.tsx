import React, { useState, useMemo, useEffect } from 'react';
import { ParentInputs, AccountId } from './types';
import { calculateOptimalAllocation, generateYearlyProjections } from './utils/financialCalculators';
import { Header } from './components/Header';
import { AccountComparisonMatrix } from './components/AccountComparisonMatrix';
import { PortfolioOptimizer } from './components/PortfolioOptimizer';
import { GrowthCharts } from './components/GrowthCharts';
import { RolloverMaximizer } from './components/RolloverMaximizer';
import { SpreadsheetGrid } from './components/SpreadsheetGrid';
import { AIAdvisorTab } from './components/AIAdvisorTab';
import { Github, ExternalLink, Globe, Baby } from 'lucide-react';

const STORAGE_KEY = 'kb_child_planner_v1';

const DEFAULT_PARENT_INPUTS: ParentInputs = {
  childCurrentAge: 0,
  parentCurrentAge: 35,
  hasMegaBackdoorRoth: false,
  targetAge1: 18,
  targetAge2: 60,
  monthlyContribution: 300,
  yearlyLumpSum: 0,
  primaryGoal: 'balanced_growth',
  parentMarginalTaxRate: 0.24,
  childEarnedIncome: 0,
  state: 'NY',
  customAllocations: {
    '529_plan': 53,
    trump_account: 37,
    custodial_roth_ira: 0,
    utma_ugma: 10,
    coverdell_esa: 0,
    taxable_brokerage: 0,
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

const INPUT_RANGES: Partial<Record<keyof ParentInputs, [number, number]>> = {
  childCurrentAge: [0, 17],
  parentCurrentAge: [18, 75],
  targetAge1: [1, 30],
  targetAge2: [18, 90],
  monthlyContribution: [0, 100000],
  yearlyLumpSum: [0, 1000000],
  parentMarginalTaxRate: [0, 0.6],
  childEarnedIncome: [0, 1000000],
};

function parseParentInputs(raw: unknown): ParentInputs {
  const src = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  const base = sanitizeObject(src, DEFAULT_PARENT_INPUTS, INPUT_RANGES);
  base.customAllocations = sanitizeObject(src.customAllocations, DEFAULT_PARENT_INPUTS.customAllocations, {
    '529_plan': [0, 100],
    trump_account: [0, 100],
    custodial_roth_ira: [0, 100],
    utma_ugma: [0, 100],
    coverdell_esa: [0, 100],
    taxable_brokerage: [0, 100],
  });
  return base;
}

function loadInitialParentInputs(): ParentInputs {
  try {
    const params = new URLSearchParams(window.location.search);
    const s = params.get('s');
    if (s && s.length < 8192) {
      return parseParentInputs(JSON.parse(atob(s)));
    }
    const base = (() => {
      try {
        const saved = localStorage.getItem(STORAGE_KEY);
        if (saved) return parseParentInputs(JSON.parse(saved));
      } catch { /* storage unavailable */ }
      return DEFAULT_PARENT_INPUTS;
    })();

    // Step 1/2 -> Step 3 handoff via URL query params (?monthlySurplus=...&parentAge=...&state=...)
    const surplusParam = params.get('monthlySurplus');
    const parentAgeParam = params.get('parentAge');
    const stateParam = params.get('state');
    const updates: Partial<ParentInputs> = {};
    if (surplusParam) {
      const parsedSurplus = parseFloat(surplusParam);
      if (Number.isFinite(parsedSurplus) && parsedSurplus > 0) {
        // Suggest allocating up to 25% of monthly housing surplus (rounded to $50, min $100)
        updates.monthlyContribution = Math.max(100, Math.min(2500, Math.round((parsedSurplus * 0.25) / 50) * 50));
      }
    }
    if (parentAgeParam) {
      const parsedAge = parseInt(parentAgeParam, 10);
      if (Number.isFinite(parsedAge) && parsedAge >= 18 && parsedAge <= 75) {
        updates.parentCurrentAge = parsedAge;
      }
    }
    if (stateParam && /^[A-Za-z]{2}$/.test(stateParam)) {
      updates.state = stateParam.toUpperCase();
    }
    return { ...base, ...updates };
  } catch { /* ignore */ }
  return DEFAULT_PARENT_INPUTS;
}

export default function App() {
  const [inputs, setInputs] = useState<ParentInputs>(loadInitialParentInputs);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(inputs));
    } catch { /* ignore */ }
  }, [inputs]);

  const handleReset = () => {
    try { localStorage.removeItem(STORAGE_KEY); } catch { /* ignore */ }
    if (window.location.search) window.history.replaceState({}, '', window.location.pathname);
    setInputs(DEFAULT_PARENT_INPUTS);
  };

  const handleShare = () => {
    try {
      const encoded = btoa(JSON.stringify(inputs));
      const url = `${window.location.origin}${window.location.pathname}?s=${encodeURIComponent(encoded)}`;
      navigator.clipboard?.writeText(url);
      window.history.replaceState({}, '', `?s=${encodeURIComponent(encoded)}`);
    } catch { /* ignore */ }
  };

  const [activeTab, setActiveTab] = useState<string>('optimizer');

  const handleUpdateInputs = (updated: Partial<ParentInputs>) => {
    setInputs((prev) => ({ ...prev, ...updated }));
  };

  // Compute live financial metrics
  const allocationResults = useMemo(() => calculateOptimalAllocation(inputs), [inputs]);
  const projections = useMemo(() => generateYearlyProjections(inputs), [inputs]);

  const age18Row = projections.find((p) => p.age === 18) || projections[projections.length - 1];

  // CSV Export Handler
  const handleExportCSV = () => {
    const headers = [
      'Child Age',
      'Year',
      'Annual Contribution ($)',
      'Total Contributed ($)',
      'Conservative Balance (5%)',
      'Moderate Balance (7.5%)',
      'Optimistic Balance (10%)',
      'Estimated Tax Saved ($)',
      '529 SECURE 2.0 Roth Accumulation at Age 60',
      'Trump Account IRA Rollover Accumulation at Age 60',
    ];

    const rows = projections.map((p) => [
      p.age,
      p.year,
      p.annualContribution,
      p.totalContributed,
      p.conservativeBalance,
      p.moderateBalance,
      p.optimisticBalance,
      p.taxSavingsEstimate,
      p.secure20RothRolloverAccumulation || 0,
      p.trumpAccountRolloverAccumulation || 0,
    ]);

    const csvContent =
      'data:text/csv;charset=utf-8,' +
      [headers.join(','), ...rows.map((e) => e.join(','))].join('\n');

    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `Child_Financial_Investment_Plan_Age_${inputs.childCurrentAge}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 font-sans pb-16">
      {/* Header Bar */}
      <Header
        inputs={inputs}
        onUpdateInputs={handleUpdateInputs}
        onExportCSV={handleExportCSV}
        onShare={handleShare}
        onReset={handleReset}
        activeTab={activeTab}
        setActiveTab={setActiveTab}
      />

      {/* Main Content Area */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-8">
        {activeTab === 'optimizer' && (
          <PortfolioOptimizer
            inputs={inputs}
            onUpdateInputs={handleUpdateInputs}
            allocationResults={allocationResults}
          />
        )}

        {activeTab === 'comparison' && (
          <AccountComparisonMatrix inputs={inputs} onUpdateInputs={handleUpdateInputs} />
        )}

        {activeTab === 'projections' && (
          <GrowthCharts projections={projections} inputs={inputs} />
        )}

        {activeTab === 'rollover' && (
          <RolloverMaximizer
            inputs={inputs}
            projected529At18={age18Row.accountBalances['529_plan']?.moderate || 0}
            projectedTrumpAt18={age18Row.accountBalances['trump_account']?.moderate || 0}
          />
        )}

        {activeTab === 'spreadsheet' && (
          <SpreadsheetGrid
            inputs={inputs}
            onUpdateInputs={handleUpdateInputs}
            projections={projections}
            onExportCSV={handleExportCSV}
          />
        )}

        {activeTab === 'ai_advisor' && <AIAdvisorTab inputs={inputs} />}
      </main>

      {/* Global Application Footer with Integrated Website Link */}
      <footer className="mt-12 border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 py-8 text-xs text-slate-500">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col md:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <div className="w-5 h-5 bg-teal-600 rounded flex items-center justify-center text-white">
              <Baby className="w-3.5 h-3.5" />
            </div>
            <span className="font-semibold text-slate-800 dark:text-slate-200">
              Child Financial Investment Planner
            </span>
            <span className="text-slate-400">•</span>
            <span className="text-slate-400">529 &amp; Trump Account Optimization Engine</span>
          </div>

          <div className="flex items-center gap-4 text-xs">
            <a
              href="https://karthikbalasubramanian.github.io/"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 font-semibold text-indigo-600 dark:text-indigo-400 hover:underline"
            >
              <Globe className="w-3.5 h-3.5" />
              karthikbalasubramanian.github.io
              <ExternalLink className="w-3 h-3 opacity-70" />
            </a>
            <a
              href="https://github.com/karthikBalasubramanian/karthikBalasubramanian.github.io"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 font-medium text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white"
            >
              <Github className="w-3.5 h-3.5" />
              GitHub Repository
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
