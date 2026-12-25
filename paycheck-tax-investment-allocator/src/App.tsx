/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useMemo, useRef, useEffect } from 'react';
import { UserFinancialInputs, PresetProfile, PayFrequency } from './types';
import { FINANCIAL_PRESETS } from './data/presets';
import { calculatePaycheckTaxBreakdown, getMaximizedInputs } from './utils/taxCalculator';
import { Header } from './components/Header';
import { IncomeAndTaxInputs } from './components/IncomeAndTaxInputs';
import { SankeyDiagram } from './components/SankeyDiagram';
import { TaxDissectionCard } from './components/TaxDissectionCard';
import { PreTaxDeductionsCard, PostTaxAllocationsCard } from './components/InvestmentControls';
import { PaycheckSummary } from './components/PaycheckSummary';
import { ChildWealthProjection } from './components/ChildWealthProjection';
import { PaycheckScheduleTable } from './components/PaycheckScheduleTable';
import { Step2RentVsBuyCTA } from './components/Step2RentVsBuyCTA';
import { TaxTipsModal } from './components/TaxTipsModal';
import { Sparkles, PieChart, Landmark, TrendingUp, Shield, Wallet, Baby, Calendar } from 'lucide-react';

const STORAGE_KEY = 'kb_paycheck_allocator_v1';

const DEFAULT_INPUTS: UserFinancialInputs = {
  grossSalary: 5200,
  payFrequency: 'biweekly',
  filingStatus: 'single',
  state: 'CA',
  dependents: 1,
  age: 32,

  traditional401k: 750,
  traditional401kIsPercent: false,
  hsa: 165.38,
  hsaCoverage: 'single',
  fsa: 0,

  roth401k: 0,
  roth401kIsPercent: false,
  ira: 0,
  rothIra: 288.46, // $7,500 / 26
  plan529: 200,
  custodialAccount: 100,
  trumpAccount: 100,
  custodialIra: 0,
  esppPercent: 10,
  esppDiscountPercent: 15,

  companyMatchPercent: 50,
  companyMatchUpToPercent: 6,
  employerMatchPercent: 50,
  employerMatchCapPercent: 6,

  // Annual Bonus & Post-Bonus Pay Increase
  annualBonusPercent: 15,
  annualBonusIsPercent: true,
  annualBonusAmount: 0,
  includeBonusIn401k: true,
  bonusPayPeriodNumber: 4,
  expectedYearlyPayIncreasePercent: 3,

  // Annual RSU Equity Grant (Gross)
  annualRsuGross: 0,
  rsuVestSchedule: 'quarterly',

  dissectTaxesInSankey: false,
  taxYear: 2027,
};

function sanitizePaycheckInputs(raw: unknown): UserFinancialInputs {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return { ...DEFAULT_INPUTS };
  const src = raw as Record<string, unknown>;
  const out = { ...DEFAULT_INPUTS } as Record<string, any>;
  const bounds: Partial<Record<keyof UserFinancialInputs, [number, number]>> = {
    grossSalary: [0, 10000000],
    dependents: [0, 20],
    age: [14, 100],
    traditional401k: [0, 1000000],
    hsa: [0, 100000],
    fsa: [0, 100000],
    roth401k: [0, 1000000],
    ira: [0, 100000],
    rothIra: [0, 100000],
    plan529: [0, 1000000],
    custodialAccount: [0, 1000000],
    trumpAccount: [0, 100000],
    custodialIra: [0, 100000],
    esppPercent: [0, 100],
    esppDiscountPercent: [0, 50],
    companyMatchPercent: [0, 200],
    companyMatchUpToPercent: [0, 100],
    employerMatchPercent: [0, 200],
    employerMatchCapPercent: [0, 100],
    annualBonusPercent: [0, 500],
    annualBonusAmount: [0, 10000000],
    bonusPayPeriodNumber: [1, 26],
    expectedYearlyPayIncreasePercent: [0, 100],
    annualRsuGross: [0, 10000000],
    taxYear: [2020, 2035],
  };
  for (const key of Object.keys(DEFAULT_INPUTS)) {
    const defVal = (DEFAULT_INPUTS as Record<string, any>)[key];
    const val = src[key];
    if (typeof defVal === 'number' && typeof val === 'number' && Number.isFinite(val)) {
      const range = bounds[key as keyof UserFinancialInputs];
      out[key] = range ? Math.min(range[1], Math.max(range[0], val)) : val;
    } else if (typeof defVal === 'string' && typeof val === 'string') {
      out[key] = val.slice(0, 64);
    } else if (typeof defVal === 'boolean' && typeof val === 'boolean') {
      out[key] = val;
    }
  }
  if (out.rsuVestSchedule !== 'monthly' && out.rsuVestSchedule !== 'quarterly') {
    out.rsuVestSchedule = 'quarterly';
  }
  return out as UserFinancialInputs;
}

function loadInitialPaycheckInputs(): UserFinancialInputs {
  try {
    const s = new URLSearchParams(window.location.search).get('s');
    if (s && s.length < 8192) {
      return sanitizePaycheckInputs(JSON.parse(atob(s)));
    }
  } catch { /* ignore invalid share param */ }
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) return sanitizePaycheckInputs(JSON.parse(saved));
  } catch { /* storage unavailable */ }
  return DEFAULT_INPUTS;
}

export default function App() {
  const [inputs, setInputs] = useState<UserFinancialInputs>(loadInitialPaycheckInputs);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(inputs));
    } catch { /* ignore */ }
  }, [inputs]);

  const [activePresetId, setActivePresetId] = useState<string>('tech_high_earner');
  const [isTipsOpen, setIsTipsOpen] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<'sankey' | 'schedule' | 'taxes' | 'investments' | 'child_wealth'>('sankey');
  
  const [isInputsCollapsed, setIsInputsCollapsed] = useState<boolean>(false);
  const [isFocusMode, setIsFocusMode] = useState<boolean>(false);
  const sankeyRef = useRef<HTMLDivElement | null>(null);

  // Compute live tax and paycheck results
  const taxResult = useMemo(() => {
    return calculatePaycheckTaxBreakdown(inputs);
  }, [inputs]);

  // Input change handler
  const handleInputChange = (updated: Partial<UserFinancialInputs>) => {
    setInputs((prev) => {
      const next = { ...prev, ...updated };
      // Auto-sync HSA coverage with filing status unless user explicitly provided hsaCoverage
      if (updated.filingStatus !== undefined && updated.hsaCoverage === undefined) {
        next.hsaCoverage = updated.filingStatus === 'married' ? 'family' : 'single';
      }
      return next;
    });
  };

  // Maximize all IRS allowable investments
  const handleMaximizeAll = () => {
    setInputs((prev) => getMaximizedInputs(prev));
  };

  // Preset selector
  const handleSelectPreset = (preset: PresetProfile) => {
    setActivePresetId(preset.id);
    setInputs((prev) => ({ ...prev, ...preset.inputs }));
  };

  // Pay frequency switcher
  const handleChangeFrequency = (freq: PayFrequency) => {
    setInputs((prev) => ({ ...prev, payFrequency: freq }));
  };

  // Reset to default
  const handleReset = () => {
    try { localStorage.removeItem(STORAGE_KEY); } catch { /* ignore */ }
    if (window.location.search) window.history.replaceState({}, '', window.location.pathname);
    const defaultPreset = FINANCIAL_PRESETS[0];
    setActivePresetId(defaultPreset.id);
    setInputs({ ...DEFAULT_INPUTS, ...defaultPreset.inputs });
    setIsInputsCollapsed(false);
    setIsFocusMode(false);
  };

  // Copy shareable scenario URL
  const handleShare = () => {
    try {
      const encoded = btoa(JSON.stringify(inputs));
      const url = `${window.location.origin}${window.location.pathname}?s=${encodeURIComponent(encoded)}`;
      navigator.clipboard?.writeText(url);
      window.history.replaceState({}, '', `?s=${encodeURIComponent(encoded)}`);
    } catch { /* ignore */ }
  };

  // Toggle tax dissection in Sankey
  const handleToggleDissectTaxes = () => {
    setInputs((prev) => ({
      ...prev,
      dissectTaxesInSankey: !prev.dissectTaxesInSankey,
    }));
  };

  // Toggle optional post-tax allocations in Sankey
  const handleToggleIncludePostTax = () => {
    setInputs((prev) => ({
      ...prev,
      includePostTaxInSankey: !prev.includePostTaxInSankey,
    }));
  };

  // Action: Visualize flow (collapses inputs + scrolls to Sankey chart)
  const handleVisualizeFlow = () => {
    setIsInputsCollapsed(true);
    setIsFocusMode(true);
    setTimeout(() => {
      sankeyRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 150);
  };

  // Action: Toggle focus mode
  const handleToggleFocusMode = () => {
    setIsFocusMode(!isFocusMode);
  };

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 font-sans antialiased pb-16 transition-colors">
      {/* App Header */}
      <Header
        activePresetId={activePresetId}
        onSelectPreset={handleSelectPreset}
        payFrequency={inputs.payFrequency}
        onChangeFrequency={handleChangeFrequency}
        onReset={handleReset}
        onShare={handleShare}
        onOpenTips={() => setIsTipsOpen(true)}
      />

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-6 space-y-6">
        
        {/* Income & Tax Setup Section */}
        <IncomeAndTaxInputs
          inputs={inputs}
          onChange={handleInputChange}
          onMaximizeAll={handleMaximizeAll}
          isCollapsed={isInputsCollapsed}
          onToggleCollapse={() => setIsInputsCollapsed(!isInputsCollapsed)}
          onVisualizeFlow={handleVisualizeFlow}
        />

        {/* Primary Interactive Sankey Diagram */}
        <SankeyDiagram
          inputs={inputs}
          taxResult={taxResult}
          onToggleDissectTaxes={handleToggleDissectTaxes}
          onToggleIncludePostTax={handleToggleIncludePostTax}
          isFocusMode={isFocusMode}
          onToggleFocusMode={handleToggleFocusMode}
          chartRef={sankeyRef}
        />

        {/* Navigation / Feature Tabs */}
        <div className="flex items-center gap-2 border-b border-slate-800 pb-1 overflow-x-auto">
          <button
            onClick={() => setActiveTab('sankey')}
            className={`flex items-center gap-2 px-4 py-2 text-xs font-bold rounded-xl transition-all ${
              activeTab === 'sankey'
                ? 'bg-indigo-600 text-white shadow-lg shadow-indigo-950'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
            }`}
          >
            <PieChart className="w-4 h-4" />
            <span>Paycheck & Taxes Overview</span>
          </button>

          <button
            onClick={() => setActiveTab('schedule')}
            className={`flex items-center gap-2 px-4 py-2 text-xs font-bold rounded-xl transition-all ${
              activeTab === 'schedule'
                ? 'bg-purple-600 text-white shadow-lg shadow-purple-950'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
            }`}
          >
            <Calendar className="w-4 h-4" />
            <span>26-Paycheck Sequencing Schedule</span>
          </button>

          <button
            onClick={() => setActiveTab('taxes')}
            className={`flex items-center gap-2 px-4 py-2 text-xs font-bold rounded-xl transition-all ${
              activeTab === 'taxes'
                ? 'bg-rose-600 text-white shadow-lg shadow-rose-950'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
            }`}
          >
            <Landmark className="w-4 h-4" />
            <span>Tax Dissection (Fed, State, SDI)</span>
          </button>

          <button
            onClick={() => setActiveTab('investments')}
            className={`flex items-center gap-2 px-4 py-2 text-xs font-bold rounded-xl transition-all ${
              activeTab === 'investments'
                ? 'bg-purple-600 text-white shadow-lg shadow-purple-950'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
            }`}
          >
            <TrendingUp className="w-4 h-4" />
            <span>401k, HSA, Roth & ESPP</span>
          </button>

          <button
            onClick={() => setActiveTab('child_wealth')}
            className={`flex items-center gap-2 px-4 py-2 text-xs font-bold rounded-xl transition-all ${
              activeTab === 'child_wealth'
                ? 'bg-teal-600 text-white shadow-lg shadow-teal-950'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
            }`}
          >
            <Baby className="w-4 h-4" />
            <span>Child 529 & Wealth Growth</span>
          </button>
        </div>

        {/* Tab Content Panels */}
        {activeTab === 'sankey' && (
          <div className="space-y-6">
            <PaycheckSummary inputs={inputs} taxResult={taxResult} />

            {/* Top Grid: Pre-Tax Deductions (Left) and Post-Tax Accounts (Right) Side-by-Side */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
              <PreTaxDeductionsCard inputs={inputs} onChange={handleInputChange} />
              <PostTaxAllocationsCard inputs={inputs} onChange={handleInputChange} />
            </div>

            {/* Middle Section: Full-Width Horizontal Tax Dissection Breakdown */}
            <TaxDissectionCard
              inputs={inputs}
              taxResult={taxResult}
              onToggleDissectInSankey={handleToggleDissectTaxes}
            />

            {/* Bottom Section: 26-Paycheck Chronological Schedule Table */}
            <PaycheckScheduleTable inputs={inputs} taxResult={taxResult} onChange={handleInputChange} />

            <Step2RentVsBuyCTA inputs={inputs} taxResult={taxResult} />
          </div>
        )}

        {activeTab === 'schedule' && (
          <div className="space-y-6">
            <PaycheckScheduleTable inputs={inputs} taxResult={taxResult} onChange={handleInputChange} />
            <PaycheckSummary inputs={inputs} taxResult={taxResult} />
          </div>
        )}

        {activeTab === 'taxes' && (
          <div className="space-y-6">
            <TaxDissectionCard
              inputs={inputs}
              taxResult={taxResult}
              onToggleDissectInSankey={handleToggleDissectTaxes}
            />
            <PaycheckSummary inputs={inputs} taxResult={taxResult} />
          </div>
        )}

        {activeTab === 'investments' && (
          <div className="space-y-6">
            <PreTaxDeductionsCard inputs={inputs} onChange={handleInputChange} />
            <PostTaxAllocationsCard inputs={inputs} onChange={handleInputChange} />
            <PaycheckSummary inputs={inputs} taxResult={taxResult} />
          </div>
        )}

        {activeTab === 'child_wealth' && (
          <div className="space-y-6">
            <ChildWealthProjection inputs={inputs} taxResult={taxResult} />
            <PreTaxDeductionsCard inputs={inputs} onChange={handleInputChange} />
            <PostTaxAllocationsCard inputs={inputs} onChange={handleInputChange} />
          </div>
        )}

      </main>

      {/* Tax Tips Modal */}
      <TaxTipsModal isOpen={isTipsOpen} onClose={() => setIsTipsOpen(false)} />
    </div>
  );
}
