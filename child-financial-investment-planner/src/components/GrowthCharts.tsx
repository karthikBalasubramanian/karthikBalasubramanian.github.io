import React, { useState } from 'react';
import { YearProjectionRow, ParentInputs } from '../types';
import { SCENARIO_RATES } from '../data/accountData';
import { fmtCurrency as formatCurrency, fmtCompactCurrency, DARK_TOOLTIP_STYLE, ACCOUNT_HEX_COLORS } from '../utils/formatters';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
} from 'recharts';
import { TrendingUp, DollarSign, Layers } from 'lucide-react';

type GrowthTier = 'conservative' | 'moderate' | 'optimistic';

const TIER_META: {
  id: GrowthTier;
  title: string;
  rateLabel: string;
  subtitle: string;
  color: string;
  activeCardClass: string;
  activeBadgeClass: string;
  balanceKey: 'conservativeBalance' | 'moderateBalance' | 'optimisticBalance';
  growthKey: 'conservativeGrowth' | 'moderateGrowth' | 'optimisticGrowth';
}[] = [
  {
    id: 'conservative',
    title: 'Conservative',
    rateLabel: '5.0% CAGR',
    subtitle: 'Bond & stable index returns',
    color: SCENARIO_RATES.conservative.color,
    activeCardClass: 'bg-blue-50/80 dark:bg-blue-950/40 border-blue-500 ring-2 ring-blue-500/25',
    activeBadgeClass: 'bg-blue-600 text-white',
    balanceKey: 'conservativeBalance',
    growthKey: 'conservativeGrowth',
  },
  {
    id: 'moderate',
    title: 'Moderate Baseline',
    rateLabel: '7.5% CAGR',
    subtitle: 'Balanced S&P 500 portfolio',
    color: SCENARIO_RATES.moderate.color,
    activeCardClass: 'bg-emerald-50/80 dark:bg-emerald-950/40 border-emerald-500 ring-2 ring-emerald-500/25',
    activeBadgeClass: 'bg-emerald-600 text-white',
    balanceKey: 'moderateBalance',
    growthKey: 'moderateGrowth',
  },
  {
    id: 'optimistic',
    title: 'Optimistic',
    rateLabel: '10.0% CAGR',
    subtitle: 'Historical U.S. stock average',
    color: SCENARIO_RATES.optimistic.color,
    activeCardClass: 'bg-purple-50/80 dark:bg-purple-950/40 border-purple-500 ring-2 ring-purple-500/25',
    activeBadgeClass: 'bg-purple-600 text-white',
    balanceKey: 'optimisticBalance',
    growthKey: 'optimisticGrowth',
  },
];

interface GrowthChartsProps {
  projections: YearProjectionRow[];
  inputs: ParentInputs;
}

export const GrowthCharts: React.FC<GrowthChartsProps> = ({ projections, inputs }) => {
  const [maxAgeHorizon, setMaxAgeHorizon] = useState<18 | 30 | 60>(60);
  const [selectedTier, setSelectedTier] = useState<GrowthTier>('moderate');
  const [compareAllScenarios, setCompareAllScenarios] = useState<boolean>(false);
  const [chartMode, setChartMode] = useState<'scenarios' | 'growth_vs_principal' | 'account_breakdown'>('scenarios');

  const activeTierMeta = TIER_META.find((t) => t.id === selectedTier) || TIER_META[1];
  const filteredProjections = projections.filter((p) => p.age <= maxAgeHorizon);

  const age18Row = projections.find((p) => p.age === 18) || projections[projections.length - 1];
  const age30Row = projections.find((p) => p.age === 30) || projections[projections.length - 1];
  const age60Row = projections.find((p) => p.age === 60) || projections[projections.length - 1];
  const activeHorizonRow =
    maxAgeHorizon === 18 ? age18Row : maxAgeHorizon === 30 ? age30Row : age60Row;

  // Prepare data for Recharts (dynamically reflects selectedTier across all 3 views)
  const chartData = filteredProjections.map((p) => ({
    age: `Age ${p.age}`,
    numericAge: p.age,
    year: p.year,
    TotalContributed: p.totalContributed,
    Conservative: p.conservativeBalance,
    Moderate: p.moderateBalance,
    Optimistic: p.optimisticBalance,
    SelectedBalance: p[activeTierMeta.balanceKey],
    SelectedGrowth: p[activeTierMeta.growthKey],
    Plan529: p.accountBalances['529_plan']?.[selectedTier] || 0,
    TrumpAccount: p.accountBalances['trump_account']?.[selectedTier] || 0,
    CustodialRoth: p.accountBalances['custodial_roth_ira']?.[selectedTier] || 0,
    UTMA: p.accountBalances['utma_ugma']?.[selectedTier] || 0,
    Coverdell: p.accountBalances['coverdell_esa']?.[selectedTier] || 0,
    Taxable: p.accountBalances['taxable_brokerage']?.[selectedTier] || 0,
    TaxSavings: p.taxSavingsEstimate,
  }));

  return (
    <div className="space-y-8">
      {/* Top Controls & Milestone Cards */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-6 shadow-xs">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-100 dark:border-slate-800 pb-4">
          <div>
            <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300 border border-indigo-100 dark:border-indigo-900/50 text-[11px] font-bold uppercase tracking-wider mb-2">
              <TrendingUp className="w-3.5 h-3.5 text-indigo-600 dark:text-indigo-400" /> Growth Trajectory Engine
            </div>
            <h2 className="text-xl sm:text-2xl font-bold text-slate-900 dark:text-white tracking-tight">
              Growth Potential: Conservative, Moderate &amp; Optimistic
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Visualize compound interest trajectories from Age {inputs.childCurrentAge} through Age {maxAgeHorizon}
            </p>
          </div>

          {/* Age Horizon Selectors */}
          <div className="flex flex-wrap items-center gap-1.5 bg-slate-100 dark:bg-slate-800 p-1 rounded-xl">
            <span className="text-[11px] text-slate-400 font-semibold px-2 uppercase tracking-wider">Timeline:</span>
            <button
              id="horizon-18"
              onClick={() => setMaxAgeHorizon(18)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                maxAgeHorizon === 18
                  ? 'bg-indigo-600 text-white shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900'
              }`}
            >
              Age 0-18 (Childhood)
            </button>
            <button
              id="horizon-30"
              onClick={() => setMaxAgeHorizon(30)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                maxAgeHorizon === 30
                  ? 'bg-indigo-600 text-white shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900'
              }`}
            >
              Age 0-30 (Young Adult)
            </button>
            <button
              id="horizon-60"
              onClick={() => setMaxAgeHorizon(60)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                maxAgeHorizon === 60
                  ? 'bg-indigo-600 text-white shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900'
              }`}
            >
              Age 0-60 (Retirement)
            </button>
          </div>
        </div>

        {/* Interactive Scenario Tier Cards (Click to focus timeline chart) */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mt-6">
          {TIER_META.map((tier) => {
            const isSelected = selectedTier === tier.id && !compareAllScenarios;
            const val = activeHorizonRow[tier.balanceKey];
            const gain = activeHorizonRow[tier.growthKey];
            return (
              <button
                key={tier.id}
                id={`tier-card-${tier.id}`}
                type="button"
                onClick={() => {
                  setSelectedTier(tier.id);
                  setCompareAllScenarios(false);
                }}
                className={`text-left p-4 rounded-xl border transition-all cursor-pointer ${
                  isSelected
                    ? tier.activeCardClass
                    : 'bg-slate-50 dark:bg-slate-800/40 border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-bold text-slate-600 dark:text-slate-300 uppercase tracking-wider">
                    {tier.title} ({tier.rateLabel})
                  </span>
                  {isSelected ? (
                    <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full ${tier.activeBadgeClass}`}>
                      Active
                    </span>
                  ) : (
                    <span className="text-[10px] font-semibold text-slate-400">Click to view</span>
                  )}
                </div>
                <div className="text-xl font-extrabold font-mono text-slate-900 dark:text-white mt-1">
                  {formatCurrency(val)}
                </div>
                <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                  At Age {maxAgeHorizon} • +{formatCurrency(gain)} growth • {tier.subtitle}
                </p>
              </button>
            );
          })}
        </div>
      </div>

      {/* Chart View Mode Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            id="chart-mode-scenarios"
            onClick={() => setChartMode('scenarios')}
            className={`px-3.5 py-2 rounded-xl text-xs font-bold transition-all flex items-center gap-1.5 ${
              chartMode === 'scenarios'
                ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900 shadow-xs'
                : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-400 border border-slate-200 dark:border-slate-800'
            }`}
          >
            <TrendingUp className="w-3.5 h-3.5" /> Growth Timeline
          </button>
          <button
            id="chart-mode-growth"
            onClick={() => setChartMode('growth_vs_principal')}
            className={`px-3.5 py-2 rounded-xl text-xs font-bold transition-all flex items-center gap-1.5 ${
              chartMode === 'growth_vs_principal'
                ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900 shadow-xs'
                : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-400 border border-slate-200 dark:border-slate-800'
            }`}
          >
            <DollarSign className="w-3.5 h-3.5" /> Contributions vs. Interest
          </button>
          <button
            id="chart-mode-accounts"
            onClick={() => setChartMode('account_breakdown')}
            className={`px-3.5 py-2 rounded-xl text-xs font-bold transition-all flex items-center gap-1.5 ${
              chartMode === 'account_breakdown'
                ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900 shadow-xs'
                : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-400 border border-slate-200 dark:border-slate-800'
            }`}
          >
            <Layers className="w-3.5 h-3.5" /> Account Type Breakdown
          </button>
        </div>

        {chartMode === 'scenarios' && (
          <button
            type="button"
            onClick={() => setCompareAllScenarios((prev) => !prev)}
            className={`px-3 py-1.5 rounded-xl text-xs font-bold border transition-all ${
              compareAllScenarios
                ? 'bg-indigo-600 text-white border-indigo-500 shadow-xs'
                : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700 hover:border-indigo-400'
            }`}
          >
            {compareAllScenarios ? '✓ Comparing All 3 Tiers' : 'Compare All 3 Tiers'}
          </button>
        )}
      </div>

      {/* Recharts Container */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 sm:p-6 shadow-xs space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-bold text-slate-800 dark:text-slate-100">
            {chartMode === 'scenarios' && compareAllScenarios
              ? `All 3 Growth Scenarios • Age ${inputs.childCurrentAge}–${maxAgeHorizon}`
              : `${activeTierMeta.title} (${activeTierMeta.rateLabel}) • Age ${inputs.childCurrentAge}–${maxAgeHorizon}`}
          </span>
          <span className="text-[11px] text-slate-400">
            Click Conservative, Moderate, or Optimistic above to switch curves
          </span>
        </div>

        <div className="h-[380px] sm:h-[420px] w-full">
          {chartMode === 'scenarios' && (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                <defs>
                  <linearGradient id="colorCons" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0.0} />
                  </linearGradient>
                  <linearGradient id="colorMod" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.4} />
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0.0} />
                  </linearGradient>
                  <linearGradient id="colorOpt" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#8b5cf6" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#8b5cf6" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="age" tick={{ fontSize: 11 }} />
                <YAxis
                  tickFormatter={fmtCompactCurrency}
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  formatter={(value: any) => [formatCurrency(Number(value)), '']}
                  contentStyle={DARK_TOOLTIP_STYLE}
                />
                <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />
                {(compareAllScenarios || selectedTier === 'optimistic') && (
                  <Area
                    type="monotone"
                    dataKey="Optimistic"
                    stroke="#8b5cf6"
                    strokeWidth={3}
                    fillOpacity={1}
                    fill="url(#colorOpt)"
                    name="Optimistic (10.0%)"
                  />
                )}
                {(compareAllScenarios || selectedTier === 'moderate') && (
                  <Area
                    type="monotone"
                    dataKey="Moderate"
                    stroke="#10b981"
                    strokeWidth={3}
                    fillOpacity={1}
                    fill="url(#colorMod)"
                    name="Moderate (7.5%)"
                  />
                )}
                {(compareAllScenarios || selectedTier === 'conservative') && (
                  <Area
                    type="monotone"
                    dataKey="Conservative"
                    stroke="#3b82f6"
                    strokeWidth={3}
                    fillOpacity={1}
                    fill="url(#colorCons)"
                    name="Conservative (5.0%)"
                  />
                )}
                <Area
                  type="monotone"
                  dataKey="TotalContributed"
                  stroke="#64748b"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                  fill="none"
                  name="Total Principal Invested"
                />
              </AreaChart>
            </ResponsiveContainer>
          )}

          {chartMode === 'growth_vs_principal' && (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="age" tick={{ fontSize: 11 }} />
                <YAxis
                  tickFormatter={fmtCompactCurrency}
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  formatter={(value: any) => [formatCurrency(Number(value)), '']}
                  contentStyle={DARK_TOOLTIP_STYLE}
                />
                <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />
                <Area
                  type="monotone"
                  dataKey="TotalContributed"
                  stackId="1"
                  stroke="#64748b"
                  fill="#64748b"
                  fillOpacity={0.5}
                  name="Parent Contributions ($ Principal)"
                />
                <Area
                  type="monotone"
                  dataKey="SelectedGrowth"
                  stackId="1"
                  stroke={activeTierMeta.color}
                  fill={activeTierMeta.color}
                  fillOpacity={0.65}
                  name={`${activeTierMeta.title} Compound Growth (${activeTierMeta.rateLabel})`}
                />
              </AreaChart>
            </ResponsiveContainer>
          )}

          {chartMode === 'account_breakdown' && (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="age" tick={{ fontSize: 11 }} />
                <YAxis
                  tickFormatter={fmtCompactCurrency}
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  formatter={(value: any) => [formatCurrency(Number(value)), '']}
                  contentStyle={DARK_TOOLTIP_STYLE}
                />
                <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />
                <Bar dataKey="Plan529" stackId="a" fill={ACCOUNT_HEX_COLORS['529_plan']} name="529 Plan" />
                <Bar dataKey="TrumpAccount" stackId="a" fill={ACCOUNT_HEX_COLORS.trump_account} name="Trump Account" />
                <Bar dataKey="CustodialRoth" stackId="a" fill={ACCOUNT_HEX_COLORS.custodial_roth_ira} name="Custodial Roth IRA" />
                <Bar dataKey="UTMA" stackId="a" fill={ACCOUNT_HEX_COLORS.utma_ugma} name="UTMA/UGMA" />
                <Bar dataKey="Coverdell" stackId="a" fill={ACCOUNT_HEX_COLORS.coverdell_esa} name="Coverdell ESA" />
                <Bar dataKey="Taxable" stackId="a" fill={ACCOUNT_HEX_COLORS.taxable_brokerage} name="Taxable Trust" />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>
    </div>
  );
};
