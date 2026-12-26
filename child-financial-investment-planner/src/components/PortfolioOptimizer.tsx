import React, { useState } from 'react';
import { ParentInputs, InvestmentGoal, AllocationResult, AccountId } from '../types';
import { ACCOUNT_DATA, SCENARIO_RATES, IRS_2027_LIMITS } from '../data/accountData';
import {
  getGoalDefaultAllocations,
  getMonthlyNeededForTargetFV,
  rebalanceAllocations,
} from '../utils/financialCalculators';
import { fmtCurrency as formatCurrency, ACCOUNT_HEX_COLORS, DARK_TOOLTIP_STYLE } from '../utils/formatters';
import { ResponsiveContainer, PieChart as RePieChart, Pie, Cell, Tooltip } from 'recharts';
import {
  Sliders,
  Sparkles,
  PieChart,
  AlertCircle,
  RotateCcw,
  ExternalLink,
  Milestone,
  ArrowRight,
} from 'lucide-react';

interface PortfolioOptimizerProps {
  inputs: ParentInputs;
  onUpdateInputs: (updated: Partial<ParentInputs>) => void;
  allocationResults: AllocationResult[];
}

const LIFE_STAGES: {
  id: string;
  ageRange: string;
  title: string;
  purpose: string;
  accounts: AccountId[];
  watchout: string;
  recommendedGoal: InvestmentGoal;
  recommendedGoalLabel: string;
}[] = [
  {
    id: 'k12',
    ageRange: 'Ages 0–17',
    title: 'K-12 & Early Setup',
    purpose: 'Private K-12 tuition ($10k/yr), tutoring, and starting the 15-year 529 clock early.',
    accounts: ['529_plan', 'coverdell_esa'],
    watchout: 'Open a 529 early — the 15-year SECURE 2.0 Roth rollover clock starts at account opening.',
    recommendedGoal: 'education_focused',
    recommendedGoalLabel: 'Education Strategy',
  },
  {
    id: 'college',
    ageRange: 'Ages 18–22',
    title: 'College & Trade School',
    purpose: 'Tuition, housing, books, apprenticeships & vocational programs 100% tax-free.',
    accounts: ['529_plan', 'utma_ugma'],
    watchout: 'Parent-owned 529s count minimally (5.64%) on FAFSA vs. 20% for child-owned UTMA/UGMA.',
    recommendedGoal: 'education_focused',
    recommendedGoalLabel: 'Education Strategy',
  },
  {
    id: 'young_adult',
    ageRange: 'Ages 22–30',
    title: 'First Home, Car & Rollover',
    purpose: 'Down payment, business launch, or rolling unused 529 funds into a Roth IRA.',
    accounts: ['utma_ugma', 'taxable_brokerage', '529_plan'],
    watchout: 'UTMA/UGMA transfers irrevocably to your child at age 18–21; Taxable Brokerage stays in your control.',
    recommendedGoal: 'maximum_flexibility',
    recommendedGoalLabel: 'Flexibility Strategy',
  },
  {
    id: 'retirement',
    ageRange: 'Age 60+',
    title: 'Tax-Free Lifetime Wealth',
    purpose: '42+ years of compounding via Custodial Roth IRA, Trump Account IRA & 529 Roth rollover.',
    accounts: ['trump_account', 'custodial_roth_ira', '529_plan'],
    watchout: 'Custodial Roth IRA requires documented child earned income (up to $7,500/yr).',
    recommendedGoal: 'long_term_wealth',
    recommendedGoalLabel: 'Long-Term Wealth Strategy',
  },
];

export const PortfolioOptimizer: React.FC<PortfolioOptimizerProps> = ({
  inputs,
  onUpdateInputs,
  allocationResults,
}) => {
  const [selectedStageId, setSelectedStageId] = useState<string | null>(null);
  const [showMegaBackdoorDrawer, setShowMegaBackdoorDrawer] = useState<boolean>(inputs.hasMegaBackdoorRoth);
  const selectedStage = LIFE_STAGES.find((s) => s.id === selectedStageId) || null;
  const highlightedAccounts = new Set<AccountId>(selectedStage ? selectedStage.accounts : []);

  const totalMonthlyEquivalent = inputs.monthlyContribution + inputs.yearlyLumpSum / 12;
  const totalAnnualEquivalent = totalMonthlyEquivalent * 12;
  const yearsTo18 = Math.max(1, 18 - inputs.childCurrentAge);
  const parentAge = inputs.parentCurrentAge || 35;
  const yearsToParent595 = Math.max(0, 59.5 - parentAge);
  const childAgeAtParent595 = Math.round((inputs.childCurrentAge + yearsToParent595) * 10) / 10;
  const parent595StageId =
    childAgeAtParent595 <= 17.5
      ? 'k12'
      : childAgeAtParent595 <= 22.5
      ? 'college'
      : childAgeAtParent595 <= 35
      ? 'young_adult'
      : 'retirement';
  const monthlyFor529Rollover = Math.ceil(
    getMonthlyNeededForTargetFV(35000, SCENARIO_RATES.moderate.cagr, yearsTo18)
  );
  const maxTrumpMonthly = Math.round(5000 / 12); // $417/mo ($5,000/yr cap)
  const strategyDefaults = getGoalDefaultAllocations(inputs.primaryGoal, inputs.childEarnedIncome);
  const isCustomized = (Object.keys(ACCOUNT_DATA) as AccountId[]).some(
    (id) => (inputs.customAllocations[id] || 0) !== (strategyDefaults[id] || 0)
  );
  const pieData = allocationResults
    .filter((r) => r.percentage > 0)
    .map((r) => ({
      id: r.accountId,
      name: ACCOUNT_DATA[r.accountId].shortName,
      value: r.percentage,
      monthly: r.monthlyAmount,
      color: ACCOUNT_HEX_COLORS[r.accountId],
    }));
  const totalAge18 = allocationResults.reduce((s, r) => s + r.projectedAge18Moderate, 0);
  const totalAge60 = allocationResults.reduce((s, r) => s + r.projectedAge60Moderate, 0);

  const customSum = Object.values(inputs.customAllocations).reduce((a: number, b: number) => a + b, 0);

  const goalsList: { id: InvestmentGoal; label: string; desc: string; icon: string }[] = [
    {
      id: 'education_focused',
      label: '100% Education Focus',
      desc: 'Maximizes 529 plans & Coverdell ESAs for college, private K-12, & trade school.',
      icon: '🎓',
    },
    {
      id: 'balanced_growth',
      label: 'Balanced Education & Wealth',
      desc: 'Optimal mix of 529 for college + Trump Account for age 18 conversion.',
      icon: '⚖️',
    },
    {
      id: 'long_term_wealth',
      label: 'Max Long-Term Wealth (Age 60)',
      desc: 'Emphasizes Trump Accounts & Custodial IRAs to compound past age 18.',
      icon: '🚀',
    },
    {
      id: 'maximum_flexibility',
      label: 'Maximum Spending Flexibility',
      desc: 'Heavy allocation to UTMA/UGMA & Taxable Trusts for non-education expenses.',
      icon: '🔓',
    },
  ];

  const handleCustomSliderChange = (accId: AccountId, val: number) => {
    const updated = rebalanceAllocations(inputs.customAllocations, accId, val, inputs.childEarnedIncome);
    onUpdateInputs({ customAllocations: updated });
  };

  const handleSetAccountTargetMonthly = (accId: AccountId, targetMonthly: number) => {
    if (totalMonthlyEquivalent <= 0) return;
    const neededPct = Math.min(100, Math.max(1, Math.round((targetMonthly / totalMonthlyEquivalent) * 100)));
    handleCustomSliderChange(accId, neededPct);
  };

  const handleGoalChange = (goal: InvestmentGoal) => {
    onUpdateInputs({
      primaryGoal: goal,
      customAllocations: getGoalDefaultAllocations(goal, inputs.childEarnedIncome),
    });
  };

  const handleResetToAuto = () => {
    onUpdateInputs({
      customAllocations: getGoalDefaultAllocations(inputs.primaryGoal, inputs.childEarnedIncome),
    });
  };

  return (
    <div className="space-y-8">
      {/* Intro Banner */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-6 sm:p-8 shadow-xs">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-6">
          <div>
            <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300 border border-indigo-100 dark:border-indigo-900/50 text-[11px] font-bold uppercase tracking-wider mb-2">
              <Sparkles className="w-3.5 h-3.5 text-indigo-600 dark:text-indigo-400" /> Smart Account Allocation Engine
            </div>
            <h2 className="text-xl sm:text-2xl font-bold text-slate-900 dark:text-white tracking-tight">
              Optimize Distribution for Your Monthly Contribution
            </h2>
            <p className="text-xs sm:text-sm text-slate-500 dark:text-slate-400 mt-1">
              Adjust your monthly budget, child age, and primary goal below. Our financial rules engine calculates the ideal split across 529s, Trump Accounts, and IRAs.
            </p>
          </div>
          <div className="bg-indigo-50/80 dark:bg-indigo-950/40 p-4 rounded-xl border border-indigo-100 dark:border-indigo-900/50 shrink-0 text-center">
            <div className="text-[11px] text-indigo-700 dark:text-indigo-400 font-semibold uppercase tracking-wider">Total Annual Investment</div>
            <div className="text-2xl font-extrabold font-mono text-indigo-900 dark:text-indigo-300 mt-0.5">
              {formatCurrency(totalAnnualEquivalent)}
            </div>
            <div className="text-[11px] font-mono text-indigo-600 dark:text-indigo-400 mt-0.5">
              ({formatCurrency(totalMonthlyEquivalent)}/month)
            </div>
          </div>
        </div>
      </div>

      {/* Visual Life-Stage & Purpose Roadmap: Which Account Is Used For What */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xs space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 dark:text-slate-500 flex items-center gap-1.5">
              <Milestone className="w-4 h-4 text-teal-500" /> When Each Account Unlocks (Reference Guide)
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Click any future milestone to highlight which instruments fund it — and optionally apply its matching strategy below.
            </p>
          </div>
          {selectedStage && (
            <button
              type="button"
              onClick={() => setSelectedStageId(null)}
              className="text-[11px] font-semibold text-indigo-600 dark:text-indigo-400 hover:underline self-start sm:self-auto"
            >
              Clear highlight
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {LIFE_STAGES.map((stage, idx) => {
            const isSelected = selectedStageId === stage.id;
            return (
              <button
                key={stage.id}
                type="button"
                onClick={() => setSelectedStageId(isSelected ? null : stage.id)}
                className={`text-left p-3.5 rounded-xl border transition-all relative flex flex-col justify-between gap-2.5 ${
                  isSelected
                    ? 'bg-indigo-50/80 dark:bg-indigo-950/50 border-indigo-500 ring-2 ring-indigo-500/20 shadow-xs'
                    : 'bg-slate-50/70 dark:bg-slate-800/30 border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
                }`}
              >
                <div className="space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-mono font-bold uppercase px-2 py-0.5 rounded-full bg-slate-200/70 dark:bg-slate-800 text-slate-700 dark:text-slate-300">
                      {stage.ageRange}
                    </span>
                    {idx < LIFE_STAGES.length - 1 && (
                      <ArrowRight className="w-3.5 h-3.5 text-slate-400 hidden lg:block" />
                    )}
                  </div>
                  {inputs.hasMegaBackdoorRoth && parent595StageId === stage.id && (
                    <span className="inline-flex items-center gap-1 text-[10px] font-bold px-2 py-0.5 rounded-full bg-teal-100 dark:bg-teal-950/80 text-teal-800 dark:text-teal-300 border border-teal-300 dark:border-teal-700">
                      ★ Parent 59½ unlocks (Child Age {childAgeAtParent595})
                    </span>
                  )}
                  <div className="text-sm font-bold text-slate-900 dark:text-white">{stage.title}</div>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-snug">{stage.purpose}</p>
                </div>

                <div className="flex flex-wrap gap-1 pt-1 border-t border-slate-200/60 dark:border-slate-700/50">
                  {stage.accounts.map((accId) => (
                    <span
                      key={accId}
                      className="inline-flex items-center gap-1 text-[10px] font-semibold px-2 py-0.5 rounded-md bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200"
                    >
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: ACCOUNT_HEX_COLORS[accId] }}
                      />
                      {ACCOUNT_DATA[accId].shortName}
                    </span>
                  ))}
                </div>
              </button>
            );
          })}
        </div>

        {selectedStage && (
          <div className="p-3 rounded-xl bg-teal-50/70 dark:bg-teal-950/30 border border-teal-200 dark:border-teal-800/60 text-xs text-teal-900 dark:text-teal-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
            <div className="flex items-start gap-2">
              <Sparkles className="w-4 h-4 text-teal-600 dark:text-teal-400 shrink-0 mt-0.5" />
              <div>
                <strong>{selectedStage.title} Key Rule:</strong> {selectedStage.watchout}
              </div>
            </div>

            {inputs.primaryGoal === selectedStage.recommendedGoal ? (
              <span className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-teal-600/15 text-teal-700 dark:text-teal-300 border border-teal-500/40 font-bold text-[11px] self-start sm:self-auto">
                ✓ {selectedStage.recommendedGoalLabel} Active
              </span>
            ) : (
              <button
                type="button"
                onClick={() => handleGoalChange(selectedStage.recommendedGoal)}
                className="shrink-0 inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-bold text-[11px] shadow-xs transition-all self-start sm:self-auto"
              >
                <span>Apply {selectedStage.recommendedGoalLabel}</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        )}

        {inputs.hasMegaBackdoorRoth && (
          <div className="p-4 rounded-xl bg-gradient-to-r from-teal-50/90 via-slate-50 to-indigo-50/70 dark:from-teal-950/40 dark:via-slate-900 dark:to-indigo-950/30 border border-teal-300 dark:border-teal-800/70 space-y-2 text-xs">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <div className="font-bold text-teal-900 dark:text-teal-200 flex items-center gap-1.5">
                <Sparkles className="w-4 h-4 text-teal-600 dark:text-teal-400 shrink-0" />
                <span>
                  Parent 59½ Timeline: You unlock 100% tax-free Mega Backdoor Roth access when your child is{' '}
                  <strong className="font-mono underline">Age {childAgeAtParent595}</strong>
                </span>
              </div>
              <span className="text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full bg-teal-600/15 text-teal-800 dark:text-teal-300 border border-teal-500/40 self-start sm:self-auto">
                2027 §415(c) Cap: {formatCurrency(IRS_2027_LIMITS.total415c)}/yr
              </span>
            </div>
            <p className="text-[11px] text-slate-700 dark:text-slate-300 leading-relaxed">
              With a <strong>2027 {formatCurrency(IRS_2027_LIMITS.total415c)} total 401(k) limit</strong> (minus your {formatCurrency(IRS_2027_LIMITS.employee401k)} deferral &amp; employer match), your Mega Backdoor Roth stays <strong>100% parent-controlled</strong>, counts as <strong>0% on FAFSA</strong>, and has zero education lock-in.{' '}
              <span className="text-teal-800 dark:text-teal-300 font-semibold">
                Pre-59½ Tip:
              </span>{' '}
              Roll converted after-tax funds into a <strong>Roth IRA</strong> (not left inside a Roth 401k) so your converted principal can be pulled <strong>first, tax- &amp; penalty-free</strong> before 59½ without Roth 401(k) pro-rata taxes.
            </p>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Controls Column (5 cols) */}
        <div className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-6 shadow-xs space-y-6">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 dark:text-slate-500 flex items-center gap-2 border-b border-slate-100 dark:border-slate-800 pb-3">
            <Sliders className="w-4 h-4 text-indigo-600" /> Investment Parameters
          </h3>

          {/* Monthly Budget Slider */}
          <div className="space-y-2">
            <div className="flex justify-between items-center text-xs">
              <label className="font-semibold text-slate-700 dark:text-slate-300">Monthly Contribution ($/month)</label>
              <span className="font-bold font-mono text-indigo-600 dark:text-indigo-400 text-sm">
                ${inputs.monthlyContribution}
              </span>
            </div>
            <input
              id="monthly-budget-slider"
              type="range"
              min="25"
              max="3000"
              step="25"
              value={inputs.monthlyContribution}
              onChange={(e) => onUpdateInputs({ monthlyContribution: Number(e.target.value) })}
              className="w-full accent-indigo-600 cursor-pointer"
            />
            <div className="relative w-full h-4 text-[10px] font-mono text-slate-400">
              <span className="absolute left-0">$25/mo</span>
              <span className="absolute -translate-x-1/2" style={{ left: '16%' }}>$500/mo</span>
              <span className="absolute -translate-x-1/2" style={{ left: '49.6%' }}>$1,500/mo</span>
              <span className="absolute right-0 text-right">$3,000/mo</span>
            </div>
          </div>

          {/* Child Age Slider */}
          <div className="space-y-2">
            <div className="flex justify-between items-center text-xs">
              <label className="font-semibold text-slate-700 dark:text-slate-300">Child Current Age</label>
              <span className="font-bold text-blue-600 dark:text-blue-400 text-sm">
                {inputs.childCurrentAge} {inputs.childCurrentAge === 0 ? '(Newborn)' : 'years old'}
              </span>
            </div>
            <input
              id="child-age-slider"
              type="range"
              min="0"
              max="17"
              step="1"
              value={inputs.childCurrentAge}
              onChange={(e) => onUpdateInputs({ childCurrentAge: Number(e.target.value) })}
              className="w-full accent-blue-600 cursor-pointer"
            />
            <div className="relative w-full h-4 text-[10px] text-slate-400">
              <span className="absolute left-0">Age 0</span>
              <span className="absolute -translate-x-1/2" style={{ left: '29.4%' }}>Age 5</span>
              <span className="absolute -translate-x-1/2" style={{ left: '58.8%' }}>Age 10</span>
              <span className="absolute right-0 text-right">Age 17</span>
            </div>
          </div>

          {/* Extra Annual Lump Sum */}
          <div className="space-y-2">
            <div className="flex justify-between items-center text-xs">
              <label className="font-semibold text-slate-700 dark:text-slate-300">Extra Annual Lump-Sum ($/year)</label>
              <span className="font-bold text-purple-600 dark:text-purple-400 text-sm">
                ${inputs.yearlyLumpSum}
              </span>
            </div>
            <input
              id="annual-lumpsum-slider"
              type="range"
              min="0"
              max="10000"
              step="250"
              value={inputs.yearlyLumpSum}
              onChange={(e) => onUpdateInputs({ yearlyLumpSum: Number(e.target.value) })}
              className="w-full accent-purple-600 cursor-pointer"
            />
            <p className="text-[11px] text-slate-500">e.g., Birthday gifts, tax refunds, grandparent contributions</p>
          </div>

          {/* Child Earned Income */}
          <div className="space-y-2 pt-2 border-t border-slate-100 dark:border-slate-800">
            <div className="flex justify-between items-center text-xs">
              <label className="font-semibold text-slate-700 dark:text-slate-300 flex items-center gap-1">
                Child Earned Income ($/year)
              </label>
              <span className="font-bold text-amber-600 dark:text-amber-400 text-xs">
                ${inputs.childEarnedIncome}/yr
              </span>
            </div>
            <input
              id="child-earned-income-input"
              type="number"
              min="0"
              max="7500"
              step="100"
              value={inputs.childEarnedIncome}
              onChange={(e) => {
                const nextIncome = Math.max(0, Number(e.target.value) || 0);
                const crossedThreshold = (inputs.childEarnedIncome <= 0) !== (nextIncome <= 0);
                onUpdateInputs({
                  childEarnedIncome: nextIncome,
                  ...(crossedThreshold
                    ? { customAllocations: getGoalDefaultAllocations(inputs.primaryGoal, nextIncome) }
                    : {}),
                });
              }}
              className="w-full text-xs px-3 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-900 dark:text-slate-100"
            />
            <p className="text-[11px] text-slate-500">
              Required to unlock <strong>Custodial Roth IRA</strong> eligibility (babysitting, modeling, family business wage).
            </p>
          </div>

          {/* Primary Strategy Goal */}
          <div className="space-y-3 pt-2 border-t border-slate-100 dark:border-slate-800">
            <label className="text-[11px] font-bold uppercase tracking-wider text-slate-400 dark:text-slate-500 block">
              Primary Financial Strategy Goal
            </label>
            <div className="space-y-2">
              {goalsList.map((g) => {
                const isSelected = inputs.primaryGoal === g.id;
                return (
                  <button
                    key={g.id}
                    id={`goal-button-${g.id}`}
                    onClick={() => handleGoalChange(g.id)}
                    className={`w-full text-left p-3 rounded-xl border text-xs transition-all flex items-start gap-3 ${
                      isSelected
                        ? 'bg-indigo-50/80 dark:bg-indigo-950/50 border-indigo-500 text-slate-900 dark:text-white shadow-xs ring-1 ring-indigo-500/30'
                        : 'bg-slate-50 dark:bg-slate-800/40 border-slate-200 dark:border-slate-800 text-slate-700 dark:text-slate-300 hover:border-slate-300'
                    }`}
                  >
                    <span className="text-lg">{g.icon}</span>
                    <div>
                      <div className="font-bold text-slate-900 dark:text-white">{g.label}</div>
                      <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">{g.desc}</div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Progressive Disclosure: Optional Parent Mega Backdoor Roth (after child plan is set) */}
          <div className="pt-3 border-t border-slate-100 dark:border-slate-800">
            <button
              type="button"
              onClick={() => setShowMegaBackdoorDrawer((prev) => !prev)}
              className="w-full flex items-center justify-between gap-2 p-3 rounded-xl bg-slate-50 dark:bg-slate-800/50 border border-slate-200 dark:border-slate-700/80 hover:border-teal-400 transition-all text-left"
            >
              <div>
                <div className="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
                  <span>Optional: Employer Mega Backdoor Roth?</span>
                  {inputs.hasMegaBackdoorRoth && (
                    <span className="text-[9px] font-mono uppercase px-1.5 py-0.5 rounded-full bg-teal-600 text-white">
                      Active
                    </span>
                  )}
                </div>
                <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                  Compare parent-controlled 2027 {formatCurrency(IRS_2027_LIMITS.total415c)} 401(k) → Roth IRA alongside child accounts
                </p>
              </div>
              <span className="text-xs font-bold text-teal-600 dark:text-teal-400 shrink-0">
                {showMegaBackdoorDrawer ? 'Hide' : 'Explore'}
              </span>
            </button>

            {showMegaBackdoorDrawer && (
              <div className="mt-3 p-3.5 rounded-xl bg-teal-50/50 dark:bg-teal-950/25 border border-teal-200 dark:border-teal-800/60 space-y-3">
                <div className="space-y-1.5">
                  <div className="flex justify-between items-center text-xs gap-2">
                    <label className="font-semibold text-slate-700 dark:text-slate-300">Parent Current Age</label>
                    <span className="font-bold font-mono text-teal-700 dark:text-teal-400 text-xs">
                      Age {parentAge} <span className="text-slate-500 font-sans font-normal">→ 59½ at Child Age {childAgeAtParent595}</span>
                    </span>
                  </div>
                  <input
                    id="parent-age-slider"
                    type="range"
                    min="22"
                    max="65"
                    step="1"
                    value={parentAge}
                    onChange={(e) => onUpdateInputs({ parentCurrentAge: Number(e.target.value) })}
                    className="w-full accent-teal-600 cursor-pointer"
                  />
                </div>

                <label className="flex items-start gap-2.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={inputs.hasMegaBackdoorRoth}
                    onChange={(e) => onUpdateInputs({ hasMegaBackdoorRoth: e.target.checked })}
                    className="mt-0.5 accent-teal-600 rounded cursor-pointer"
                  />
                  <div className="text-xs leading-snug">
                    <div className="font-bold text-slate-900 dark:text-white">
                      Overlay Parent 59½ Timeline &amp; 2×2 Matrix Comparison
                    </div>
                    <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                      Keeps your child sliders intact while showing when your own tax-free Roth unlocks (0% FAFSA, 100% parent control).
                    </p>
                  </div>
                </label>
              </div>
            )}
          </div>
        </div>

        {/* Right Output Column (7 cols) */}
        <div className="lg:col-span-7 space-y-6">
          {/* Smart Allocation Results Header */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-6 shadow-xs">
            <div className="flex items-center justify-between border-b border-slate-100 dark:border-slate-800 pb-4">
              <div>
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 dark:text-slate-500 flex items-center gap-2">
                  <PieChart className="w-4 h-4 text-indigo-600" /> Recommended Account Allocation
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Calculated based on your monthly budget of <strong className="font-mono text-slate-800 dark:text-slate-200">${inputs.monthlyContribution}/mo</strong>
                </p>
              </div>

              {isCustomized && (
                <button
                  id="reset-auto-button"
                  onClick={handleResetToAuto}
                  className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-indigo-600 dark:hover:text-indigo-400 underline font-medium"
                >
                  <RotateCcw className="w-3 h-3" /> Reset to Strategy Defaults
                </button>
              )}
            </div>

            {/* Live Visual Allocation Donut & Monthly Dollar Split */}
            {pieData.length > 0 && (
              <div className="mt-5 p-4 rounded-xl bg-slate-50/80 dark:bg-slate-950/60 border border-slate-200 dark:border-slate-800 grid grid-cols-1 sm:grid-cols-12 gap-4 items-center">
                <div className="sm:col-span-5 h-44">
                  <ResponsiveContainer width="100%" height="100%">
                    <RePieChart>
                      <Pie
                        data={pieData}
                        dataKey="value"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        innerRadius={44}
                        outerRadius={70}
                        paddingAngle={2}
                      >
                        {pieData.map((entry) => (
                          <Cell key={entry.id} fill={entry.color} stroke="none" />
                        ))}
                      </Pie>
                      <Tooltip
                        formatter={(value: number, _name: string, props: any) => [
                          `${value}% (${formatCurrency(props.payload.monthly)}/mo)`,
                          props.payload.name,
                        ]}
                        contentStyle={DARK_TOOLTIP_STYLE}
                      />
                    </RePieChart>
                  </ResponsiveContainer>
                </div>

                <div className="sm:col-span-7 space-y-3">
                  <div className="space-y-1.5">
                    {pieData.map((entry) => (
                      <div key={entry.id} className="flex items-center justify-between text-xs">
                        <div className="flex items-center gap-2">
                          <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: entry.color }} />
                          <span className="font-semibold text-slate-700 dark:text-slate-200">{entry.name}</span>
                        </div>
                        <div className="font-mono text-slate-600 dark:text-slate-300">
                          <strong className="text-slate-900 dark:text-white">{formatCurrency(entry.monthly)}/mo</strong>
                          <span className="text-slate-400 ml-1.5">({entry.value}%)</span>
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="grid grid-cols-2 gap-2 pt-2.5 border-t border-slate-200 dark:border-slate-800 text-xs">
                    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-2">
                      <span className="text-[10px] uppercase font-bold text-slate-400 block">Age 18 Projected</span>
                      <span className="font-mono font-extrabold text-teal-600 dark:text-teal-400">
                        {formatCurrency(totalAge18)}
                      </span>
                    </div>
                    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-2">
                      <span className="text-[10px] uppercase font-bold text-slate-400 block">Age 60 Projected</span>
                      <span className="font-mono font-extrabold text-indigo-600 dark:text-indigo-400">
                        {formatCurrency(totalAge60)}
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* Allocation List */}
            <div className="space-y-4 mt-5">
              {allocationResults.map((res) => {
                const acc = ACCOUNT_DATA[res.accountId];
                const isHighlighted = highlightedAccounts.has(res.accountId);
                return (
                  <div
                    key={res.accountId}
                    className={`p-4 rounded-xl border space-y-3 transition-all ${
                      isHighlighted
                        ? 'border-indigo-500 bg-indigo-50/50 dark:bg-indigo-950/30 ring-1 ring-indigo-500/30'
                        : 'border-slate-200 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-800/30'
                    }`}
                  >
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span
                          className="w-2.5 h-2.5 rounded-full shrink-0"
                          style={{ backgroundColor: ACCOUNT_HEX_COLORS[res.accountId] }}
                        />
                        <span className="font-bold text-sm text-slate-900 dark:text-white">{res.accountName}</span>
                        <span className="text-[10px] px-2 py-0.5 rounded-full bg-slate-200/70 dark:bg-slate-700 text-slate-600 dark:text-slate-300 font-mono">
                          {acc.shortName}
                        </span>
                        {res.accountId === 'custodial_roth_ira' && inputs.childEarnedIncome <= 0 && (
                          <span className="text-[10px] px-2 py-0.5 rounded-full bg-amber-100 dark:bg-amber-950/60 text-amber-800 dark:text-amber-300 border border-amber-300 dark:border-amber-800 font-semibold">
                            Needs Earned Income
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-3 text-xs font-bold">
                        <span className="text-slate-400 font-mono">{res.percentage}% split</span>
                        <span className="text-indigo-600 dark:text-indigo-400 text-sm font-extrabold font-mono">
                          ${res.monthlyAmount}/mo
                        </span>
                      </div>
                    </div>

                    {/* Progress Bar & Slider for Custom Override */}
                    <div className="space-y-1">
                      <div className="w-full bg-slate-200/80 dark:bg-slate-700 h-1.5 rounded-full overflow-hidden">
                        <div
                          className="h-full bg-indigo-600 transition-all duration-300"
                          style={{ width: `${res.percentage}%` }}
                        />
                      </div>
                      <div className="flex items-center justify-between gap-3 text-[11px] text-slate-400 flex-wrap">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span>Tweak % (auto-rebalances):</span>
                          {res.accountId === '529_plan' && totalMonthlyEquivalent > 0 && (
                            <button
                              type="button"
                              onClick={() => handleSetAccountTargetMonthly('529_plan', monthlyFor529Rollover)}
                              className="text-[10px] font-bold px-2 py-0.5 rounded-md bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-800 hover:bg-indigo-100 dark:hover:bg-indigo-900/60 transition-all"
                              title={`Sets 529 to ~${formatCurrency(monthlyFor529Rollover)}/mo to reach $35,000 by Age 18 at 7.5% CAGR`}
                            >
                              Target $35k Rollover (~{formatCurrency(monthlyFor529Rollover)}/mo)
                            </button>
                          )}
                          {res.accountId === 'trump_account' && totalMonthlyEquivalent > 0 && (
                            <button
                              type="button"
                              onClick={() => handleSetAccountTargetMonthly('trump_account', maxTrumpMonthly)}
                              className="text-[10px] font-bold px-2 py-0.5 rounded-md bg-amber-50 dark:bg-amber-950/60 text-amber-800 dark:text-amber-300 border border-amber-200 dark:border-amber-800 hover:bg-amber-100 dark:hover:bg-amber-900/60 transition-all"
                              title="Allocates up to $417/mo ($5,000/yr cap) while keeping the rest in your chosen strategy"
                            >
                              Max $5k/yr ({formatCurrency(Math.min(maxTrumpMonthly, Math.round(totalMonthlyEquivalent)))}/mo)
                            </button>
                          )}
                        </div>
                        <input
                          id={`custom-slider-${res.accountId}`}
                          type="range"
                          min="0"
                          max="100"
                          step="1"
                          value={inputs.customAllocations[res.accountId] ?? res.percentage}
                          onChange={(e) => handleCustomSliderChange(res.accountId, Number(e.target.value))}
                          className="flex-1 max-w-[160px] accent-indigo-600 cursor-pointer"
                        />
                      </div>
                    </div>

                    {/* Live Cap / Target Status Indicator */}
                    {res.accountId === '529_plan' && res.monthlyAmount > 0 && (
                      <div className={`text-[10px] font-semibold px-2.5 py-1 rounded-lg border ${
                        res.projectedAge18Moderate >= 35000
                          ? 'bg-emerald-50/70 dark:bg-emerald-950/30 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800/60'
                          : 'bg-slate-100 dark:bg-slate-800/60 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
                      }`}>
                        {res.projectedAge18Moderate >= 35000
                          ? `✓ Clears $35,000 SECURE 2.0 Roth rollover floor by Age 18 (${formatCurrency(res.projectedAge18Moderate)} projected)`
                          : `Needs ~${formatCurrency(monthlyFor529Rollover)}/mo to reach the $35,000 Roth rollover floor by Age 18`}
                      </div>
                    )}
                    {res.accountId === 'trump_account' && res.annualAmount > 0 && (
                      <div className={`text-[10px] font-semibold px-2.5 py-1 rounded-lg border ${
                        res.annualAmount > 5000
                          ? 'bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300 border-amber-300 dark:border-amber-800'
                          : 'bg-slate-100 dark:bg-slate-800/60 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
                      }`}>
                        {res.annualAmount > 5000
                          ? `⚠️ Exceeds $5,000/yr cap (${formatCurrency(res.annualAmount)}/yr) — click "Max $5k/yr" to cap it and shift overflow elsewhere`
                          : `${formatCurrency(res.annualAmount)} / $5,000 annual cap (${Math.min(100, Math.round((res.annualAmount / 5000) * 100))}% funded)`}
                      </div>
                    )}
                    {res.accountId === 'coverdell_esa' && res.annualAmount > 2000 && (
                      <div className="text-[10px] font-semibold px-2.5 py-1 rounded-lg border bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300 border-amber-300 dark:border-amber-800">
                        ⚠️ Exceeds $2,000/yr Coverdell ESA limit ({formatCurrency(res.annualAmount)}/yr)
                      </div>
                    )}

                    {/* Recommendation Reason & Impact */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] pt-1.5 border-t border-slate-200/60 dark:border-slate-700/60">
                      <div className="text-slate-500 dark:text-slate-400 italic">
                        "{res.recommendationReason}"
                      </div>
                      <div className="text-left sm:text-right text-slate-600 dark:text-slate-300 font-medium">
                        Age 18 Balance: <strong className="text-indigo-600 dark:text-indigo-400 font-mono">{formatCurrency(res.projectedAge18Moderate)}</strong>
                        <span className="block text-[10px] text-slate-400 font-mono">
                          Age 60 IRA Growth: {formatCurrency(res.projectedAge60Moderate)}
                        </span>
                      </div>
                    </div>

                    {/* Official Backing Links */}
                    {acc.officialLinks && acc.officialLinks.length > 0 && (
                      <div className="pt-2 border-t border-slate-200/60 dark:border-slate-700/40 flex flex-wrap items-center gap-2 text-[10px]">
                        <span className="text-slate-400 font-bold uppercase tracking-wider text-[9px]">Official Sources:</span>
                        {acc.officialLinks.map((link, lIdx) => (
                          <a
                            key={lIdx}
                            href={link.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-indigo-600 dark:text-indigo-300 hover:border-indigo-500 font-medium transition-all"
                            title={link.description}
                          >
                            <span>{link.source}</span>
                            <ExternalLink className="w-2.5 h-2.5 opacity-70" />
                          </a>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>

            {/* Custom Split Total Warning */}
            {customSum !== 100 && (
              <div className="mt-4 p-3 rounded-xl bg-amber-50 dark:bg-amber-950/40 border border-amber-300 dark:border-amber-800 text-amber-800 dark:text-amber-300 text-xs flex items-center justify-between">
                <span className="flex items-center gap-1.5 font-semibold">
                  <AlertCircle className="w-4 h-4 shrink-0" /> Custom allocations sum to {customSum}% (should equal 100%)
                </span>
                <button
                  id="reset-allocations-button"
                  onClick={handleResetToAuto}
                  className="px-2.5 py-1 rounded-md bg-amber-600 text-white font-bold text-[11px]"
                >
                  Auto Balance
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
