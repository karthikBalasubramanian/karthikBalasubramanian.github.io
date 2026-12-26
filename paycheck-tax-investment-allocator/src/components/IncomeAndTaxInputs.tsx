import React, { useState } from 'react';
import { UserFinancialInputs, FilingStatus, RsuVestSchedule } from '../types';
import { US_STATES } from '../data/taxRates';
import { BIWEEKLY_PERIOD_MONTHS } from '../utils/taxCalculator';
import { motion, AnimatePresence } from 'motion/react';
import { DollarSign, MapPin, Users, Calendar, Zap, Sparkles, ChevronUp, Edit3, ArrowDownCircle, TrendingUp, Layers } from 'lucide-react';

interface IncomeAndTaxInputsProps {
  inputs: UserFinancialInputs;
  onChange: (updated: Partial<UserFinancialInputs>) => void;
  onMaximizeAll: () => void;
  isCollapsed?: boolean;
  onToggleCollapse?: () => void;
  onVisualizeFlow?: () => void;
}

export const IncomeAndTaxInputs: React.FC<IncomeAndTaxInputsProps> = ({
  inputs,
  onChange,
  onMaximizeAll,
  isCollapsed: externalIsCollapsed,
  onToggleCollapse: externalOnToggleCollapse,
  onVisualizeFlow,
}) => {
  const [internalIsCollapsed, setInternalIsCollapsed] = useState(false);

  const isCollapsed = externalIsCollapsed !== undefined ? externalIsCollapsed : internalIsCollapsed;
  const toggleCollapse = externalOnToggleCollapse || (() => setInternalIsCollapsed(!internalIsCollapsed));

  const currentStateInfo = US_STATES[inputs.state] || US_STATES.OTHER;

  const annualSalary = inputs.payFrequency === 'biweekly' ? inputs.grossSalary * 26 : inputs.grossSalary;
  const biweeklySalary = inputs.payFrequency === 'annual' ? Math.round(inputs.grossSalary / 26) : inputs.grossSalary;
  const bonusPeriodNum = Math.min(26, Math.max(1, inputs.bonusPayPeriodNumber || 4));
  const payIncreasePct = Math.max(0, inputs.expectedYearlyPayIncreasePercent ?? 0);
  const raisedBiweeklySalary = Math.round(biweeklySalary * (1 + payIncreasePct / 100));
  const raiseStartPeriod = payIncreasePct > 0 && bonusPeriodNum < 26 ? bonusPeriodNum + 1 : null;
  
  const bonusVal = Math.round(
    (inputs.annualBonusIsPercent ?? true)
      ? (annualSalary * (inputs.annualBonusPercent || 0)) / 100
      : (inputs.annualBonusAmount || 0)
  );
  const rsuGrossAnnual = Math.max(0, Math.round(inputs.annualRsuGross || 0));
  const rsuSchedule: RsuVestSchedule = inputs.rsuVestSchedule === 'monthly' ? 'monthly' : 'quarterly';
  const rsuVestCount = rsuSchedule === 'monthly' ? 12 : 4;
  const rsuPerVestGross = rsuGrossAnnual > 0 ? Math.round(rsuGrossAnnual / rsuVestCount) : 0;

  const filingStatusLabels: Record<FilingStatus, string> = {
    single: 'Single',
    married: 'Married Filing Jointly',
    head_of_household: 'Head of Household',
  };

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl shadow-xs text-slate-900 dark:text-slate-100 overflow-hidden transition-all duration-300">
      <AnimatePresence initial={false} mode="wait">
        {isCollapsed ? (
          /* Collapsed Sleek Summary Bar */
          <motion.div
            key="collapsed"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.25 }}
            className="p-4 bg-slate-900 text-white flex flex-col md:flex-row md:items-center justify-between gap-3"
          >
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <div className="p-1.5 rounded-lg bg-[#1ab394]/20 text-[#1ab394] border border-[#1ab394]/30 flex items-center gap-1.5 font-bold">
                <DollarSign className="w-4 h-4" />
                <span>Input Setup Summary:</span>
              </div>

              <span className="bg-indigo-950 border border-indigo-700 text-indigo-300 font-bold px-2.5 py-1 rounded-lg flex items-center gap-1">
                <Calendar className="w-3 h-3 text-indigo-400" />
                IRS {inputs.taxYear || 2027}
              </span>

              <span className="bg-slate-800 border border-slate-700 text-emerald-300 font-mono font-bold px-2.5 py-1 rounded-lg">
                ${biweeklySalary.toLocaleString()}/bw (${annualSalary.toLocaleString()}/yr)
              </span>

              <span className="bg-slate-800 border border-slate-700 text-slate-200 font-medium px-2.5 py-1 rounded-lg flex items-center gap-1">
                <MapPin className="w-3 h-3 text-rose-400" />
                {currentStateInfo.name} ({inputs.state})
              </span>

              <span className="bg-slate-800 border border-slate-700 text-slate-200 font-medium px-2.5 py-1 rounded-lg flex items-center gap-1">
                <Users className="w-3 h-3 text-purple-400" />
                {filingStatusLabels[inputs.filingStatus]} ({inputs.dependents} Dep)
              </span>

              {bonusVal > 0 && (
                <span className="bg-amber-950/80 border border-amber-800/60 text-amber-300 font-mono text-[11px] px-2.5 py-1 rounded-lg flex items-center gap-1">
                  <Sparkles className="w-3 h-3 text-amber-400" />
                  +${bonusVal.toLocaleString()} Bonus (#{bonusPeriodNum})
                </span>
              )}

              {raiseStartPeriod && (
                <span className="bg-emerald-950/80 border border-emerald-800/60 text-emerald-300 font-mono text-[11px] px-2.5 py-1 rounded-lg flex items-center gap-1">
                  <TrendingUp className="w-3 h-3 text-emerald-400" />
                  +{payIncreasePct}% Raise from #{raiseStartPeriod}
                </span>
              )}

              {rsuGrossAnnual > 0 && (
                <span className="bg-sky-950/80 border border-sky-700/60 text-sky-300 font-mono text-[11px] px-2.5 py-1 rounded-lg flex items-center gap-1">
                  <Layers className="w-3 h-3 text-sky-400" />
                  +${rsuGrossAnnual.toLocaleString()} RSU ({rsuSchedule === 'monthly' ? 'Monthly' : 'Quarterly'})
                </span>
              )}
            </div>

            <div className="flex items-center gap-2 self-end md:self-auto">
              <button
                onClick={onMaximizeAll}
                className="flex items-center gap-1 px-2.5 py-1 text-[11px] font-bold rounded-lg bg-emerald-600/30 hover:bg-emerald-600/50 text-emerald-300 border border-emerald-500/40 transition-all"
                title="Maximize all IRS pre-tax and post-tax accounts"
              >
                <Zap className="w-3 h-3 fill-current text-yellow-300" />
                <span>Maximize</span>
              </button>

              <button
                onClick={toggleCollapse}
                className="flex items-center gap-1.5 px-3 py-1 text-xs font-bold rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white shadow-md transition-all"
              >
                <Edit3 className="w-3.5 h-3.5" />
                <span>Edit Inputs</span>
              </button>
            </div>
          </motion.div>
        ) : (
          /* Expanded Input Controls Form */
          <motion.div
            key="expanded"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.25 }}
            className="p-5 space-y-4"
          >
            {/* Header Bar */}
            <div className="flex items-center justify-between gap-3 border-b border-slate-100 pb-3">
              <div className="flex items-center gap-2">
                <div className="p-2 rounded-xl bg-[#1ab394]/10 text-[#1ab394] border border-[#1ab394]/20">
                  <DollarSign className="w-5 h-5" />
                </div>
                <div>
                  <h2 className="text-base font-bold text-slate-900">Paycheck &amp; Location Inputs</h2>
                  <p className="text-xs text-slate-500">Set your gross pay and state tax jurisdiction</p>
                </div>
              </div>

              <div className="flex items-center gap-2">
                {/* Maximize All Button */}
                <button
                  onClick={onMaximizeAll}
                  className="hidden sm:flex items-center gap-1.5 px-3 py-1.5 text-xs font-bold rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 text-white shadow-md border border-emerald-400/30 transition-all transform hover:scale-[1.02] active:scale-[0.98]"
                >
                  <Zap className="w-3.5 h-3.5 fill-current text-yellow-300" />
                  <span>Maximize All</span>
                </button>

                {/* Visualize & Focus Flow Button */}
                {onVisualizeFlow && (
                  <button
                    onClick={onVisualizeFlow}
                    className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-bold rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white shadow-md border border-indigo-400/30 transition-all transform hover:scale-[1.02] active:scale-[0.98]"
                  >
                    <ArrowDownCircle className="w-4 h-4 animate-bounce" />
                    <span>Visualize Flow ↓</span>
                  </button>
                )}

                {/* Collapse Chevron Button */}
                <button
                  onClick={toggleCollapse}
                  className="p-1.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-600 transition-all"
                  title="Collapse inputs card"
                >
                  <ChevronUp className="w-4 h-4" />
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
              {/* Tax Year Selector */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-600 flex items-center gap-1">
                  <Calendar className="w-3.5 h-3.5 text-indigo-600" />
                  <span>IRS Tax Year</span>
                </label>
                <select
                  value={inputs.taxYear || 2027}
                  onChange={(e) => onChange({ taxYear: parseInt(e.target.value) || 2027 })}
                  className="w-full bg-indigo-50/60 border border-indigo-200 rounded-xl py-2 px-3 text-sm text-indigo-950 font-bold focus:outline-none focus:border-indigo-500"
                >
                  <option value={2024}>2024 (Official IRS)</option>
                  <option value={2025}>2025 (Official IRS)</option>
                  <option value={2026}>2026 (Official IRS)</option>
                  <option value={2027}>2027 (Active IRS)</option>
                  <option value={2028}>2028 (Projected CPI-U)</option>
                </select>
              </div>

              {/* Salary Input */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-600 flex items-center gap-1 whitespace-nowrap">
                  <span>Gross Salary ({inputs.payFrequency === 'annual' ? 'Annual' : 'Biweekly'})</span>
                </label>
                <div className="relative">
                  <span className="absolute left-3 top-2.5 text-slate-400 font-bold">$</span>
                  <input
                    type="number"
                    value={inputs.grossSalary || ''}
                    onChange={(e) => onChange({ grossSalary: Math.max(0, parseFloat(e.target.value) || 0) })}
                    className="w-full bg-slate-50 border border-slate-200 rounded-xl py-2 pl-7 pr-3 text-sm font-mono text-slate-900 font-bold focus:outline-none focus:border-[#1ab394] focus:ring-1 focus:ring-[#1ab394]"
                    placeholder="e.g. 5000"
                  />
                </div>
                <p className="text-[11px] text-[#1ab394] font-mono font-bold">
                  {inputs.payFrequency === 'biweekly'
                    ? `≈ $${Math.round(inputs.grossSalary * 26).toLocaleString()}/yr`
                    : `≈ $${Math.round(inputs.grossSalary / 26).toLocaleString()}/bw`}
                </p>
              </div>

              {/* US State Selector */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-600 flex items-center gap-1">
                  <MapPin className="w-3.5 h-3.5 text-rose-500" />
                  <span>State (Tax Rules &amp; SDI)</span>
                </label>
                <select
                  value={inputs.state}
                  onChange={(e) => onChange({ state: e.target.value })}
                  className="w-full bg-slate-50 border border-slate-200 rounded-xl py-2 px-3 text-sm text-slate-900 font-medium focus:outline-none focus:border-[#1ab394]"
                >
                  {Object.entries(US_STATES).map(([code, info]) => (
                    <option key={code} value={code}>
                      {info.name} ({code}) {info.hasStateTax ? '' : '- 0% State Tax'}
                    </option>
                  ))}
                </select>
                {currentStateInfo.notes && (
                  <p className="text-[10px] text-slate-500 italic font-sans">{currentStateInfo.notes}</p>
                )}
              </div>

              {/* Filing Status */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-600 flex items-center gap-1">
                  <Users className="w-3.5 h-3.5 text-purple-600" />
                  <span>Filing Status</span>
                </label>
                <select
                  value={inputs.filingStatus}
                  onChange={(e) => onChange({ filingStatus: e.target.value as FilingStatus })}
                  className="w-full bg-slate-50 border border-slate-200 rounded-xl py-2 px-3 text-sm text-slate-900 font-medium focus:outline-none focus:border-[#1ab394]"
                >
                  <option value="single">Single</option>
                  <option value="married">Married Filing Jointly</option>
                  <option value="head_of_household">Head of Household</option>
                </select>
              </div>

              {/* Dependents & Age */}
              <div className="grid grid-cols-2 gap-2">
                <div className="space-y-1.5">
                  <label className="text-xs font-semibold text-slate-600">Dependents</label>
                  <input
                    type="number"
                    min={0}
                    max={10}
                    value={inputs.dependents}
                    onChange={(e) => onChange({ dependents: parseInt(e.target.value) || 0 })}
                    className="w-full bg-slate-50 border border-slate-200 rounded-xl py-2 px-3 text-sm text-slate-900 font-mono font-medium focus:outline-none focus:border-[#1ab394]"
                  />
                </div>
                <div className="space-y-1.5">
                  <label className="text-xs font-semibold text-slate-600">Age</label>
                  <input
                    type="number"
                    min={18}
                    max={90}
                    value={inputs.age}
                    onChange={(e) => onChange({ age: parseInt(e.target.value) || 30 })}
                    className="w-full bg-slate-50 border border-slate-200 rounded-xl py-2 px-3 text-sm text-slate-900 font-mono font-medium focus:outline-none focus:border-[#1ab394]"
                  />
                </div>
              </div>
            </div>

            {/* Annual Bonus Section */}
            <div className="mt-4 pt-4 border-t border-slate-800 bg-slate-950 rounded-xl p-4 border border-amber-500/40 shadow-xl space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-3">
                <div className="flex items-center gap-2">
                  <div className="p-2 rounded-xl bg-amber-500/10 text-amber-400 border border-amber-500/20">
                    <Sparkles className="w-5 h-5" />
                  </div>
                  <div>
                    <h3 className="text-xs sm:text-sm font-bold text-amber-300 uppercase tracking-wider flex items-center gap-2">
                      Annual One-Time Bonus
                      <span className="text-[10px] font-extrabold text-amber-200 bg-amber-950 px-2.5 py-0.5 rounded-full border border-amber-700/60 font-mono">
                        +${bonusVal.toLocaleString()} / year
                      </span>
                    </h3>
                    <p className="text-xs text-slate-300 font-medium">
                      Lump-sum performance bonus paid once a year (taxed at supplemental withholding rates)
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-1.5 flex-wrap">
                  <button
                    onClick={() => onChange({ annualBonusPercent: 15, annualBonusIsPercent: true })}
                    className={`text-[10px] font-bold px-2.5 py-1 rounded-lg border transition-all ${
                      (inputs.annualBonusIsPercent ?? true) && inputs.annualBonusPercent === 15
                        ? 'bg-amber-600 text-white border-amber-400 shadow'
                        : 'bg-slate-900 text-slate-300 border-slate-700 hover:bg-slate-800'
                    }`}
                  >
                    15% Target
                  </button>
                  <button
                    onClick={() => onChange({ annualBonusPercent: 20, annualBonusIsPercent: true })}
                    className={`text-[10px] font-bold px-2.5 py-1 rounded-lg border transition-all ${
                      (inputs.annualBonusIsPercent ?? true) && inputs.annualBonusPercent === 20
                        ? 'bg-amber-600 text-white border-amber-400 shadow'
                        : 'bg-slate-900 text-slate-300 border-slate-700 hover:bg-slate-800'
                    }`}
                  >
                    20%
                  </button>
                  <button
                    onClick={() => onChange({ annualBonusPercent: 10, annualBonusIsPercent: true })}
                    className={`text-[10px] font-bold px-2.5 py-1 rounded-lg border transition-all ${
                      (inputs.annualBonusIsPercent ?? true) && inputs.annualBonusPercent === 10
                        ? 'bg-amber-600 text-white border-amber-400 shadow'
                        : 'bg-slate-900 text-slate-300 border-slate-700 hover:bg-slate-800'
                    }`}
                  >
                    10%
                  </button>
                  <button
                    onClick={() => onChange({ annualBonusPercent: 0, annualBonusIsPercent: true })}
                    className={`text-[10px] font-bold px-2.5 py-1 rounded-lg border transition-all ${
                      inputs.annualBonusPercent === 0
                        ? 'bg-slate-700 text-white border-slate-500'
                        : 'bg-slate-900 text-slate-400 border-slate-800'
                    }`}
                  >
                    0% (No Bonus)
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 items-start">
                <div>
                  <label className="block text-[11px] font-bold text-slate-200 mb-1">
                    Bonus Amount ({inputs.annualBonusIsPercent ? '% of Gross Salary' : 'Fixed $'})
                  </label>
                  <div className="relative">
                    <input
                      type="number"
                      min={0}
                      max={inputs.annualBonusIsPercent ? 100 : 500000}
                      step={inputs.annualBonusIsPercent ? 1 : 1000}
                      value={inputs.annualBonusIsPercent ? inputs.annualBonusPercent : inputs.annualBonusAmount}
                      onChange={(e) => {
                        const val = Math.max(0, parseFloat(e.target.value) || 0);
                        if (inputs.annualBonusIsPercent) {
                          onChange({ annualBonusPercent: val });
                        } else {
                          onChange({ annualBonusAmount: val });
                        }
                      }}
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg py-2 px-3 text-xs font-mono font-bold text-white focus:outline-none focus:border-amber-500"
                    />
                    <span className="absolute right-3 top-2 text-slate-400 text-xs font-bold">
                      {inputs.annualBonusIsPercent ? '%' : '$'}
                    </span>
                  </div>
                </div>

                <div>
                  <label className="block text-[11px] font-bold text-slate-200 mb-1">
                    Bonus Paid On Paycheck #
                  </label>
                  <select
                    value={bonusPeriodNum}
                    onChange={(e) => onChange({ bonusPayPeriodNumber: parseInt(e.target.value) || 4 })}
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg py-2 px-3 text-xs font-mono font-bold text-amber-200 focus:outline-none focus:border-amber-500"
                  >
                    {Array.from({ length: 26 }, (_, i) => i + 1).map((num) => (
                      <option key={num} value={num}>
                        Paycheck #{num} ({BIWEEKLY_PERIOD_MONTHS[num - 1]})
                      </option>
                    ))}
                  </select>
                  <span className="text-[10px] text-slate-400 block mt-1">
                    Typically 3rd or 4th paycheck
                  </span>
                </div>

                <div className="lg:col-span-2 bg-emerald-950/30 border border-emerald-700/40 rounded-xl p-3 space-y-2">
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <label className="text-[11px] font-bold text-emerald-300 flex items-center gap-1.5">
                      <TrendingUp className="w-3.5 h-3.5 text-emerald-400" />
                      <span>Expected Yearly Pay Increase (%)</span>
                    </label>
                    <div className="flex items-center gap-1">
                      {[0, 3, 5, 8, 10].map((pct) => (
                        <button
                          key={pct}
                          type="button"
                          onClick={() => onChange({ expectedYearlyPayIncreasePercent: pct })}
                          className={`text-[10px] font-bold px-2 py-0.5 rounded border transition-all ${
                            payIncreasePct === pct
                              ? 'bg-emerald-600 text-white border-emerald-400'
                              : 'bg-slate-900 text-slate-300 border-slate-700 hover:bg-slate-800'
                          }`}
                        >
                          {pct}%
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex items-center gap-3">
                    <div className="relative w-28 shrink-0">
                      <input
                        type="number"
                        min={0}
                        max={100}
                        step={0.5}
                        value={inputs.expectedYearlyPayIncreasePercent ?? 0}
                        onChange={(e) =>
                          onChange({ expectedYearlyPayIncreasePercent: Math.min(100, Math.max(0, parseFloat(e.target.value) || 0)) })
                        }
                        className="w-full bg-slate-900 border border-emerald-700/60 rounded-lg py-1.5 px-3 text-xs font-mono font-bold text-emerald-200 focus:outline-none focus:border-emerald-400"
                      />
                      <span className="absolute right-2.5 top-1.5 text-emerald-400 text-xs font-bold">%</span>
                    </div>

                    <div className="text-[11px] text-slate-300 leading-tight">
                      {raiseStartPeriod ? (
                        <>
                          <span className="text-emerald-300 font-semibold block">
                            Applies starting Paycheck #{raiseStartPeriod} ({BIWEEKLY_PERIOD_MONTHS[raiseStartPeriod - 1]})
                          </span>
                          <span className="font-mono text-[10px] text-slate-300">
                            ${biweeklySalary.toLocaleString()} → <strong className="text-emerald-300">${raisedBiweeklySalary.toLocaleString()}/bw</strong>
                          </span>
                        </>
                      ) : (
                        <span className="text-slate-400 text-[10px]">
                          Set &gt; 0% to model post-bonus base salary raise on paychecks after #{bonusPeriodNum}
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 items-center pt-1">
                <div className="space-y-2.5 col-span-1 sm:col-span-2 pt-1">
                  <div className="flex items-center gap-2.5">
                    <label className="relative inline-flex items-center cursor-pointer shrink-0">
                      <input
                        type="checkbox"
                        checked={inputs.includeBonusIn401k ?? true}
                        onChange={(e) => onChange({ includeBonusIn401k: e.target.checked })}
                        className="sr-only peer"
                      />
                      <div className="w-8 h-4.5 bg-slate-800 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-slate-300 after:border after:rounded-full after:h-3.5 after:w-3.5 after:transition-all peer-checked:bg-amber-500"></div>
                    </label>
                    <span className="text-xs font-bold text-slate-100">
                      Apply 401(k) % &amp; Match to Bonus <span className="text-amber-300 font-mono font-semibold">(capped at IRS limit at Paycheck #{bonusPeriodNum})</span>
                    </span>
                  </div>

                  <div className="flex items-center gap-2.5">
                    <label className="relative inline-flex items-center cursor-pointer shrink-0">
                      <input
                        type="checkbox"
                        checked={inputs.includeBonusInHsa ?? false}
                        onChange={(e) => onChange({ includeBonusInHsa: e.target.checked })}
                        className="sr-only peer"
                      />
                      <div className="w-8 h-4.5 bg-slate-800 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-slate-300 after:border after:rounded-full after:h-3.5 after:w-3.5 after:transition-all peer-checked:bg-teal-500"></div>
                    </label>
                    <span className="text-xs font-bold text-slate-100">
                      Apply HSA to Bonus <span className="text-teal-300 font-mono font-semibold">(capped at statutory limit at Paycheck #{bonusPeriodNum})</span>
                    </span>
                  </div>

                  <div className="flex items-center gap-2.5">
                    <label className="relative inline-flex items-center cursor-pointer shrink-0">
                      <input
                        type="checkbox"
                        checked={inputs.includeBonusInEspp ?? false}
                        onChange={(e) => onChange({ includeBonusInEspp: e.target.checked })}
                        className="sr-only peer"
                      />
                      <div className="w-8 h-4.5 bg-slate-800 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-slate-300 after:border after:rounded-full after:h-3.5 after:w-3.5 after:transition-all peer-checked:bg-indigo-500"></div>
                    </label>
                    <span className="text-xs font-bold text-slate-100">
                      Apply ESPP % to Bonus <span className="text-indigo-300 font-mono font-semibold">(capped at $21.25k limit at Paycheck #{bonusPeriodNum})</span>
                    </span>
                  </div>
                </div>

                <div className="bg-amber-950/40 border border-amber-800/40 rounded-xl p-2.5 flex items-center justify-between">
                  <div>
                    <span className="text-[10px] uppercase font-bold text-amber-400 tracking-wider block">Bonus Gross Total</span>
                    <span className="text-sm font-bold text-white font-mono">
                      +${bonusVal.toLocaleString()} / year
                    </span>
                  </div>
                  <div className="text-right">
                    <span className="text-[10px] text-slate-400 block">Est. Supplemental Tax</span>
                    <span className="text-xs font-mono font-bold text-rose-400">
                      ~22% Fed + State/FICA
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* Annual RSU Equity Grant Section */}
            <div className="mt-4 pt-4 bg-slate-950 rounded-xl p-4 border border-sky-500/40 shadow-xl space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-3">
                <div className="flex items-center gap-2">
                  <div className="p-2 rounded-xl bg-sky-500/10 text-sky-400 border border-sky-500/20">
                    <Layers className="w-5 h-5" />
                  </div>
                  <div>
                    <h3 className="text-xs sm:text-sm font-bold text-sky-300 uppercase tracking-wider flex items-center gap-2">
                      Annual RSU Equity Grant (Gross)
                      {rsuGrossAnnual > 0 && (
                        <span className="text-[10px] font-extrabold text-sky-200 bg-sky-950 px-2.5 py-0.5 rounded-full border border-sky-700/60 font-mono">
                          +${rsuGrossAnnual.toLocaleString()} / year
                        </span>
                      )}
                    </h3>
                    <p className="text-xs text-slate-300 font-medium">
                      Enter annual gross RSU vest value — taxed automatically at supplemental rates (22% Fed + State + FICA/SDI) on each vest
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-1.5 flex-wrap">
                  {[0, 50000, 100000, 150000, 250000].map((amt) => (
                    <button
                      key={amt}
                      type="button"
                      onClick={() => onChange({ annualRsuGross: amt })}
                      className={`text-[10px] font-bold px-2.5 py-1 rounded-lg border transition-all ${
                        rsuGrossAnnual === amt
                          ? 'bg-sky-600 text-white border-sky-400 shadow'
                          : 'bg-slate-900 text-slate-300 border-slate-700 hover:bg-slate-800'
                      }`}
                    >
                      {amt === 0 ? '$0 (None)' : `$${amt / 1000}k`}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 items-center">
                <div>
                  <label className="block text-[11px] font-bold text-slate-200 mb-1">
                    Annual Gross RSU Value ($)
                  </label>
                  <div className="relative">
                    <span className="absolute left-3 top-2 text-sky-400 text-xs font-bold">$</span>
                    <input
                      type="number"
                      min={0}
                      max={10000000}
                      step={5000}
                      value={inputs.annualRsuGross || ''}
                      onChange={(e) => onChange({ annualRsuGross: Math.max(0, parseFloat(e.target.value) || 0) })}
                      placeholder="e.g. 100000"
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg py-2 pl-7 pr-3 text-xs font-mono font-bold text-white focus:outline-none focus:border-sky-500"
                    />
                  </div>
                </div>

                <div>
                  <label className="block text-[11px] font-bold text-slate-200 mb-1">
                    Vesting Schedule
                  </label>
                  <div className="grid grid-cols-2 gap-1.5 bg-slate-900 p-1 rounded-lg border border-slate-700">
                    <button
                      type="button"
                      onClick={() => onChange({ rsuVestSchedule: 'quarterly' })}
                      className={`py-1.5 px-2 rounded-md text-xs font-bold transition-all ${
                        rsuSchedule === 'quarterly'
                          ? 'bg-sky-600 text-white shadow'
                          : 'text-slate-300 hover:text-white'
                      }`}
                    >
                      Quarterly (4×/yr)
                    </button>
                    <button
                      type="button"
                      onClick={() => onChange({ rsuVestSchedule: 'monthly' })}
                      className={`py-1.5 px-2 rounded-md text-xs font-bold transition-all ${
                        rsuSchedule === 'monthly'
                          ? 'bg-sky-600 text-white shadow'
                          : 'text-slate-300 hover:text-white'
                      }`}
                    >
                      Monthly (12×/yr)
                    </button>
                  </div>
                </div>

                <div className="bg-sky-950/40 border border-sky-800/40 rounded-xl p-2.5 flex items-center justify-between">
                  <div>
                    <span className="text-[10px] uppercase font-bold text-sky-400 tracking-wider block">
                      Gross Per Vest ({rsuVestCount}×)
                    </span>
                    <span className="text-sm font-bold text-white font-mono">
                      {rsuGrossAnnual > 0 ? `+$${rsuPerVestGross.toLocaleString()} / vest` : '$0 / vest'}
                    </span>
                  </div>
                  <div className="text-right">
                    <span className="text-[10px] text-slate-400 block">Sell-to-Cover Tax</span>
                    <span className="text-xs font-mono font-bold text-rose-400">
                      22% Fed + State/FICA
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

