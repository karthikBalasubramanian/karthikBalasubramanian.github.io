import React, { useState } from 'react';
import { ParentInputs } from '../types';
import { US_STATES } from '../data/accountData';
import {
  GraduationCap,
  TrendingUp,
  Download,
  Sparkles,
  ShieldCheck,
  Building2,
  Calculator,
  Baby,
  Share2,
  Check,
  RotateCcw,
} from 'lucide-react';

interface HeaderProps {
  inputs: ParentInputs;
  onUpdateInputs: (updated: Partial<ParentInputs>) => void;
  onExportCSV: () => void;
  onShare: () => void;
  onReset: () => void;
  activeTab: string;
  setActiveTab: (tab: string) => void;
}

export const Header: React.FC<HeaderProps> = ({
  inputs,
  onUpdateInputs,
  onExportCSV,
  onShare,
  onReset,
  activeTab,
  setActiveTab,
}) => {
  const [copied, setCopied] = useState(false);

  const handleShare = () => {
    onShare();
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const navTabs = [
    { id: 'optimizer', label: 'Portfolio Allocator', icon: Calculator },
    { id: 'comparison', label: 'Account Matrix', icon: Building2 },
    { id: 'projections', label: 'Growth Scenarios', icon: TrendingUp },
    { id: 'rollover', label: 'Rollover Maximizer', icon: ShieldCheck },
    { id: 'spreadsheet', label: 'Excel Grid View', icon: GraduationCap },
    { id: 'ai_advisor', label: 'AI Advisor', icon: Sparkles },
  ];

  return (
    <header className="bg-slate-900 border-b border-slate-800 md:sticky md:top-0 z-50 shadow-xl text-slate-100">
      <div className="max-w-7xl mx-auto px-3 sm:px-6 lg:px-8 py-3">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          
          {/* Logo & Brand Title */}
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 sm:w-10 sm:h-10 rounded-xl bg-gradient-to-tr from-cyan-500 via-teal-600 to-indigo-600 flex items-center justify-center text-white font-black shadow-lg shrink-0">
              <Baby className="w-5 h-5 text-white" />
            </div>
            <div className="min-w-0">
              <h1 className="text-sm sm:text-lg font-extrabold text-white tracking-tight leading-tight flex items-center gap-2 flex-wrap">
                <span>Child Financial Investment Planner</span>
                <span className="text-[10px] font-mono uppercase bg-teal-500/20 text-teal-300 border border-teal-500/30 px-2 py-0.5 rounded-full">
                  Step 3 of 3
                </span>
              </h1>
              <p className="hidden sm:block text-xs text-slate-400 font-medium">
                Personal Wealth Operating System • 18-Year 529, Custodial IRA &amp; Trump Account Engine
              </p>
            </div>
          </div>

          {/* Stepper Navigation (3-Step Roadmap) */}
          <div className="flex items-center gap-2 flex-wrap">
            <div className="flex items-center gap-1 sm:gap-2 bg-slate-950 p-1.5 rounded-xl border border-slate-800 text-xs font-semibold overflow-x-auto">
              {/* Step 1 */}
              <a
                href="/paycheck-tax-investment-allocator/"
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-900 transition-all whitespace-nowrap"
              >
                <span className="w-4 h-4 rounded-full bg-slate-800 text-slate-300 text-[10px] flex items-center justify-center font-bold">1</span>
                <span>Paycheck Allocator</span>
              </a>

              <span className="text-slate-700 font-bold">→</span>

              {/* Step 2 */}
              <a
                href="/rent-vs-buy-house-poor-calculator/"
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-900 transition-all whitespace-nowrap"
              >
                <span className="w-4 h-4 rounded-full bg-slate-800 text-slate-300 text-[10px] flex items-center justify-center font-bold">2</span>
                <span>Lifestyle (Rent vs Buy)</span>
              </a>

              <span className="text-slate-700 font-bold">→</span>

              {/* Step 3 (Active) */}
              <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-teal-600 text-white font-bold shadow-md shadow-teal-950 whitespace-nowrap">
                <span className="w-4 h-4 rounded-full bg-white text-teal-700 text-[10px] flex items-center justify-center font-extrabold">3</span>
                <span>Child 529 Planner</span>
              </div>
            </div>
          </div>

        </div>

        {/* Navigation Tabs Sub-bar & Actions */}
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-2.5 mt-3 pt-2.5 border-t border-slate-800/80">
          
          <nav className="flex items-center gap-1 overflow-x-auto sm:flex-wrap py-0.5 no-scrollbar -mx-1 px-1">
            {navTabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  id={`nav-tab-${tab.id}`}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg whitespace-nowrap transition-all ${
                    isActive
                      ? 'bg-teal-600 text-white font-bold shadow-sm'
                      : 'text-slate-400 hover:text-white hover:bg-slate-950'
                  }`}
                >
                  <Icon className={`w-3.5 h-3.5 ${isActive ? 'text-white' : 'text-slate-400'}`} />
                  {tab.label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2 flex-wrap shrink-0">
            {/* State Tax Rule Selector */}
            <select
              id="state-tax-rule-select"
              value={inputs.state}
              onChange={(e) => onUpdateInputs({ state: e.target.value })}
              className="text-xs px-2.5 py-1.5 rounded-lg border border-slate-800 bg-slate-950 text-slate-200 focus:outline-none font-mono font-bold"
            >
              {US_STATES.map((st) => (
                <option key={st.code} value={st.code}>
                  {st.name} ({st.code})
                </option>
              ))}
            </select>

            {/* Share Scenario Button */}
            <button
              onClick={handleShare}
              title="Copy shareable link to this plan"
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-950 hover:bg-slate-800 text-slate-300 hover:text-white border border-slate-800 font-semibold text-xs transition-all"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Share2 className="w-3.5 h-3.5 text-sky-400" />}
              <span>{copied ? 'Copied!' : 'Share'}</span>
            </button>

            {/* Export CSV Button */}
            <button
              id="export-csv-button"
              onClick={onExportCSV}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-teal-600 hover:bg-teal-500 text-white font-bold text-xs transition-all shadow-md"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export CSV</span>
            </button>

            {/* Reset Button */}
            <button
              onClick={onReset}
              title="Reset to defaults"
              className="p-1.5 rounded-lg bg-slate-950 hover:bg-slate-800 text-slate-400 hover:text-rose-400 border border-slate-800 transition-all"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>

        </div>

      </div>
    </header>
  );
};
