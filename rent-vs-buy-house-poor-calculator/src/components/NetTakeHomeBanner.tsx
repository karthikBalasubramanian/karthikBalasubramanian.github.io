import React from 'react';
import type { UserHousingInputs } from '../types';
import { fmtCurrency as fmt } from '../utils/formatters';
import { Wallet } from 'lucide-react';

interface NetTakeHomeBannerProps {
  inputs: UserHousingInputs;
  onChange: (updated: Partial<UserHousingInputs>) => void;
  fromPaycheckApp?: boolean;
}

export const NetTakeHomeBanner: React.FC<NetTakeHomeBannerProps> = ({
  inputs,
  onChange,
  fromPaycheckApp,
}) => {
  const rsuMonthlyNet = Math.max(0, Math.min(inputs.monthlyTakeHome, Math.round(inputs.monthlyRsuNet || 0)));
  const baseMonthlyNet = Math.max(0, Math.round(inputs.monthlyTakeHome - rsuMonthlyNet));

  const handleBaseChange = (newBase: number) => {
    const cleanBase = Math.max(0, Math.round(newBase));
    onChange({ monthlyTakeHome: cleanBase + rsuMonthlyNet, monthlyRsuNet: rsuMonthlyNet });
  };

  const handleRsuChange = (newRsu: number) => {
    const cleanRsu = Math.max(0, Math.round(newRsu));
    onChange({ monthlyTakeHome: baseMonthlyNet + cleanRsu, monthlyRsuNet: cleanRsu });
  };

  return (
    <div className="bg-gradient-to-r from-slate-900 via-slate-900 to-indigo-950/80 border border-slate-800 rounded-2xl p-5 shadow-xl text-slate-100">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        
        <div className="flex items-center gap-3">
          <div className="p-3 rounded-xl bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 shrink-0">
            <Wallet className="w-6 h-6" />
          </div>
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-xs uppercase font-extrabold tracking-wider text-emerald-400">
                Step 1 Handoff Data
              </span>
              {fromPaycheckApp && (
                <span className="text-[10px] bg-emerald-950 text-emerald-300 border border-emerald-800 px-2 py-0.5 rounded-full font-mono">
                  ✓ Auto-synced from Paycheck Allocator
                </span>
              )}
            </div>
            <h2 className="text-lg font-bold text-white">
              Monthly Liquid Net Take-Home Pay
            </h2>
            <p className="text-xs text-slate-400">
              Total net cash in hand after taxes, 401(k), HSA &amp; ESPP — split between Base/Bonus and vested RSU net cash.
            </p>
          </div>
        </div>

        {/* Input Boxes: Base/Bonus + RSU Net = Total */}
        <div className="flex flex-wrap items-center gap-3 bg-slate-950 border border-slate-800 p-3 rounded-xl">
          <div>
            <label className="block text-[10px] uppercase font-bold text-slate-400">
              Base + Bonus Net ($/mo)
            </label>
            <div className="flex items-center gap-1 font-mono text-lg font-extrabold text-emerald-400">
              <span>$</span>
              <input
                type="number"
                value={baseMonthlyNet}
                onChange={(e) => handleBaseChange(parseFloat(e.target.value) || 0)}
                className="bg-transparent text-emerald-400 focus:outline-none w-24 font-mono"
              />
            </div>
          </div>

          <div className="border-l border-slate-800 pl-3">
            <label className="block text-[10px] uppercase font-bold text-sky-400">
              + RSU Net ($/mo)
            </label>
            <div className="flex items-center gap-1 font-mono text-lg font-extrabold text-sky-300">
              <span>$</span>
              <input
                type="number"
                value={rsuMonthlyNet}
                onChange={(e) => handleRsuChange(parseFloat(e.target.value) || 0)}
                className="bg-transparent text-sky-300 focus:outline-none w-24 font-mono"
              />
            </div>
          </div>

          <div className="border-l border-slate-800 pl-3 text-right">
            <span className="text-[10px] text-slate-400 block font-semibold">Total Monthly Net</span>
            <span className="text-sm font-mono font-black text-white block">
              {fmt(inputs.monthlyTakeHome)}/mo
            </span>
            <span className="text-[10px] font-mono text-slate-400">
              {fmt(inputs.monthlyTakeHome * 12)}/yr
            </span>
          </div>
        </div>

      </div>
    </div>
  );
};
