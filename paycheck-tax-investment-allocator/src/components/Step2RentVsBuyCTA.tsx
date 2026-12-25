import React from 'react';
import { UserFinancialInputs, TaxBreakdownResult } from '../types';
import { Home, ArrowRight, Sparkles } from 'lucide-react';

interface Step2RentVsBuyCTAProps {
  inputs: UserFinancialInputs;
  taxResult: TaxBreakdownResult;
}

export const Step2RentVsBuyCTA: React.FC<Step2RentVsBuyCTAProps> = ({ inputs, taxResult }) => {
  const annualNetTimeline = taxResult.schedule?.totalNetTakeHomeAnnual || (taxResult.netTakeHomePayBiweekly * 26);
  const annualRsuNet = taxResult.schedule?.totalRsuNetAnnual || taxResult.rsuNetAnnual || 0;
  const annualBaseNet = Math.max(0, annualNetTimeline - annualRsuNet);
  const monthlyNet = Math.round(annualNetTimeline / 12);
  const baseMonthlyNet = Math.round(annualBaseNet / 12);
  const rsuMonthlyNet = Math.round(annualRsuNet / 12);
  const fmt = (val: number) =>
    new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 }).format(val);

  const queryParams = new URLSearchParams({
    monthlyNet: String(monthlyNet),
    state: inputs.state,
  });
  if (rsuMonthlyNet > 0) {
    queryParams.set('rsuMonthlyNet', String(rsuMonthlyNet));
    queryParams.set('baseMonthlyNet', String(baseMonthlyNet));
  }
  const targetUrl = `/rent-vs-buy-house-poor-calculator/?${queryParams.toString()}`;

  return (
    <div className="bg-gradient-to-r from-rose-950/80 via-slate-900 to-indigo-950 border border-rose-500/50 rounded-2xl p-6 shadow-2xl text-slate-100 space-y-4">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        
        <div className="flex items-start gap-4">
          <div className="p-3 rounded-2xl bg-rose-500/20 text-rose-300 border border-rose-500/30 shrink-0 mt-1">
            <Home className="w-8 h-8" />
          </div>

          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="text-[10px] uppercase font-mono font-bold bg-rose-950 text-rose-300 border border-rose-800 px-2 py-0.5 rounded-full">
                Next Step in Your Financial Roadmap • Step 2
              </span>
              <Sparkles className="w-4 h-4 text-amber-400" />
            </div>

            <h3 className="text-lg font-extrabold text-white">
              Now evaluate Primary Home, Rentvesting (Buy Outside City), or a Big Purchase against your budget!
            </h3>

            <p className="text-xs text-slate-300 max-w-2xl leading-relaxed">
              You have <strong className="text-emerald-400 font-mono">{fmt(monthlyNet)}/month</strong> in net take-home cash
              {rsuMonthlyNet > 0 && (
                <> (<span className="text-slate-200 font-mono">{fmt(baseMonthlyNet)}</span> base/bonus + <span className="text-sky-300 font-mono">{fmt(rsuMonthlyNet)}</span> RSU net)</>
              )}
              . Stress-test buying locally, renting while buying outside your city, or financing a major goal with our <strong className="text-rose-300">Big Purchase Affordability &amp; Lifestyle Planner</strong>!
            </p>
          </div>
        </div>

        {/* CTA Button */}
        <a
          href={targetUrl}
          className="flex items-center justify-center gap-2.5 px-6 py-3.5 rounded-xl bg-gradient-to-r from-rose-600 to-indigo-600 hover:from-rose-500 hover:to-indigo-500 text-white font-extrabold text-sm shadow-xl transition-all border border-rose-400/30 group shrink-0"
        >
          <span>Continue to Step 2: Big Purchase Planner</span>
          <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
        </a>

      </div>
    </div>
  );
};
