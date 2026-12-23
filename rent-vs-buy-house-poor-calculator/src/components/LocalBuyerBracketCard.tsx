import React from 'react';
import type { UserHousingInputs, HousePoorAnalysis } from '../types';
import {
  findCountyForZip,
  getClosestDownPaymentTier,
} from '../data/countyAffordability';
import { fmtCurrency as fmt } from '../utils/formatters';
import { Users, MapPin, TrendingUp, CheckCircle2, AlertTriangle, Info } from 'lucide-react';

interface LocalBuyerBracketCardProps {
  inputs: UserHousingInputs;
  analysis: HousePoorAnalysis;
}

export const LocalBuyerBracketCard: React.FC<LocalBuyerBracketCardProps> = ({ inputs, analysis }) => {
  const mode = inputs.assetType || 'primary_home';

  // Only show for real-estate ZIP searches (not general big purchases like vehicles/renovations)
  if (mode === 'big_purchase') return null;

  const activeZip = mode === 'rentvest' ? (inputs.rentvestZipCode || '') : (inputs.zipCode || '');
  const county = findCountyForZip(activeZip);

  // Strictly hide if the searched ZIP code's county is not in our Redfin affordability dataset
  if (!county) return null;

  const activeDownPct =
    mode === 'rentvest'
      ? (inputs.rentvestDownPaymentPercent ?? 20)
      : (inputs.downPaymentPercent ?? 20);
  const { dpKey, tier } = getClosestDownPaymentTier(county, activeDownPct);

  // Estimate annual gross household income from monthly liquid net take-home (~70% net-to-gross)
  const estAnnualGross = Math.round((inputs.monthlyTakeHome * 12) / 0.70);

  // Determine buyer bracket standing
  const incomeRatioToReq = tier.incomeReq > 0 ? estAnnualGross / tier.incomeReq : 0;
  let bracketBadge = '';
  let bracketColor = '';
  let bracketSummary = '';

  if (incomeRatioToReq >= 1.0) {
    bracketBadge = 'In / Above Median Buyer Bracket';
    bracketColor = 'bg-emerald-950 text-emerald-300 border-emerald-700/60';
    bracketSummary = `Your estimated gross income (~${fmt(estAnnualGross)}/yr) meets or exceeds the ${fmt(tier.incomeReq)}/yr Redfin estimates is needed to buy a median home (${fmt(county.medianPrice)}) in ${county.name} with ${dpKey}% down.`;
  } else if (estAnnualGross >= county.medianIncomeHomeowner || incomeRatioToReq >= 0.75) {
    bracketBadge = 'Starter / Entry Buyer Bracket';
    bracketColor = 'bg-amber-950 text-amber-300 border-amber-700/60';
    bracketSummary = `Your estimated income (~${fmt(estAnnualGross)}/yr) is ${estAnnualGross >= county.medianIncomeHomeowner ? 'at or above existing local homeowners' : 'above the county median'} (${fmt(county.medianIncomeAll)}/yr), though buying today's median listing requires ${fmt(tier.incomeReq)}/yr. Modest starter homes, townhomes/condos, or rentvesting fit this bracket best.`;
  } else {
    bracketBadge = 'Below Median Buyer Bracket Here';
    bracketColor = 'bg-rose-950 text-rose-300 border-rose-700/60';
    bracketSummary = `In ${county.name}, buying a median home (${fmt(county.medianPrice)}) requires ~${fmt(tier.incomeReq)}/yr — well above the county median household income (${fmt(county.medianIncomeAll)}/yr). Renting locally or rentvesting in a more affordable county keeps you financially ahead.`;
  }

  // Build income ladder bars scaled to max value
  const ladderItems = [
    { label: 'Local Renters (Median)', value: county.medianIncomeRenter, color: 'bg-slate-500' },
    { label: 'All Households (Median)', value: county.medianIncomeAll, color: 'bg-cyan-500' },
    { label: 'Existing Homeowners (Median)', value: county.medianIncomeHomeowner, color: 'bg-indigo-500' },
    { label: `You (Est. Gross from Net Pay)`, value: estAnnualGross, color: 'bg-emerald-400', isUser: true },
    { label: `Required for Median Home (${dpKey}% Down)`, value: tier.incomeReq, color: 'bg-rose-500' },
  ].filter((item) => item.value > 0);

  const maxLadderVal = Math.max(...ladderItems.map((i) => i.value), 1);

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl text-slate-100 space-y-5">
      {/* Header + Matched County Badge */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
            <Users className="w-6 h-6" />
          </div>
          <div>
            <h3 className="text-base sm:text-lg font-bold text-white flex items-center gap-2 flex-wrap">
              <span>Where You Stand vs. Local Buyers</span>
              <span className={`text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full border ${bracketColor}`}>
                {bracketBadge}
              </span>
            </h3>
            <p className="text-xs text-slate-400">
              Official Redfin County Affordability Tracker (as of {county.date}) • Matched to ZIP {activeZip.trim()}.
            </p>
          </div>
        </div>

        {/* Exact Matched County Pill */}
        <div className="flex items-center gap-2 bg-slate-950 border border-slate-800 px-3 py-2 rounded-xl shrink-0">
          <MapPin className="w-4 h-4 text-rose-400 shrink-0" />
          <span className="text-xs font-semibold text-slate-100">{county.name}</span>
        </div>
      </div>

      {/* Summary Callout */}
      <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 flex items-start gap-3 text-xs">
        {incomeRatioToReq >= 1 ? (
          <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
        ) : (
          <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
        )}
        <p className="text-slate-200 leading-relaxed">{bracketSummary}</p>
      </div>

      {/* Income Bracket Ladder */}
      <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-3">
        <div className="flex items-center justify-between text-xs">
          <span className="font-bold text-slate-200 flex items-center gap-1.5">
            <TrendingUp className="w-4 h-4 text-cyan-400" />
            <span>Income Bracket Comparison — {county.name}</span>
          </span>
          <span className="text-[10px] font-mono text-slate-400">
            Matched to {dpKey}% Down Payment Tier
          </span>
        </div>

        <div className="space-y-2.5">
          {ladderItems.map((item) => {
            const widthPct = Math.max(6, Math.min(100, (item.value / maxLadderVal) * 100));
            return (
              <div key={item.label} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className={item.isUser ? 'font-extrabold text-emerald-300' : 'text-slate-300 font-medium'}>
                    {item.isUser ? '★ ' : ''}{item.label}
                  </span>
                  <span className={`font-mono font-bold ${item.isUser ? 'text-emerald-300' : 'text-slate-200'}`}>
                    {fmt(item.value)}/yr
                  </span>
                </div>
                <div className="w-full h-2.5 bg-slate-900 rounded-full overflow-hidden border border-slate-800">
                  <div
                    style={{ width: `${widthPct}%` }}
                    className={`${item.color} h-full rounded-full transition-all duration-300`}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* 4 County Reality Tiles */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs font-mono">
        <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1">
          <span className="text-[10px] text-slate-400 font-sans uppercase font-bold block">County Median Home</span>
          <span className="text-lg font-extrabold text-white block">{fmt(county.medianPrice)}</span>
          <span className="text-[10px] text-slate-400 font-sans block">
            Your max safe: <strong className="text-indigo-300">{fmt(analysis.maxSafeHomePrice)}</strong>
          </span>
        </div>

        <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1">
          <span className="text-[10px] text-slate-400 font-sans uppercase font-bold block">Affordable Listing Share</span>
          <span className={`text-lg font-extrabold block ${tier.affShare >= 25 ? 'text-emerald-400' : tier.affShare >= 12 ? 'text-amber-300' : 'text-rose-400'}`}>
            {tier.affShare}%
          </span>
          <span className="text-[10px] text-slate-400 font-sans block">
            of listings affordable to median household
          </span>
        </div>

        <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1">
          <span className="text-[10px] text-slate-400 font-sans uppercase font-bold block">Median Buyer Payment</span>
          <span className="text-lg font-extrabold text-cyan-300 block">{fmt(tier.monthlyPay)}/mo</span>
          <span className="text-[10px] text-slate-400 font-sans block">
            {tier.shareOfInc}% of median income ({dpKey}% down)
          </span>
        </div>

        <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1">
          <span className="text-[10px] text-slate-400 font-sans uppercase font-bold block">Typical Save Time</span>
          <span className="text-lg font-extrabold text-purple-300 block">{tier.yrsToSave} yrs</span>
          <span className="text-[10px] text-slate-400 font-sans block">
            for median household to save {dpKey}% down
          </span>
        </div>
      </div>

      <p className="text-[10px] text-slate-400 flex items-center gap-1.5">
        <Info className="w-3.5 h-3.5 text-slate-500 shrink-0" />
        <span>
          Your annual gross income (~{fmt(estAnnualGross)}/yr) is estimated from your {fmt(inputs.monthlyTakeHome)}/mo net take-home pay (~70% net-to-gross). Redfin's "Income Required" assumes housing costs stay at 30% of gross income.
        </span>
      </p>
    </div>
  );
};
