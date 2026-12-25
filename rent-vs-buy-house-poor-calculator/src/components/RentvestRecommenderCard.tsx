import React, { useMemo, useState } from 'react';
import type { UserHousingInputs } from '../types';
import {
  recommendTopRentvestZips,
  getAvailableRentvestStates,
  type RentvestRecommendation,
  type RentvestStrategy,
} from '../utils/rentvestRecommender';
import { fmtCurrency as fmt } from '../utils/formatters';
import { Sparkles, MapPin, TrendingUp, DollarSign, Scale, ExternalLink, CheckCircle2, ArrowDownRight } from 'lucide-react';

interface RentvestRecommenderCardProps {
  inputs: UserHousingInputs;
  onChange: (updated: Partial<UserHousingInputs>) => void;
}

const STRATEGIES: { id: RentvestStrategy; label: string; icon: typeof Scale }[] = [
  { id: 'balanced', label: 'Balanced Value', icon: Scale },
  { id: 'cashflow', label: 'Max Cashflow', icon: DollarSign },
  { id: 'appreciation', label: 'Max Appreciation', icon: TrendingUp },
];

export const RentvestRecommenderCard: React.FC<RentvestRecommenderCardProps> = ({ inputs, onChange }) => {
  const [strategy, setStrategy] = useState<RentvestStrategy>('balanced');
  const [limit, setLimit] = useState<5 | 10>(5);
  const [stateFilter, setStateFilter] = useState<string>('ALL');

  const availableStates = useMemo(() => getAvailableRentvestStates(), []);

  const { availableMonthlySurplus, recommendations, totalEligibleCount } = useMemo(
    () =>
      recommendTopRentvestZips(inputs, {
        strategy,
        limit,
        stateFilter,
      }),
    [inputs, strategy, limit, stateFilter]
  );

  if ((inputs.assetType || 'primary_home') !== 'rentvest') return null;

  const handleLoadZip = (rec: RentvestRecommendation) => {
    onChange({
      rentvestZipCode: rec.zip,
      rentvestCityName: rec.city,
      rentvestPropertyPrice: rec.medianPrice,
      rentvestPropertyTaxRate: rec.propertyTaxRate,
      rentvestInsuranceAnnual: rec.estimatedInsuranceAnnual,
      rentvestExpectedMonthlyRent: rec.estimatedMonthlyRent,
    });
  };

  const getWhyRentvest = (rec: RentvestRecommendation): string => {
    if (rec.netMonthlyCarry <= 0) return `Cashflow positive (+${fmt(-rec.netMonthlyCarry)}/mo)`;
    if (rec.capRatePercent >= 5.0 && rec.priceYoyPercent >= 5) return `Strong yield (${rec.capRatePercent}% cap) & growth`;
    if (rec.capRatePercent >= 5.0) return `High rental yield (${rec.capRatePercent}% cap)`;
    if (rec.priceYoyPercent >= 8) return `Strong appreciation (+${rec.priceYoyPercent}% YoY)`;
    if (rec.monthsOfSupply >= 5) return `Buyer leverage (${rec.monthsOfSupply} mos supply)`;
    return `Low ${fmt(rec.netMonthlyCarry)}/mo top-up & steady growth`;
  };

  return (
    <div className="bg-gradient-to-br from-slate-900 via-slate-900 to-indigo-950/50 border border-indigo-500/40 rounded-2xl p-5 sm:p-6 shadow-2xl text-slate-100 space-y-5">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="flex items-start gap-3">
          <div className="p-2.5 rounded-xl bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 shrink-0 mt-0.5">
            <Sparkles className="w-6 h-6" />
          </div>
          <div className="space-y-1">
            <div className="flex items-center gap-2 flex-wrap">
              <h3 className="text-base sm:text-lg font-extrabold text-white">
                Proactive Rentvesting Finder: Top {limit} ZIP Codes for Your Budget
              </h3>
              <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-300 border border-emerald-700/60">
                {totalEligibleCount.toLocaleString()} Eligible ZIPs
              </span>
            </div>
            <p className="text-xs text-slate-300">
              Based on your <strong className="text-emerald-300 font-mono">+{fmt(availableMonthlySurplus)}/mo</strong> remaining surplus (after local rent, lifestyle &amp; rainy-day buffer), ranked by Redfin Nov 2026 prices, YoY appreciation, estimated rental yield &amp; buyer leverage.
            </p>
          </div>
        </div>

        {/* Controls: Strategy, Top 5/10, State Filter */}
        <div className="flex items-center gap-2 flex-wrap">
          <div className="flex items-center gap-1 bg-slate-950 p-1 rounded-xl border border-slate-800">
            {STRATEGIES.map((s) => {
              const Icon = s.icon;
              const active = strategy === s.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => setStrategy(s.id)}
                  className={`flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-bold transition-all ${
                    active ? 'bg-indigo-600 text-white shadow' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{s.label}</span>
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-1 bg-slate-950 p-1 rounded-xl border border-slate-800">
            {([5, 10] as const).map((n) => (
              <button
                key={n}
                type="button"
                onClick={() => setLimit(n)}
                className={`px-2.5 py-1.5 rounded-lg text-[11px] font-mono font-bold transition-all ${
                  limit === n ? 'bg-emerald-600 text-white shadow' : 'text-slate-400 hover:text-white'
                }`}
              >
                Top {n}
              </button>
            ))}
          </div>

          <select
            value={stateFilter}
            onChange={(e) => setStateFilter(e.target.value)}
            className="bg-slate-950 border border-slate-800 rounded-xl px-2.5 py-2 text-xs font-semibold text-slate-200 focus:outline-none focus:border-indigo-500"
          >
            <option value="ALL">All US States</option>
            {availableStates.map((st) => (
              <option key={st} value={st}>
                {st} Only
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Recommendations Table */}
      {recommendations.length === 0 ? (
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-6 text-center space-y-1">
          <p className="text-sm font-bold text-amber-300">No ZIPs fit your current monthly surplus &amp; filters.</p>
          <p className="text-xs text-slate-400">
            Try switching to "All US States", increasing your down payment %, or trimming discretionary lifestyle expenses.
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto border border-slate-800 rounded-xl">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="bg-slate-950 text-slate-400 border-b border-slate-800 text-[11px]">
                <th className="p-3">#</th>
                <th className="p-3">Market &amp; ZIP</th>
                <th className="p-3 text-right">Median Price</th>
                <th className="p-3 text-right">Est. Rent</th>
                <th className="p-3 text-right">Net Carry / mo</th>
                <th className="p-3 text-right">Cap Rate</th>
                <th className="p-3 text-right">Price YoY</th>
                <th className="p-3 text-right">Leverage (Supply / S:L)</th>
                <th className="p-3">Why This Market</th>
                <th className="p-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 bg-slate-900/50">
              {recommendations.map((rec, idx) => {
                const isSelected = inputs.rentvestZipCode === rec.zip;
                return (
                  <tr
                    key={rec.zip}
                    className={`transition-colors hover:bg-slate-800/50 ${
                      isSelected ? 'bg-indigo-950/50 border-l-4 border-l-indigo-500' : ''
                    }`}
                  >
                    <td className="p-3 font-mono font-bold text-slate-400">#{idx + 1}</td>

                    <td className="p-3 whitespace-nowrap">
                      <div className="flex items-center gap-1.5 font-bold text-white">
                        <MapPin className="w-3.5 h-3.5 text-rose-400 shrink-0" />
                        <span>{rec.zip}</span>
                        <span className="text-slate-300 font-semibold">
                          — {rec.city}, {rec.state}
                        </span>
                        {rec.isParetoOptimal && (
                          <span
                            className="inline-flex items-center gap-0.5 text-[9px] font-mono bg-emerald-950 text-emerald-300 border border-emerald-700/60 px-1.5 py-0.5 rounded"
                            title="Best balance of rental yield, price growth, and monthly cost"
                          >
                            <Sparkles className="w-2.5 h-2.5" /> Best Trade-Off
                          </span>
                        )}
                      </div>
                      <span className="text-[10px] text-slate-400 block">
                        {rec.countyName || `${rec.state} Market`} • ${rec.ppsf}/sqft • {rec.propertyTaxRate}% tax
                      </span>
                    </td>

                    <td className="p-3 text-right font-mono">
                      <span className="font-bold text-slate-100 block">{fmt(rec.medianPrice)}</span>
                      <span className="text-[10px] text-slate-400 block">
                        {fmt(rec.downPaymentNeeded)} down
                      </span>
                    </td>

                    <td className="p-3 text-right font-mono font-bold text-emerald-300">
                      {fmt(rec.estimatedMonthlyRent)}/mo
                    </td>

                    <td className="p-3 text-right font-mono font-bold">
                      {rec.netMonthlyCarry <= 0 ? (
                        <span className="text-emerald-400">+{fmt(-rec.netMonthlyCarry)}/mo</span>
                      ) : (
                        <span className="text-amber-300">-{fmt(rec.netMonthlyCarry)}/mo</span>
                      )}
                      <span className="text-[10px] text-slate-400 font-sans block font-normal">
                        {rec.netMonthlyCarry <= 0 ? 'Cashflow +' : 'Monthly top-up'}
                      </span>
                    </td>

                    <td className="p-3 text-right font-mono font-bold text-cyan-300">
                      {rec.capRatePercent.toFixed(1)}%
                    </td>

                    <td className={`p-3 text-right font-mono font-bold ${rec.priceYoyPercent >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                      {rec.priceYoyPercent >= 0 ? `+${rec.priceYoyPercent}%` : `${rec.priceYoyPercent}%`}
                    </td>

                    <td className="p-3 text-right font-mono text-slate-300">
                      <span>{rec.monthsOfSupply} mos</span>
                      <span className="text-[10px] text-slate-400 block">{rec.saleToListRatio}% S:L • {rec.medianDom}d</span>
                    </td>

                    <td className="p-3 text-slate-300 text-[11px] font-medium">
                      {getWhyRentvest(rec)}
                    </td>

                    <td className="p-3 text-right whitespace-nowrap">
                      <div className="flex items-center justify-end gap-1.5">
                        <button
                          type="button"
                          onClick={() => handleLoadZip(rec)}
                          className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-bold transition-all ${
                            isSelected
                              ? 'bg-emerald-600/20 text-emerald-300 border border-emerald-500/40'
                              : 'bg-indigo-600 hover:bg-indigo-500 text-white shadow'
                          }`}
                        >
                          {isSelected ? (
                            <>
                              <CheckCircle2 className="w-3.5 h-3.5" />
                              <span>Loaded</span>
                            </>
                          ) : (
                            <>
                              <ArrowDownRight className="w-3.5 h-3.5" />
                              <span>Simulate</span>
                            </>
                          )}
                        </button>
                        <a
                          href={rec.mlsUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          title={`Browse ${rec.zip} on Redfin`}
                          className="p-1.5 rounded-lg bg-slate-950 border border-slate-800 text-slate-400 hover:text-white hover:border-slate-600 transition-all"
                        >
                          <ExternalLink className="w-3.5 h-3.5" />
                        </a>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <p className="text-[10px] text-slate-400">
        * Ranked automatically by rental yield, price growth, and buyer leverage across distinct cities. Click <strong>Simulate</strong> on any ZIP to auto-fill its Redfin median price, state property tax rate, insurance, and estimated monthly rent below.
      </p>
    </div>
  );
};
