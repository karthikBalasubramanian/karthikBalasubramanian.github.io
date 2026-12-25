import React, { useMemo, useState } from 'react';
import type { UserHousingInputs, HousePoorAnalysis } from '../types';
import {
  recommendNearbyAffordableZips,
  type NearbyAffordableZip,
} from '../utils/rentvestRecommender';
import { fmtCurrency as fmt } from '../utils/formatters';
import { getPropertyTypeProfile } from '../utils/calculator';
import { Compass, MapPin, Car, GraduationCap, ExternalLink, ArrowDownRight, CheckCircle2, Sparkles } from 'lucide-react';

interface NearbyAffordableZipsCardProps {
  inputs: UserHousingInputs;
  analysis: HousePoorAnalysis;
  onChange: (updated: Partial<UserHousingInputs>) => void;
}

export const NearbyAffordableZipsCard: React.FC<NearbyAffordableZipsCardProps> = ({
  inputs,
  analysis,
  onChange,
}) => {
  // Null = follow target ZIP; once edited or Simulate is clicked, anchor Office ZIP so simulating nearby ZIPs doesn't re-center the list
  const [customOfficeZip, setCustomOfficeZip] = useState<string | null>(null);
  const [radiusMiles, setRadiusMiles] = useState<15 | 30 | 45 | 60 | 90>(45);
  const [limit, setLimit] = useState<5 | 10>(5);

  const commuteZip = customOfficeZip ?? (inputs.zipCode || '95113');

  const { originFound, targetSqFt, maxSafePiti, recommendations, totalFoundInRadius, relaxationHint } = useMemo(
    () =>
      recommendNearbyAffordableZips(inputs, {
        originZip: commuteZip,
        radiusMiles,
        limit,
        priority: 'balanced',
        includeStretch: false,
      }),
    [inputs, commuteZip, radiusMiles, limit]
  );

  if ((inputs.assetType || 'primary_home') !== 'primary_home') return null;

  const handleLoadNearbyZip = (rec: NearbyAffordableZip) => {
    if (customOfficeZip === null) {
      setCustomOfficeZip(commuteZip);
    }
    onChange({
      zipCode: rec.zip,
      cityName: rec.city,
      targetHomePrice: rec.estimatedSpecPrice,
      propertyTaxRate: rec.propertyTaxRate,
      homeInsuranceAnnual: Math.round(rec.estimatedSpecPrice * 0.0045),
    });
  };

  // Compute plain-English commute trade-off summary across returned matches
  const minDist = recommendations.length > 0 ? Math.min(...recommendations.map((r) => r.distanceMiles)) : 0;
  const maxDist = recommendations.length > 0 ? Math.max(...recommendations.map((r) => r.distanceMiles)) : 0;
  const minTime = recommendations.length > 0 ? Math.min(...recommendations.map((r) => r.estCommuteMinLow)) : 0;
  const maxTime = recommendations.length > 0 ? Math.max(...recommendations.map((r) => r.estCommuteMinHigh)) : 0;
  const activePropertyProfile = getPropertyTypeProfile(inputs.propertyType);
  const lowestPpsf = recommendations.length > 0 ? Math.min(...recommendations.map((r) => r.ppsf)) : 0;
  const highestBuffer = recommendations.length > 0 ? Math.max(...recommendations.map((r) => r.monthlyBufferLeft)) : 0;

  const getWhyReason = (rec: NearbyAffordableZip): string => {
    if (rec.distanceMiles <= minDist + 2) return 'Closest match for your home size';
    if (rec.ppsf === lowestPpsf) return `Most space for your dollar ($${rec.ppsf}/sqft)`;
    if (rec.monthlyBufferLeft === highestBuffer) return 'Biggest monthly cash cushion';
    if ((rec.priceYoyPercent ?? 0) >= 4) return `Growing market (+${rec.priceYoyPercent}% YoY)`;
    if ((rec.monthsOfSupply ?? 0) >= 5) return `Room to negotiate (${rec.monthsOfSupply} mos supply)`;
    return `Balanced commute & $${rec.ppsf}/sqft value`;
  };

  return (
    <div className="bg-gradient-to-br from-slate-900 via-slate-900 to-emerald-950/30 border border-emerald-500/40 rounded-2xl p-5 sm:p-6 shadow-2xl text-slate-100 space-y-5">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="flex items-start gap-3">
          <div className="p-2.5 rounded-xl bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 shrink-0 mt-0.5">
            <Compass className="w-6 h-6" />
          </div>
          <div className="space-y-1">
            <div className="flex items-center gap-2 flex-wrap">
              <h3 className="text-base sm:text-lg font-extrabold text-white">
                {analysis.isReadyToBuyToday
                  ? `Affordable ${activePropertyProfile.shortLabel} Areas Within ${radiusMiles} Miles`
                  : `Where Your ${targetSqFt.toLocaleString()} sqft (${inputs.targetBeds}bd/${inputs.targetBaths}ba) ${activePropertyProfile.shortLabel} Fits Safely`}
              </h3>
              {originFound && (
                <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-300 border border-emerald-700/60">
                  {totalFoundInRadius} Matching Areas
                </span>
              )}
            </div>
            <p className="text-xs text-slate-300">
              Matched to your <strong className="text-white">{targetSqFt.toLocaleString()} sqft ({inputs.targetBeds}bd/{inputs.targetBaths}ba) {activePropertyProfile.label}</strong> target within your <strong className="text-emerald-300 font-mono">{fmt(maxSafePiti)}/mo</strong> cashflow-safe budget (preserving your rainy-day cushion).
            </p>
          </div>
        </div>

        {/* Office ZIP + Radius + Top 5/10 */}
        <div className="flex items-center gap-2 flex-wrap">
          <div className="flex items-center gap-1.5 bg-slate-950 border border-slate-800 rounded-xl px-2.5 py-1.5 text-xs">
            <Car className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
            <span className="text-[10px] uppercase font-bold text-slate-400">Office ZIP:</span>
            <input
              type="text"
              maxLength={5}
              value={commuteZip}
              onChange={(e) => setCustomOfficeZip(e.target.value.replace(/[^\d]/g, ''))}
              className="bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 w-16 font-mono font-bold text-cyan-300 focus:outline-none focus:border-cyan-400"
              placeholder="95113"
            />
          </div>

          <div className="flex items-center gap-1 bg-slate-950 p-1 rounded-xl border border-slate-800">
            {([15, 30, 45, 60, 90] as const).map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => setRadiusMiles(r)}
                className={`px-2 py-1 rounded-lg text-[11px] font-mono font-bold transition-all ${
                  radiusMiles === r ? 'bg-emerald-600 text-white shadow' : 'text-slate-400 hover:text-white'
                }`}
              >
                {r}mi
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 bg-slate-950 p-1 rounded-xl border border-slate-800">
            {([5, 10] as const).map((n) => (
              <button
                key={n}
                type="button"
                onClick={() => setLimit(n)}
                className={`px-2 py-1 rounded-lg text-[11px] font-mono font-bold transition-all ${
                  limit === n ? 'bg-indigo-600 text-white shadow' : 'text-slate-400 hover:text-white'
                }`}
              >
                Top {n}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Honest Commute Trade-Off Callout */}
      {originFound && recommendations.length > 0 && (
        <div className="bg-slate-950/90 border border-cyan-800/40 rounded-xl px-4 py-2.5 text-xs text-slate-200 flex items-center gap-2.5">
          <Car className="w-4 h-4 text-cyan-400 shrink-0" />
          <span>
            <strong>Commute Trade-Off:</strong> To get your <strong>{targetSqFt.toLocaleString()} sqft ({inputs.targetBeds}bd/{inputs.targetBaths}ba)</strong> home safely under <strong>{fmt(maxSafePiti)}/mo</strong>, expect to commute{' '}
            <strong className="text-cyan-300 font-mono">
              {minDist === maxDist ? `${minDist} mi` : `${minDist}–${maxDist} mi`}
            </strong>{' '}
            each way (~{minTime}–{maxTime} min) to Office ZIP <strong>{commuteZip}</strong> across distinct sub-markets.
          </span>
        </div>
      )}

      {/* Results Table or Constraint Relaxation Guidance */}
      {!originFound ? (
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 text-center text-xs text-slate-400">
          Enter a valid 5-digit US Office / Target ZIP code above to scan nearby affordable ZIP codes.
        </div>
      ) : recommendations.length === 0 ? (
        <div className="bg-slate-950 border border-amber-800/50 rounded-xl p-5 space-y-3">
          <div className="space-y-1">
            <p className="text-sm font-bold text-amber-300">
              No ZIP within {radiusMiles} miles of {commuteZip} fits a {targetSqFt.toLocaleString()} sqft home under your safe {fmt(maxSafePiti)}/mo PITI cap.
            </p>
            <p className="text-xs text-slate-300">
              That's an honest constraint signal — rather than recommending a house-poor mortgage or a tiny condo, here are your exact relaxation levers:
            </p>
          </div>
          <div className="flex items-center gap-2 flex-wrap text-xs">
            {relaxationHint.nearestMatchingRadiusMiles !== null && relaxationHint.nearestMatchingRadiusMiles > radiusMiles && (
              <button
                type="button"
                onClick={() => setRadiusMiles(relaxationHint.nearestMatchingRadiusMiles! <= 60 ? 60 : 90)}
                className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold transition-all"
              >
                Expand Commute to ~{relaxationHint.nearestMatchingRadiusMiles} mi
              </button>
            )}
            {relaxationHint.maxAffordableSqFtInRadius !== null && relaxationHint.maxAffordableSqFtInRadius < targetSqFt && (
              <button
                type="button"
                onClick={() => onChange({ minSqFt: relaxationHint.maxAffordableSqFtInRadius! })}
                className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-bold transition-all"
              >
                Scale Target to {relaxationHint.maxAffordableSqFtInRadius.toLocaleString()} sqft
              </button>
            )}
            <button
              type="button"
              onClick={() => onChange({ assetType: 'rentvest' })}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-amber-300 border border-amber-700/50 font-bold transition-all"
            >
              Switch to Rentvest (Buy Outside City)
            </button>
          </div>
        </div>
      ) : (
        <div className="overflow-x-auto border border-slate-800 rounded-xl">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="bg-slate-950 text-slate-400 border-b border-slate-800 text-[11px]">
                <th className="p-3">Distinct Sub-Market &amp; ZIP</th>
                <th className="p-3 text-right">Commute</th>
                <th className="p-3 text-right">Est. {targetSqFt.toLocaleString()} sqft Price</th>
                <th className="p-3 text-right">Est. Monthly PITI</th>
                <th className="p-3 text-right">Buffer Left</th>
                <th className="p-3">Why This Area</th>
                <th className="p-3 text-center">Explore</th>
                <th className="p-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 bg-slate-900/50">
              {recommendations.map((rec) => {
                const isSelected = inputs.zipCode === rec.zip;
                return (
                  <tr
                    key={rec.zip}
                    className={`transition-colors hover:bg-slate-800/50 ${
                      isSelected ? 'bg-emerald-950/40 border-l-4 border-l-emerald-500' : ''
                    }`}
                  >
                    <td className="p-3 whitespace-nowrap">
                      <div className="flex items-center gap-1.5 font-bold text-white">
                        <MapPin className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                        <span>{rec.zip}</span>
                        <span className="text-slate-300 font-semibold">
                          — {rec.city}, {rec.state}
                        </span>
                        {rec.isParetoOptimal && (
                          <span
                            className="inline-flex items-center gap-0.5 text-[9px] font-mono bg-indigo-950 text-indigo-300 border border-indigo-700/60 px-1.5 py-0.5 rounded"
                            title="Best trade-off: no closer area is more affordable for your target size"
                          >
                            <Sparkles className="w-2.5 h-2.5" /> Best Trade-Off
                          </span>
                        )}
                        {rec.isStretch && (
                          <span className="text-[9px] font-mono bg-amber-950 text-amber-300 border border-amber-700/60 px-1.5 py-0.5 rounded">
                            STRETCH
                          </span>
                        )}
                      </div>
                      <span className="text-[10px] text-slate-400 block">
                        {rec.countyName || `${rec.state} Region`} • ${rec.ppsf}/sqft • {rec.propertyTaxRate}% tax
                        {rec.priceYoyPercent !== undefined ? ` • YoY ${rec.priceYoyPercent >= 0 ? '+' : ''}${rec.priceYoyPercent}%` : ''}
                      </span>
                    </td>

                    <td className="p-3 text-right font-mono whitespace-nowrap">
                      <span className="font-bold text-cyan-300 block">{rec.distanceMiles} mi</span>
                      <span className="text-[10px] text-slate-400 block">
                        ~{rec.estCommuteMinLow}–{rec.estCommuteMinHigh}m drive
                      </span>
                    </td>

                    <td className="p-3 text-right font-mono">
                      <span className="font-bold text-slate-100 block">{fmt(rec.estimatedSpecPrice)}</span>
                      <span className="text-[10px] text-slate-400 block">
                        ZIP med: {fmt(rec.medianPrice)}
                      </span>
                    </td>

                    <td className="p-3 text-right font-mono font-bold text-rose-300">
                      {fmt(rec.estimatedMonthlyPiti)}/mo
                    </td>

                    <td className={`p-3 text-right font-mono font-bold ${rec.isStretch ? 'text-amber-300' : 'text-emerald-400'}`}>
                      +{fmt(rec.monthlyBufferLeft)}/mo
                    </td>

                    <td className="p-3 text-slate-300 text-[11px] font-medium">
                      {getWhyReason(rec)}
                    </td>

                    <td className="p-3 text-center whitespace-nowrap">
                      <div className="inline-flex items-center gap-1.5">
                        <a
                          href={rec.mapsUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          title={`Check live commute from ${rec.zip} to ${commuteZip} on Google Maps`}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-slate-950 border border-slate-800 text-[10px] font-semibold text-cyan-300 hover:border-cyan-500 transition-all"
                        >
                          <Car className="w-3 h-3" />
                          <span>Traffic</span>
                        </a>
                        <a
                          href={rec.schoolsUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          title={`Check GreatSchools ratings in ${rec.zip}`}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-slate-950 border border-slate-800 text-[10px] font-semibold text-amber-300 hover:border-amber-500 transition-all"
                        >
                          <GraduationCap className="w-3 h-3" />
                          <span>Schools</span>
                        </a>
                        <a
                          href={rec.mlsUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          title={`Browse ${rec.zip} on Redfin`}
                          className="p-1 rounded-lg bg-slate-950 border border-slate-800 text-slate-400 hover:text-white hover:border-slate-600 transition-all"
                        >
                          <ExternalLink className="w-3 h-3" />
                        </a>
                      </div>
                    </td>

                    <td className="p-3 text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => handleLoadNearbyZip(rec)}
                        className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-bold transition-all ${
                          isSelected
                            ? 'bg-emerald-600/20 text-emerald-300 border border-emerald-500/40'
                            : 'bg-emerald-600 hover:bg-emerald-500 text-white shadow'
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
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <p className="text-[10px] text-slate-400">
        * Ranked automatically by affordability buffer, commute distance, and local value across distinct areas. Click <strong>Traffic</strong> for live rush-hour routes in Google Maps or <strong>Schools</strong> for GreatSchools ratings.
      </p>
    </div>
  );
};
