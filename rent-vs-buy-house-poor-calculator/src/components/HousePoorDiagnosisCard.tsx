import React from 'react';
import type { UserHousingInputs, HousePoorAnalysis } from '../types';
import { calculateMortgagePiti } from '../utils/calculator';
import { fmtCurrency as fmt } from '../utils/formatters';
import { AlertTriangle, ShieldCheck, ShieldAlert, ExternalLink, Zap } from 'lucide-react';

interface HousePoorDiagnosisCardProps {
  inputs: UserHousingInputs;
  analysis: HousePoorAnalysis;
  onChange: (updated: Partial<UserHousingInputs>) => void;
}

export const HousePoorDiagnosisCard: React.FC<HousePoorDiagnosisCardProps> = ({ inputs, analysis, onChange }) => {
  const mode = inputs.assetType || 'primary_home';
  const mortgage = calculateMortgagePiti(inputs);
  const rv = analysis.rentvest;
  const bp = analysis.bigPurchase;
  const bufferTarget = inputs.rainyDayBufferTarget ?? 500;

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl text-slate-100 space-y-6">
      
      {/* Top Controls: Rainy Day Buffer Target Selector */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 bg-slate-950 p-3.5 rounded-xl border border-slate-800">
        <div className="flex items-center gap-2">
          <span className="text-xs font-bold text-slate-200">Desired Rainy Day Monthly Buffer Target:</span>
          <span className="text-[11px] text-slate-400 font-sans">(Cash leftover after PITI + Lifestyle)</span>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => onChange({ rainyDayBufferTarget: 500 })}
            className={`px-3 py-1 text-xs font-extrabold rounded-lg border transition-all ${
              bufferTarget === 500
                ? 'bg-emerald-600 text-white border-emerald-400 shadow-md ring-2 ring-emerald-500/30'
                : 'bg-slate-800 text-slate-300 border-slate-700 hover:bg-slate-700'
            }`}
          >
            +$500 / month
          </button>
          <button
            onClick={() => onChange({ rainyDayBufferTarget: 1000 })}
            className={`px-3 py-1 text-xs font-extrabold rounded-lg border transition-all ${
              bufferTarget === 1000
                ? 'bg-emerald-600 text-white border-emerald-400 shadow-md ring-2 ring-emerald-500/30'
                : 'bg-slate-800 text-slate-300 border-slate-700 hover:bg-slate-700'
            }`}
          >
            +$1,000 / month
          </button>
        </div>
      </div>

      {/* Dynamic Verdict Banner Header */}
      <div
        className={`p-5 rounded-2xl border transition-all ${
          analysis.verdictStatus === 'rent_recommended'
            ? 'bg-gradient-to-r from-rose-950/90 via-slate-950 to-slate-950 border-rose-500/80 shadow-2xl shadow-rose-950'
            : analysis.verdictStatus === 'caution'
            ? 'bg-gradient-to-r from-amber-950/90 via-slate-950 to-slate-950 border-amber-500/80 shadow-2xl shadow-amber-950'
            : 'bg-gradient-to-r from-emerald-950/90 via-slate-950 to-slate-950 border-emerald-500/80 shadow-2xl shadow-emerald-950'
        }`}
      >
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-start gap-3.5">
            <div
              className={`p-3 rounded-xl shrink-0 mt-1 ${
                analysis.verdictStatus === 'rent_recommended'
                  ? 'bg-rose-500/20 text-rose-400 border border-rose-500/30'
                  : analysis.verdictStatus === 'caution'
                  ? 'bg-amber-500/20 text-amber-400 border border-amber-500/30'
                  : 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30'
              }`}
            >
              {analysis.verdictStatus === 'rent_recommended' ? (
                <ShieldAlert className="w-7 h-7" />
              ) : analysis.verdictStatus === 'caution' ? (
                <AlertTriangle className="w-7 h-7" />
              ) : (
                <ShieldCheck className="w-7 h-7" />
              )}
            </div>

            <div className="space-y-1">
              <div className="flex items-center gap-2">
                <h2
                  className={`text-xl font-extrabold tracking-tight ${
                    analysis.verdictStatus === 'rent_recommended'
                      ? 'text-rose-400'
                      : analysis.verdictStatus === 'caution'
                      ? 'text-amber-400'
                      : 'text-emerald-400'
                  }`}
                >
                  {analysis.verdictTitle}
                </h2>
              </div>
              <p className="text-xs sm:text-sm text-slate-200 leading-relaxed font-medium">
                {analysis.verdictMessage}
              </p>
            </div>
          </div>

          {/* Live Redfin / MLS Deep Link Button (Primary Home & Rentvest Only) */}
          {mode !== 'big_purchase' && (
            <a
              href={analysis.mlsSearchUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="flex items-center justify-center gap-2 px-5 py-3 rounded-xl bg-gradient-to-r from-rose-600 to-indigo-600 hover:from-rose-500 hover:to-indigo-500 text-white font-bold text-xs shadow-lg transition-all shrink-0 font-sans border border-rose-400/30"
            >
              <span>Search MLS Listings in {mode === 'rentvest' ? (inputs.rentvestZipCode || '78704') : (inputs.zipCode || '95113')}</span>
              <ExternalLink className="w-4 h-4" />
            </a>
          )}
        </div>
      </div>

      {/* 4 Core Metrics Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
        
        {/* Monthly Net Take-Home */}
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-1">
          <span className="text-slate-400 uppercase font-bold text-[10px] block">Monthly Net Take-Home</span>
          <div className="text-xl font-extrabold font-mono text-emerald-400">
            {fmt(analysis.monthlyNetTakeHome)}
          </div>
          <span className="text-[10px] text-slate-400 block">
            {analysis.monthlyRsuNet > 0
              ? `${fmt(analysis.baseMonthlyNetTakeHome)} base + ${fmt(analysis.monthlyRsuNet)} RSU net`
              : 'Liquid cash in hand per month'}
          </span>
        </div>

        {/* Total Monthly Obligation Cost */}
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-1">
          <span className="text-slate-400 uppercase font-bold text-[10px] block">
            {mode === 'rentvest'
              ? 'Local Rent + Net Property Carry'
              : mode === 'big_purchase'
              ? 'Housing + Big Purchase Total'
              : 'Buying Housing PITI Cost'}
          </span>
          <div className="text-xl font-extrabold font-mono text-rose-400">
            {fmt(analysis.monthlyBuyHousingCost)} <span className="text-xs text-slate-400 font-normal">/mo</span>
          </div>
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-[10px] text-slate-400">
              {analysis.housingNetPercentBuy.toFixed(1)}% of Net Pay
            </span>
            <span
              className={`text-[9px] font-bold px-1.5 py-0.5 rounded-full border ${
                analysis.housingRiskTier === 'comfortable'
                  ? 'bg-emerald-950 text-emerald-300 border-emerald-700/60'
                  : analysis.housingRiskTier === 'hcol_stretch'
                  ? 'bg-amber-950 text-amber-300 border-amber-700/60'
                  : 'bg-rose-950 text-rose-300 border-rose-700/60'
              }`}
            >
              {analysis.housingRiskTier === 'comfortable'
                ? 'Comfortable'
                : analysis.housingRiskTier === 'hcol_stretch'
                ? 'HCOL Stretch'
                : 'House-Poor Risk'}
            </span>
          </div>
        </div>

        {/* Leftover Cash Buffer */}
        <div
          className={`border rounded-xl p-4 space-y-1 ${
            analysis.leftoverCashBufferBuy < bufferTarget
              ? 'bg-rose-950/30 border-rose-800/80 text-rose-300'
              : analysis.leftoverCashBufferBuy < bufferTarget * 2
              ? 'bg-amber-950/30 border-amber-800/80 text-amber-300'
              : 'bg-emerald-950/30 border-emerald-800/80 text-emerald-300'
          }`}
        >
          <span className="uppercase font-bold text-[10px] block text-slate-400">
            {mode === 'rentvest'
              ? 'Leftover Buffer (Rentvesting)'
              : mode === 'big_purchase'
              ? 'Leftover Buffer (After Purchase)'
              : 'Leftover Cash Buffer (Buy)'}
          </span>
          <div className="text-xl font-extrabold font-mono">
            {fmt(analysis.leftoverCashBufferBuy)} <span className="text-xs font-normal text-slate-400">/mo</span>
          </div>
          <span className="text-[10px] block">
            {analysis.leftoverCashBufferBuy < bufferTarget
              ? `🚨 Below your $${bufferTarget}/mo target!`
              : '✓ Safe emergency cash buffer'}
          </span>
          {analysis.monthlyRsuNet > 0 && (
            <span className="text-[10px] block text-sky-300/90 pt-0.5 border-t border-slate-800/80">
              {analysis.baseOnlyLeftoverCashBufferBuy >= 0
                ? `✓ Base pay alone clears (${fmt(analysis.baseOnlyLeftoverCashBufferBuy)}/mo left without RSUs)`
                : `⚠️ Relies on ${fmt(-analysis.baseOnlyLeftoverCashBufferBuy)}/mo of RSU net to clear`}
            </span>
          )}
        </div>

        {/* 4th Metric: Mode-specific comparison */}
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-1">
          {mode === 'rentvest' && rv ? (
            <>
              <span className="text-slate-400 uppercase font-bold text-[10px] block">Out-of-Area Net Cashflow</span>
              <div className={`text-xl font-extrabold font-mono ${rv.netMonthlyPropertyCarry <= 0 ? 'text-emerald-400' : 'text-amber-300'}`}>
                {rv.netMonthlyPropertyCarry <= 0 ? `+${fmt(-rv.netMonthlyPropertyCarry)}` : `-${fmt(rv.netMonthlyPropertyCarry)}`}
                <span className="text-xs text-slate-400 font-normal">/mo</span>
              </div>
              <span className="text-[10px] text-slate-300 font-semibold block">
                {rv.netMonthlyPropertyCarry <= 0
                  ? '✓ Rental income covers full PITI!'
                  : 'Monthly top-up on top of local rent'}
              </span>
            </>
          ) : mode === 'big_purchase' && bp ? (
            <>
              <span className="text-slate-400 uppercase font-bold text-[10px] block">Net Purchase Impact</span>
              <div className="text-xl font-extrabold font-mono text-amber-300">
                {fmt(bp.netMonthlyPurchaseCost)} <span className="text-xs text-slate-400 font-normal">/mo</span>
              </div>
              <span className="text-[10px] text-slate-300 font-semibold block">
                {bp.isCashPurchase
                  ? `All-cash (~${bp.monthsToSaveUpfrontCash} mos to save)`
                  : `Added on top of ${fmt(inputs.currentRent)}/mo housing`}
              </span>
            </>
          ) : (
            <>
              <span className="text-slate-400 uppercase font-bold text-[10px] block">Renting Monthly Cost</span>
              <div className="text-xl font-extrabold font-mono text-amber-300">
                {fmt(analysis.monthlyRentHousingCost)} <span className="text-xs text-slate-400 font-normal">/mo</span>
              </div>
              <span className="text-[10px] text-slate-300 font-semibold block">
                {analysis.monthlyRentSavings > 0
                  ? `Renting saves +${fmt(analysis.monthlyRentSavings)}/mo in cash flow!`
                  : 'Buying is cheaper than rent!'}
              </span>
            </>
          )}
        </div>

      </div>

      {/* Mode-Specific Cost Breakdown */}
      {mode === 'rentvest' && rv ? (
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-3">
          <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center justify-between flex-wrap gap-2">
            <span>Rentvesting Monthly Cashflow Breakdown (Out-of-Area PITI: {fmt(rv.totalPropertyPiti)}/mo vs Effective Rent: {fmt(rv.effectiveMonthlyRent)}/mo)</span>
            <span className="font-mono text-slate-400 text-[11px] font-normal">
              Property Price: {fmt(rv.propertyPrice)}
            </span>
          </h4>

          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3 font-mono text-xs text-center">
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Local City Rent</span>
              <span className="font-bold text-amber-300">-{fmt(inputs.currentRent)}</span>
            </div>
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Property P&amp;I</span>
              <span className="font-bold text-slate-200">-{fmt(rv.monthlyPrincipalAndInterest)}</span>
            </div>
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Tax + Ins + Maint</span>
              <span className="font-bold text-rose-300">-{fmt(rv.monthlyPropertyTax + rv.monthlyInsurance + rv.monthlyMaintenance + rv.monthlyHoa + rv.monthlyPmi)}</span>
            </div>
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Gross Rent Income</span>
              <span className="font-bold text-emerald-400">+{fmt(rv.grossMonthlyRent)}</span>
            </div>
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">PM + Vacancy</span>
              <span className="font-bold text-purple-300">-{fmt(rv.propertyMgmtMonthly + rv.vacancyLossMonthly)}</span>
            </div>
            <div className="bg-slate-900 border border-indigo-700/60 p-2.5 rounded-lg">
              <span className="text-[10px] text-indigo-300 font-sans block font-bold">Total Net Housing</span>
              <span className="font-bold text-white">{fmt(rv.combinedMonthlyHousingCost)}</span>
            </div>
          </div>
        </div>
      ) : mode === 'big_purchase' && bp ? (
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-3">
          <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center justify-between flex-wrap gap-2">
            <span>"{bp.purchaseName}" Monthly Cost Breakdown</span>
            <span className="font-mono text-slate-400 text-[11px] font-normal">
              Price: {fmt(bp.purchasePrice)} • Upfront Cash: {fmt(bp.downPaymentAmount)}
            </span>
          </h4>

          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3 font-mono text-xs text-center">
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Baseline Housing</span>
              <span className="font-bold text-amber-300">{fmt(inputs.currentRent)}</span>
            </div>
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Monthly Loan Payment</span>
              <span className="font-bold text-rose-300">{fmt(bp.monthlyLoanPayment)}</span>
            </div>
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Monthly Upkeep</span>
              <span className="font-bold text-teal-300">{fmt(bp.monthlyUpkeep)}</span>
            </div>
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Income / Savings Offset</span>
              <span className="font-bold text-emerald-400">-{fmt(bp.monthlyIncomeOffset)}</span>
            </div>
            <div className="bg-slate-900 border border-indigo-700/60 p-2.5 rounded-lg">
              <span className="text-[10px] text-indigo-300 font-sans block font-bold">Combined Monthly</span>
              <span className="font-bold text-white">{fmt(bp.combinedMonthlyHousingAndPurchase)}</span>
            </div>
          </div>
        </div>
      ) : (
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-3">
          <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center justify-between">
            <span>PITI Mortgage & Housing Expense Breakdown ({fmt(analysis.monthlyBuyHousingCost)}/mo)</span>
            <span className="font-mono text-slate-400 text-[11px] font-normal">
              Target Price: {fmt(inputs.targetHomePrice || 850000)}
            </span>
          </h4>

          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3 font-mono text-xs text-center">
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Principal & Interest</span>
              <span className="font-bold text-slate-200">{fmt(mortgage.monthlyPrincipalAndInterest)}</span>
            </div>

            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Property Tax</span>
              <span className="font-bold text-rose-300">{fmt(mortgage.monthlyPropertyTax)}</span>
              <span className="text-[9px] text-slate-500 font-sans block">Escrow Paid</span>
            </div>

            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Home Insurance</span>
              <span className="font-bold text-cyan-300">{fmt(mortgage.monthlyInsurance)}</span>
              <span className="text-[9px] text-slate-500 font-sans block">Escrow Paid</span>
            </div>

            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">PMI</span>
              <span className="font-bold text-purple-300">{fmt(mortgage.monthlyPmi)}</span>
              <span className="text-[9px] text-slate-500 font-sans block">{mortgage.monthlyPmi > 0 ? 'Escrow Paid' : 'None ($0)'}</span>
            </div>

            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">HOA Fee</span>
              <span className="font-bold text-amber-300">{fmt(mortgage.monthlyHoa)}</span>
              <span className="text-[9px] text-slate-500 font-sans block">Direct Pay</span>
            </div>

            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Maintenance (1%)</span>
              <span className="font-bold text-teal-300">{fmt(mortgage.monthlyMaintenance)}</span>
              <span className="text-[9px] text-slate-500 font-sans block">Out-of-Pocket</span>
            </div>
          </div>

          <div className="bg-slate-900/60 p-2.5 rounded-lg border border-slate-800 text-[11px] text-slate-400 flex items-center justify-between flex-wrap gap-2 font-sans">
            <span>
              🏛️ <strong>Escrow Account Notice:</strong> Escrow automatically collects <strong>Property Taxes</strong> ({fmt(mortgage.monthlyPropertyTax)}/mo) and <strong>Home Insurance</strong> ({fmt(mortgage.monthlyInsurance)}/mo).
            </span>
            <span className="text-teal-300">
              🛠️ <strong>Maintenance Fund ({fmt(mortgage.monthlyMaintenance)}/mo):</strong> Saved out-of-pocket (NOT in Escrow) for roof/HVAC repairs.
            </span>
          </div>
        </div>
      )}

      {/* Safe Max Purchase Price Recommendation */}
      <div className="bg-gradient-to-r from-slate-950 via-slate-900 to-indigo-950 border border-indigo-800/60 p-4 rounded-xl flex items-center justify-between flex-wrap gap-3">
        <div className="flex items-center gap-3">
          <div className="p-2 rounded-lg bg-indigo-500/20 text-indigo-300">
            <Zap className="w-5 h-5" />
          </div>
          <div>
            <span className="text-[10px] uppercase font-extrabold text-indigo-400 block tracking-wider">
              {mode === 'rentvest'
                ? 'Recommended Maximum Safe Out-of-Area Property Price'
                : mode === 'big_purchase'
                ? `Recommended Maximum Safe Price for "${bp?.purchaseName || 'Big Purchase'}"`
                : 'Recommended Maximum Safe Home Purchase Price Today'}
            </span>
            <p className="text-xs text-slate-300">
              {mode === 'big_purchase'
                ? `The highest price you can comfortably take on while keeping your ${fmt(inputs.currentRent)}/mo housing and ${fmt(bufferTarget)}/mo rainy day buffer.`
                : `The highest property price in ZIP ${mode === 'rentvest' ? (inputs.rentvestZipCode || '78704') : (inputs.zipCode || '95113')} you can buy today while maintaining your ${fmt(bufferTarget)}/mo rainy day buffer.`}
            </p>
          </div>
        </div>

        <div className="text-right font-mono">
          <span className="text-xl font-extrabold text-indigo-300 block">
            {fmt(analysis.maxSafeHomePrice)}
          </span>
          <span className="text-[10px] text-slate-400">
            vs {fmt(mode === 'rentvest' ? inputs.rentvestPropertyPrice : mode === 'big_purchase' ? inputs.bigPurchasePrice : inputs.targetHomePrice)} target price
          </span>
        </div>
      </div>

      {/* Life-First Philosophy Banner */}
      <div className="bg-slate-950 border border-amber-800/40 p-4 rounded-xl space-y-2">
        <div className="flex items-center gap-2 text-amber-400 font-bold text-xs">
          <span className="text-base">💡</span>
          <span className="uppercase tracking-wider">The Life-First Philosophy: Modest Home vs "Dream Home"</span>
        </div>
        <p className="text-xs text-slate-300 leading-relaxed italic">
          "Never restrict your quality of life, retirement savings, or child's future just to buy a house. It is 100% fine to buy a modest, smaller house (or rent) in ZIP {inputs.zipCode || '95113'} if it preserves your peace of mind and keeps your 401(k) and child 529 fully funded."
        </p>
        {!analysis.isReadyToBuyToday && (
          <div className="pt-2 text-xs font-semibold text-emerald-300 flex items-center gap-1.5 font-sans bg-emerald-950/40 p-2.5 rounded-lg border border-emerald-800/50">
            <span>🏡 <strong>Right-Sized Actionable Choice:</strong> Scale down from {fmt(inputs.targetHomePrice)} to ~{fmt(analysis.maxSafeHomePrice)} (e.g. 3-bed / 1500 sqft instead of a larger dream home) or rent today to preserve your {fmt(bufferTarget)}/mo rainy day cushion!</span>
          </div>
        )}
      </div>

    </div>
  );
};
