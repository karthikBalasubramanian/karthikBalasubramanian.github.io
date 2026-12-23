import React from 'react';
import type { UserHousingInputs, HousePoorAnalysis } from '../types';
import { fmtCurrency as fmt } from '../utils/formatters';
import { Landmark, Dices, PiggyBank, Scale, TrendingUp, Info } from 'lucide-react';

interface InstitutionalDecisionEngineProps {
  inputs: UserHousingInputs;
  analysis: HousePoorAnalysis;
}

export const InstitutionalDecisionEngine: React.FC<InstitutionalDecisionEngineProps> = ({ inputs, analysis }) => {
  const mode = inputs.assetType || 'primary_home';
  const inst = analysis.institutional;
  const rv = analysis.rentvest;
  const bp = analysis.bigPurchase;

  if (mode === 'rentvest' && rv) {
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl text-slate-100 space-y-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-slate-800 pb-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-gradient-to-br from-indigo-500/20 to-emerald-500/20 text-indigo-400 border border-indigo-500/30">
              <Landmark className="w-6 h-6" />
            </div>
            <div>
              <h3 className="text-base sm:text-lg font-bold text-white flex items-center gap-2">
                <span>Rentvesting Quantitative Analysis</span>
                <span className="text-xs font-mono font-bold px-2.5 py-0.5 rounded-full bg-indigo-950 text-indigo-300 border border-indigo-800">
                  Rent Locally + Own Elsewhere
                </span>
              </h3>
              <p className="text-xs text-slate-400">
                Evaluates rental yield, cash-on-cash return, vacancy stress test, and 10-year wealth vs. investing in the S&amp;P 500.
              </p>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {/* Card 1: Yield & Cash-on-Cash */}
          <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
              <span className="text-emerald-400 font-bold text-sm flex items-center gap-2"><PiggyBank className="w-4 h-4" /> Rental Yield &amp; Return Metrics</span>
              <span className="text-[10px] font-mono bg-emerald-950 text-emerald-300 px-2 py-0.5 rounded border border-emerald-800">Cash Invested: {fmt(rv.totalCashInvested)}</span>
            </div>
            <div className="grid grid-cols-2 gap-2.5 font-mono text-center text-xs">
              <div className="bg-slate-900 border border-slate-800 p-3 rounded-lg">
                <span className="text-[10px] text-slate-400 font-sans block">Cap Rate (NOI / Price)</span>
                <span className="font-extrabold text-emerald-400 text-lg">{rv.capRatePercent.toFixed(1)}%</span>
              </div>
              <div className="bg-slate-900 border border-slate-800 p-3 rounded-lg">
                <span className="text-[10px] text-slate-400 font-sans block">Cash-on-Cash Return</span>
                <span className={`font-extrabold text-lg ${rv.cashOnCashReturnPercent >= 0 ? 'text-cyan-300' : 'text-amber-300'}`}>
                  {rv.cashOnCashReturnPercent >= 0 ? `+${rv.cashOnCashReturnPercent.toFixed(1)}%` : `${rv.cashOnCashReturnPercent.toFixed(1)}%`}
                </span>
              </div>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed">
              Cap rate measures unlevered operating yield after taxes, insurance, maintenance, PM, and vacancy. Cash-on-Cash measures annual net cashflow divided by your {fmt(rv.totalCashInvested)} down payment + closing costs.
            </p>
          </div>

          {/* Card 2: 10-Yr Net Worth Comparison */}
          <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
              <span className="text-purple-400 font-bold text-sm flex items-center gap-2"><TrendingUp className="w-4 h-4" /> 10-Yr Wealth: Rentvest vs. S&amp;P 500</span>
              <span className="text-[10px] font-mono bg-purple-950 text-purple-300 px-2 py-0.5 rounded border border-purple-800">3.5% Appr vs 7% SPX</span>
            </div>
            <div className="grid grid-cols-2 gap-2.5 font-mono text-center text-xs">
              <div className="bg-slate-900 border border-slate-800 p-3 rounded-lg">
                <span className="text-[10px] text-slate-400 font-sans block">Rentvest 10-Yr Net Worth</span>
                <span className="font-extrabold text-emerald-400 text-lg">{fmt(rv.rentvestNetWorth10Yr)}</span>
              </div>
              <div className="bg-slate-900 border border-slate-800 p-3 rounded-lg">
                <span className="text-[10px] text-slate-400 font-sans block">Rent + Invest SPX (Post-Tax)</span>
                <span className="font-extrabold text-cyan-300 text-lg">{fmt(rv.rentAndInvestSpx10Yr)}</span>
              </div>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed">
              {rv.netWorthDelta10Yr >= 0
                ? <>Rentvesting edges out renting + index investing by <strong className="text-emerald-300">+{fmt(rv.netWorthDelta10Yr)}</strong> over 10 years (post-6% selling fee), driven by leveraged equity paydown from tenants.</>
                : <>Keeping your cash in S&amp;P 500 index funds outperforms this specific out-of-area property by <strong className="text-cyan-300">+{fmt(-rv.netWorthDelta10Yr)}</strong> over 10 years — look for higher rental yield or lower rates.</>}
            </p>
          </div>

          {/* Card 3: Vacancy Stress Test */}
          <div className="md:col-span-2 bg-slate-950 border border-slate-800 rounded-xl p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="space-y-1">
              <span className="text-xs font-bold text-amber-300 uppercase tracking-wider flex items-center gap-1.5">
                <Scale className="w-4 h-4" /> Vacancy Stress Test (If Vacancy Doubles to {Math.min(50, (inputs.rentvestVacancyPercent ?? 6) * 2)}%)
              </span>
              <p className="text-[11px] text-slate-300">
                Always verify your personal cashflow can survive an extended tenant turnover without tapping retirement accounts.
              </p>
            </div>
            <div className="text-right font-mono shrink-0">
              <span className="text-[10px] text-slate-400 block">Stressed Monthly Property Carry</span>
              <span className={`text-lg font-extrabold ${rv.stressedMonthlyCarryIfVacancyDoubles <= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                {rv.stressedMonthlyCarryIfVacancyDoubles <= 0
                  ? `+${fmt(-rv.stressedMonthlyCarryIfVacancyDoubles)}/mo`
                  : `-${fmt(rv.stressedMonthlyCarryIfVacancyDoubles)}/mo`}
              </span>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (mode === 'big_purchase' && bp) {
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl text-slate-100 space-y-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-slate-800 pb-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-gradient-to-br from-amber-500/20 to-rose-500/20 text-amber-400 border border-amber-500/30">
              <Scale className="w-6 h-6" />
            </div>
            <div>
              <h3 className="text-base sm:text-lg font-bold text-white flex items-center gap-2">
                <span>True Cost of Ownership &amp; Opportunity Cost Engine</span>
                <span className="text-xs font-mono font-bold px-2.5 py-0.5 rounded-full bg-amber-950 text-amber-300 border border-amber-800">
                  5-Yr &amp; 10-Yr Trade-Off
                </span>
              </h3>
              <p className="text-xs text-slate-400">
                Measures total cash spent, estimated resale value after depreciation/appreciation, and what that cash would grow to in the S&amp;P 500 (7%/yr).
              </p>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {/* Card 1: 5-Year True Net Cost */}
          <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
              <span className="text-rose-400 font-bold text-sm flex items-center gap-2"><Scale className="w-4 h-4" /> 5-Year True Cost Breakdown</span>
              <span className="text-[10px] font-mono bg-rose-950 text-rose-300 px-2 py-0.5 rounded border border-rose-800">
                {inputs.bigPurchaseAnnualDepreciationPercent >= 0 ? `-${inputs.bigPurchaseAnnualDepreciationPercent}%/yr Depr` : `+${Math.abs(inputs.bigPurchaseAnnualDepreciationPercent)}%/yr Appr`}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2 font-mono text-center text-xs">
              <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
                <span className="text-[10px] text-slate-400 font-sans block">5-Yr Cash Out</span>
                <span className="font-extrabold text-rose-400 text-sm">{fmt(bp.totalCashOutlay5Yr)}</span>
              </div>
              <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
                <span className="text-[10px] text-slate-400 font-sans block">Est. 5-Yr Value</span>
                <span className="font-extrabold text-emerald-400 text-sm">{fmt(bp.estimatedResidualValue5Yr)}</span>
              </div>
              <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
                <span className="text-[10px] text-slate-400 font-sans block">True 5-Yr Cost</span>
                <span className="font-extrabold text-amber-300 text-sm">{fmt(bp.trueNetCost5Yr)}</span>
              </div>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed">
              Total cash spent over 5 years (down payment + loan payments + upkeep) minus your estimated remaining equity = <strong className="text-amber-300">{fmt(bp.trueNetCost5Yr)}</strong> real economic cost ({fmt(Math.round(bp.trueNetCost5Yr / 60))}/mo effective).
            </p>
          </div>

          {/* Card 2: Opportunity Cost vs S&P 500 */}
          <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
              <span className="text-cyan-400 font-bold text-sm flex items-center gap-2"><TrendingUp className="w-4 h-4" /> S&amp;P 500 Opportunity Cost (7%/yr)</span>
              <span className="text-[10px] font-mono bg-cyan-950 text-cyan-300 px-2 py-0.5 rounded border border-cyan-800">If Invested Instead</span>
            </div>
            <div className="grid grid-cols-2 gap-2.5 font-mono text-center text-xs">
              <div className="bg-slate-900 border border-slate-800 p-3 rounded-lg">
                <span className="text-[10px] text-slate-400 font-sans block">5-Yr Portfolio Value</span>
                <span className="font-extrabold text-cyan-300 text-lg">{fmt(bp.opportunityCostSpx5Yr)}</span>
              </div>
              <div className="bg-slate-900 border border-slate-800 p-3 rounded-lg">
                <span className="text-[10px] text-slate-400 font-sans block">10-Yr Portfolio Value</span>
                <span className="font-extrabold text-indigo-300 text-lg">{fmt(bp.opportunityCostSpx10Yr)}</span>
              </div>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed">
              Investing the {fmt(bp.downPaymentAmount)} upfront plus ongoing payments at 7%/yr would grow to <strong className="text-indigo-300">{fmt(bp.opportunityCostSpx10Yr)}</strong> in 10 years. That doesn't mean don't buy it — it makes the true wealth trade-off transparent.
            </p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl text-slate-100 space-y-6">
      
      {/* Engine Title Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-gradient-to-br from-purple-500/20 to-indigo-500/20 text-purple-400 border border-purple-500/30">
            <Landmark className="w-6 h-6" />
          </div>
          <div>
            <h3 className="text-base sm:text-lg font-bold text-white flex items-center gap-2">
              <span>Institutional Quantitative Decision Engine</span>
              <span className="text-xs font-mono font-bold px-2.5 py-0.5 rounded-full bg-purple-950 text-purple-300 border border-purple-800">
                5 Wall-Street Layers
              </span>
            </h3>
            <p className="text-xs text-slate-400">
              Unrecoverable Costs, Dynamic Tax Shields, Crossover Break-Even, NPV Differential, & Monte Carlo Simulations.
            </p>
          </div>
        </div>

        {/* Monte Carlo Confidence Badge */}
        <div className="flex items-center gap-2.5 bg-gradient-to-r from-purple-950 to-indigo-950 border border-purple-700/60 p-3 rounded-xl font-mono text-xs text-purple-200 shrink-0">
          <Dices className="w-5 h-5 text-purple-400 shrink-0" />
          <div>
            <span className="text-[10px] text-purple-300 font-sans block font-bold">Monte Carlo Confidence (1k Sims)</span>
            <span className={`font-extrabold text-sm ${inst.monteCarloConfidenceScore >= 50 ? 'text-emerald-400' : 'text-cyan-300'}`}>
              {inst.monteCarloConfidenceScore >= 50
                ? `${inst.monteCarloConfidenceScore}% Buy Win Rate`
                : `${100 - inst.monteCarloConfidenceScore}% Rent Win Rate`}
            </span>
          </div>
        </div>
      </div>

      {/* 5 Institutional Layer Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        
        {/* LAYER 1: Unrecoverable Cost Equation */}
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 space-y-3.5">
          <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
            <div className="flex items-center gap-2 text-rose-400 font-bold text-sm">
              <Scale className="w-4 h-4 text-rose-400" />
              <span>Layer 1: Unrecoverable Cost Equation</span>
            </div>
            <span className="text-[10px] font-mono bg-rose-950 text-rose-300 px-2 py-0.5 rounded border border-rose-800">
              The "5% Rule"
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2.5 font-mono text-center text-xs">
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Monthly Unrecoverable Buy</span>
              <span className="font-extrabold text-rose-400 text-base">{fmt(inst.unrecoverableBuyMonthly)}</span>
              <span className="text-[9px] text-slate-500 font-sans block">Interest + Tax + Maint + CapOp</span>
            </div>

            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Monthly Unrecoverable Rent</span>
              <span className="font-extrabold text-amber-300 text-base">{fmt(inst.unrecoverableRentMonthly)}</span>
              <span className="text-[9px] text-slate-500 font-sans block">100% Lost to Rent</span>
            </div>
          </div>

          {/* Simple Explanation Callout */}
          <div className="bg-slate-900/90 border border-indigo-900/60 p-3 rounded-lg space-y-1 text-xs">
            <div className="flex items-center gap-1.5 text-indigo-300 font-bold text-[11px]">
              <Info className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
              <span>Explanation:</span>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed font-sans">
              When you pay your mortgage, think of it as two buckets: <strong className="text-rose-300">The Burned Bucket</strong> (interest, tax, repairs) and <strong className="text-emerald-300">Your Piggy Bank</strong> (principal paydown). Renting burns 100% of cash, whereas buying puts <strong className="text-emerald-300">{fmt(inst.principalEquityPaydownMonthly)}/mo</strong> straight back into your own piggy bank!
            </p>
          </div>
        </div>

        {/* LAYER 2: Dynamic Tax Shield Engine */}
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 space-y-3.5">
          <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
            <div className="flex items-center gap-2 text-emerald-400 font-bold text-sm">
              <PiggyBank className="w-4 h-4 text-emerald-400" />
              <span>Layer 2: Dynamic Tax Shield Engine</span>
            </div>
            <span className="text-[10px] font-mono bg-emerald-950 text-emerald-300 px-2 py-0.5 rounded border border-emerald-800">
              SALT Cap $10k
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2.5 font-mono text-center text-xs">
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Monthly IRS Tax Refund</span>
              <span className="font-extrabold text-emerald-400 text-base">+{fmt(inst.taxShieldMonthlyRefund)}/mo</span>
              <span className="text-[9px] text-slate-500 font-sans block">Income Tax Reduction</span>
            </div>

            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">Effective After-Tax PITI</span>
              <span className="font-extrabold text-cyan-300 text-base">{fmt(inst.afterTaxMonthlyPiti)}/mo</span>
              <span className="text-[9px] text-slate-500 font-sans block">Real Out-of-Pocket</span>
            </div>
          </div>

          {/* Simple Explanation Callout */}
          <div className="bg-slate-900/90 border border-indigo-900/60 p-3 rounded-lg space-y-1 text-xs">
            <div className="flex items-center gap-1.5 text-indigo-300 font-bold text-[11px]">
              <Info className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
              <span>Explanation:</span>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed font-sans">
              Think of the government giving you a monthly coupon for buying a home. Because mortgage interest is tax-deductible, Uncle Sam reduces your income taxes by <strong className="text-emerald-300">+{fmt(inst.taxShieldMonthlyRefund)} every single month</strong>!
            </p>
          </div>
        </div>

        {/* LAYER 3: Crossover Break-Even Horizon (T*) */}
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 space-y-3.5">
          <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
            <div className="flex items-center gap-2 text-cyan-400 font-bold text-sm">
              <TrendingUp className="w-4 h-4 text-cyan-400" />
              <span>Layer 3: Crossover Break-Even Horizon (T*)</span>
            </div>
            <span className="text-[10px] font-mono bg-cyan-950 text-cyan-300 px-2 py-0.5 rounded border border-cyan-800">
              Inflation Shield
            </span>
          </div>

          <div className="bg-slate-900 border border-slate-800 p-3.5 rounded-xl text-center space-y-1 font-mono">
            <span className="text-[10px] text-slate-400 font-sans block uppercase font-bold">Break-Even Holding Horizon</span>
            <div className="text-2xl font-extrabold text-cyan-300">
              Year {inst.crossoverBreakEvenYear} <span className="text-xs text-slate-400 font-normal">({new Date().getFullYear() + inst.crossoverBreakEvenYear})</span>
            </div>
            <span className="text-[10px] text-slate-400 font-sans block">
              Point where cumulative buying costs become cheaper than rising rent
            </span>
          </div>

          {/* Simple Explanation Callout */}
          <div className="bg-slate-900/90 border border-indigo-900/60 p-3 rounded-lg space-y-1 text-xs">
            <div className="flex items-center gap-1.5 text-indigo-300 font-bold text-[11px]">
              <Info className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
              <span>Explanation:</span>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed font-sans">
              Rent gets more expensive every year as landlords raise prices. Your mortgage principal & interest are locked in forever. In <strong className="text-cyan-300">Year {inst.crossoverBreakEvenYear}</strong>, the seesaw tips — after Year {inst.crossoverBreakEvenYear}, owning is cheaper every month for the rest of your life!
            </p>
          </div>
        </div>

        {/* LAYER 4 & 5: Terminal Net Worth NPV & Monte Carlo Risk Engine */}
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 space-y-3.5">
          <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
            <div className="flex items-center gap-2 text-purple-400 font-bold text-sm">
              <Dices className="w-4 h-4 text-purple-400" />
              <span>Layer 4 & 5: NPV Terminal Wealth & Monte Carlo</span>
            </div>
            <span className="text-[10px] font-mono bg-purple-950 text-purple-300 px-2 py-0.5 rounded border border-purple-800">
              1,000 Stochastic Sims
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2.5 font-mono text-center text-xs">
            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">10-Yr Buy Net Worth (Post-6% Fee)</span>
              <span className="font-extrabold text-emerald-400 text-base">{fmt(inst.terminalNetWorthBuy10Yr)}</span>
            </div>

            <div className="bg-slate-900 border border-slate-800 p-2.5 rounded-lg">
              <span className="text-[10px] text-slate-400 font-sans block">10-Yr Rent Net Worth (Post-Tax)</span>
              <span className="font-extrabold text-cyan-300 text-base">{fmt(inst.terminalNetWorthRent10Yr)}</span>
            </div>
          </div>

          {/* Simple Explanation Callout */}
          <div className="bg-slate-900/90 border border-indigo-900/60 p-3 rounded-lg space-y-1 text-xs">
            <div className="flex items-center gap-1.5 text-indigo-300 font-bold text-[11px]">
              <Info className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
              <span>Explanation:</span>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed font-sans">
              Instead of assuming sunny financial weather, we simulated 1,000 financial weather forecasts (repair shocks, stock market swings). Result: {inst.monteCarloConfidenceScore >= 50 ? (
                <>Buying outperforms renting in <strong className="text-emerald-300">{inst.monteCarloConfidenceScore}% of simulated forecasts</strong> over 10 years!</>
              ) : (
                <>Renting & investing surplus cash outperforms buying in <strong className="text-cyan-300">{100 - inst.monteCarloConfidenceScore}% of simulated forecasts</strong> over 10 years!</>
              )}
            </p>
          </div>
        </div>

      </div>

    </div>
  );
};
