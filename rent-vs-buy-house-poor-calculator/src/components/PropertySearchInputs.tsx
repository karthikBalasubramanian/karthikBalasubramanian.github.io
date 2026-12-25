import React from 'react';
import type { BigPurchasePreset, PropertyType, UserHousingInputs } from '../types';
import { lookupZipCode } from '../data/zipDatabase';
import { PROPERTY_TYPE_PROFILES, getPropertyTypeProfile } from '../utils/calculator';
import { fmtCurrency as fmt } from '../utils/formatters';
import { MapPin, Home, Bed, Maximize, Percent, DollarSign, Key, Calendar, Wrench, Building, MapPinned, Sliders, Car, Hammer, Compass, TrendingDown } from 'lucide-react';

interface PropertySearchInputsProps {
  inputs: UserHousingInputs;
  onChange: (updated: Partial<UserHousingInputs>) => void;
}

const BIG_PURCHASE_PRESETS: {
  id: BigPurchasePreset;
  label: string;
  icon: typeof Car;
  defaults: Partial<UserHousingInputs>;
}[] = [
  {
    id: 'vehicle',
    label: 'Vehicle / EV',
    icon: Car,
    defaults: {
      bigPurchasePreset: 'vehicle',
      bigPurchaseName: 'Family SUV / EV',
      bigPurchasePrice: 55000,
      bigPurchaseFinancing: 'loan',
      bigPurchaseDownPaymentPercent: 20,
      bigPurchaseInterestRate: 6.5,
      bigPurchaseLoanTermYears: 5,
      bigPurchaseMonthlyUpkeep: 250,
      bigPurchaseMonthlyIncomeOffset: 0,
      bigPurchaseAnnualDepreciationPercent: 12,
    },
  },
  {
    id: 'renovation',
    label: 'Home Remodel / Yard / ADU',
    icon: Hammer,
    defaults: {
      bigPurchasePreset: 'renovation',
      bigPurchaseName: 'Backyard / Kitchen Remodel',
      bigPurchasePrice: 90000,
      bigPurchaseFinancing: 'loan',
      bigPurchaseDownPaymentPercent: 25,
      bigPurchaseInterestRate: 7.5,
      bigPurchaseLoanTermYears: 10,
      bigPurchaseMonthlyUpkeep: 100,
      bigPurchaseMonthlyIncomeOffset: 0,
      bigPurchaseAnnualDepreciationPercent: -2,
    },
  },
  {
    id: 'second_home',
    label: 'Second / Vacation Home',
    icon: Compass,
    defaults: {
      bigPurchasePreset: 'second_home',
      bigPurchaseName: 'Weekend / Vacation Home',
      bigPurchasePrice: 450000,
      bigPurchaseFinancing: 'loan',
      bigPurchaseDownPaymentPercent: 20,
      bigPurchaseInterestRate: 7.0,
      bigPurchaseLoanTermYears: 30,
      bigPurchaseMonthlyUpkeep: 950,
      bigPurchaseMonthlyIncomeOffset: 800,
      bigPurchaseAnnualDepreciationPercent: -3.5,
    },
  },
  {
    id: 'custom',
    label: 'Custom Big Goal',
    icon: Sliders,
    defaults: {
      bigPurchasePreset: 'custom',
      bigPurchaseName: 'Custom Major Purchase',
      bigPurchasePrice: 40000,
      bigPurchaseFinancing: 'cash',
      bigPurchaseDownPaymentPercent: 100,
      bigPurchaseInterestRate: 6.5,
      bigPurchaseLoanTermYears: 5,
      bigPurchaseMonthlyUpkeep: 150,
      bigPurchaseMonthlyIncomeOffset: 0,
      bigPurchaseAnnualDepreciationPercent: 5,
    },
  },
];

export const PropertySearchInputs: React.FC<PropertySearchInputsProps> = ({
  inputs,
  onChange,
}) => {
  const mode = inputs.assetType || 'primary_home';
  const zipData = lookupZipCode(inputs.zipCode, inputs.state);
  const rvZipData = lookupZipCode(inputs.rentvestZipCode || '78704', inputs.state);

  const handleZipChange = (zipStr: string) => {
    const clean = zipStr.trim();
    const lookedUp = lookupZipCode(clean, inputs.state);
    onChange({
      zipCode: clean,
      cityName: lookedUp.city,
      propertyTaxRate: lookedUp.propertyTaxRate,
    });
  };

  const handleRentvestZipChange = (zipStr: string) => {
    const clean = zipStr.trim();
    const lookedUp = lookupZipCode(clean, inputs.state);
    onChange({
      rentvestZipCode: clean,
      rentvestCityName: lookedUp.city,
      rentvestPropertyTaxRate: lookedUp.propertyTaxRate,
    });
  };

  const renderMarketPulse = (z: ReturnType<typeof lookupZipCode>) => {
    if (!z.isRedfinData || (z.priceYoyPercent === undefined && z.medianDaysOnMarket === undefined && z.monthsOfSupply === undefined)) {
      return null;
    }
    const marketTone =
      z.monthsOfSupply !== undefined
        ? z.monthsOfSupply < 3
          ? { label: "Seller's Market", color: 'text-rose-300 bg-rose-950/70 border-rose-800/60' }
          : z.monthsOfSupply <= 6
          ? { label: 'Balanced Market', color: 'text-amber-300 bg-amber-950/70 border-amber-800/60' }
          : { label: "Buyer's Market", color: 'text-emerald-300 bg-emerald-950/70 border-emerald-800/60' }
        : null;

    return (
      <div className="bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 flex items-center justify-between flex-wrap gap-3 text-[11px]">
        <div className="flex items-center gap-2">
          <span className="font-bold text-slate-200">
            Redfin Market Pulse ({z.city}, {z.state} • {z.zip})
          </span>
          {z.marketDate && (
            <span className="text-[10px] font-mono text-slate-400">as of {z.marketDate}</span>
          )}
          {marketTone && (
            <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${marketTone.color}`}>
              {marketTone.label}
            </span>
          )}
        </div>
        <div className="flex items-center gap-4 font-mono flex-wrap">
          {z.priceYoyPercent !== undefined && (
            <span className={z.priceYoyPercent >= 0 ? 'text-emerald-300' : 'text-rose-300'}>
              Price YoY: <strong>{z.priceYoyPercent >= 0 ? `+${z.priceYoyPercent}%` : `${z.priceYoyPercent}%`}</strong>
            </span>
          )}
          {z.medianDaysOnMarket !== undefined && (
            <span className="text-cyan-300">
              DOM: <strong>{z.medianDaysOnMarket}d</strong>
            </span>
          )}
          {z.saleToListRatio !== undefined && (
            <span className="text-amber-300">
              Sale/List: <strong>{z.saleToListRatio}%</strong>
            </span>
          )}
          {z.monthsOfSupply !== undefined && (
            <span className="text-purple-300">
              Supply: <strong>{z.monthsOfSupply} mos</strong>
            </span>
          )}
        </div>
      </div>
    );
  };

  if (mode === 'rentvest') {
    const downAmt = Math.round((inputs.rentvestPropertyPrice || 0) * ((inputs.rentvestDownPaymentPercent ?? 20) / 100));
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl text-slate-100 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-indigo-500/10 text-indigo-400 border border-indigo-500/20">
              <MapPinned className="w-6 h-6" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white flex items-center gap-2">
                <span>Rentvesting Setup: Local Rent + Out-of-Area Property</span>
                <span className="text-[10px] font-mono bg-indigo-950 text-indigo-300 border border-indigo-800 px-2 py-0.5 rounded">
                  Keep Renting Locally
                </span>
              </h3>
              <p className="text-xs text-slate-400">
                Your local city rent stays in your monthly budget while your out-of-area property's rent offsets its mortgage and expenses.
              </p>
            </div>
          </div>
        </div>

        {/* Row 1: Local Rent + Out-of-Area ZIP + Price + Down Payment */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
          <div className="bg-slate-950 border border-amber-800/50 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-amber-300 flex items-center gap-1">
              <Key className="w-3.5 h-3.5 text-amber-400" /> Local City Rent (Stays in Budget)
            </label>
            <div className="flex items-center gap-1 font-mono text-base font-bold text-amber-300">
              <span>$</span>
              <input
                type="number"
                value={inputs.currentRent}
                onChange={(e) => onChange({ currentRent: Math.max(0, parseFloat(e.target.value) || 0) })}
                className="bg-transparent text-amber-300 focus:outline-none w-full font-mono"
              />
              <span className="text-xs text-slate-400 font-normal">/mo</span>
            </div>
            <span className="text-[10px] text-slate-400 block">Rent you continue paying where you live</span>
          </div>

          <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
              <MapPin className="w-3.5 h-3.5 text-rose-400" /> Out-of-Area Target ZIP
            </label>
            <input
              type="text"
              value={inputs.rentvestZipCode}
              onChange={(e) => handleRentvestZipChange(e.target.value)}
              className="bg-slate-900 border border-slate-800 rounded px-2 py-1 text-rose-300 focus:outline-none w-full font-mono uppercase text-base font-bold"
              placeholder="78704"
            />
            <span className="text-[10px] text-slate-300 block font-semibold">
              📍 {rvZipData.city}, {rvZipData.state} ({rvZipData.propertyTaxRate}% Tax)
            </span>
          </div>

          <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
              <DollarSign className="w-3.5 h-3.5 text-emerald-400" /> Out-of-Area Property Price
            </label>
            <div className="flex items-center gap-1 font-mono text-base font-bold text-emerald-300">
              <span>$</span>
              <input
                type="number"
                value={inputs.rentvestPropertyPrice}
                onChange={(e) => onChange({ rentvestPropertyPrice: Math.max(0, parseFloat(e.target.value) || 0) })}
                className="bg-transparent text-emerald-300 focus:outline-none w-full font-mono"
              />
            </div>
            <div className="text-[10px] text-slate-400 font-mono flex items-center justify-between gap-1 flex-wrap">
              <span>{fmt(inputs.rentvestPropertyPrice)}</span>
              {rvZipData.medianPrice && rvZipData.medianPrice > 0 && inputs.rentvestPropertyPrice !== rvZipData.medianPrice && (
                <button
                  type="button"
                  onClick={() => onChange({ rentvestPropertyPrice: rvZipData.medianPrice! })}
                  className="text-[10px] text-emerald-400 hover:text-emerald-300 font-sans underline cursor-pointer"
                >
                  Use Redfin Median (${rvZipData.medianPrice.toLocaleString()})
                </button>
              )}
            </div>
          </div>

          <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
              <Percent className="w-3.5 h-3.5 text-purple-400" /> Down Payment (%)
            </label>
            <div className="flex items-center gap-1 font-mono text-base font-bold text-purple-300">
              <input
                type="number"
                value={inputs.rentvestDownPaymentPercent}
                onChange={(e) => onChange({ rentvestDownPaymentPercent: Math.min(100, Math.max(0, parseFloat(e.target.value) || 0)) })}
                className="bg-transparent text-purple-300 focus:outline-none w-16 font-mono"
              />
              <span className="text-xs font-normal text-slate-400">%</span>
              <span className="text-xs text-slate-400 font-mono ml-auto">(${downAmt.toLocaleString()})</span>
            </div>
            <span className="text-[10px] text-slate-400 block">
              Investment loans typically require 20–25% down
            </span>
          </div>
        </div>

        {/* Row 2: Rental Income, Mgmt, Vacancy, Interest Rate */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
          <div className="bg-emerald-950/30 border border-emerald-700/50 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-emerald-300 flex items-center gap-1">
              <DollarSign className="w-3.5 h-3.5 text-emerald-400" /> Expected Monthly Rent Income
            </label>
            <div className="flex items-center gap-1 font-mono text-base font-bold text-emerald-300">
              <span>$</span>
              <input
                type="number"
                value={inputs.rentvestExpectedMonthlyRent}
                onChange={(e) => onChange({ rentvestExpectedMonthlyRent: Math.max(0, parseFloat(e.target.value) || 0) })}
                className="bg-transparent text-emerald-300 focus:outline-none w-full font-mono"
              />
              <span className="text-xs text-slate-400 font-normal">/mo</span>
            </div>
            <span className="text-[10px] text-slate-400 block">Gross monthly rent paid by tenant</span>
          </div>

          <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-slate-400">Property Management (%)</label>
            <div className="flex items-center gap-1 font-mono text-base font-bold text-cyan-300">
              <input
                type="number"
                step={1}
                value={inputs.rentvestPropertyMgmtPercent}
                onChange={(e) => onChange({ rentvestPropertyMgmtPercent: Math.min(30, Math.max(0, parseFloat(e.target.value) || 0)) })}
                className="bg-transparent text-cyan-300 focus:outline-none w-full font-mono"
              />
              <span className="text-xs text-slate-400 font-normal">%</span>
            </div>
            <span className="text-[10px] text-slate-400 block">Typical remote PM fee: 8–10% (0% self-managed)</span>
          </div>

          <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-slate-400">Vacancy Allowance (%)</label>
            <div className="flex items-center gap-1 font-mono text-base font-bold text-amber-300">
              <input
                type="number"
                step={1}
                value={inputs.rentvestVacancyPercent}
                onChange={(e) => onChange({ rentvestVacancyPercent: Math.min(50, Math.max(0, parseFloat(e.target.value) || 0)) })}
                className="bg-transparent text-amber-300 focus:outline-none w-full font-mono"
              />
              <span className="text-xs text-slate-400 font-normal">%</span>
            </div>
            <span className="text-[10px] text-slate-400 block">~5–8% (~3–4 weeks vacant/yr)</span>
          </div>

          <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-slate-400">Investment Mortgage Rate (%)</label>
            <div className="flex items-center gap-1 font-mono text-base font-bold text-amber-300">
              <input
                type="number"
                step={0.1}
                value={inputs.rentvestInterestRate}
                onChange={(e) => onChange({ rentvestInterestRate: Math.max(0, parseFloat(e.target.value) || 0) })}
                className="bg-transparent text-amber-300 focus:outline-none w-full font-mono"
              />
              <span className="text-xs text-slate-400 font-normal">%</span>
            </div>
            <span className="text-[10px] text-slate-400 block">Typically +0.5% above primary mortgage</span>
          </div>
        </div>

        {/* Row 3: Tax, Insurance, HOA, Maintenance */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs bg-slate-950 border border-slate-800/80 p-4 rounded-xl">
          <div className="space-y-1">
            <span className="text-slate-300 font-semibold block">Property Tax Rate (%)</span>
            <input
              type="number"
              step={0.05}
              value={inputs.rentvestPropertyTaxRate}
              onChange={(e) => onChange({ rentvestPropertyTaxRate: Math.max(0, parseFloat(e.target.value) || 0) })}
              className="bg-slate-900 border border-slate-800 rounded px-2 py-1 text-rose-300 font-mono font-bold w-full"
            />
          </div>
          <div className="space-y-1">
            <span className="text-slate-300 font-semibold block">Landlord Insurance ($/yr)</span>
            <input
              type="number"
              value={inputs.rentvestInsuranceAnnual}
              onChange={(e) => onChange({ rentvestInsuranceAnnual: Math.max(0, parseFloat(e.target.value) || 0) })}
              className="bg-slate-900 border border-slate-800 rounded px-2 py-1 text-cyan-300 font-mono font-bold w-full"
            />
          </div>
          <div className="space-y-1">
            <span className="text-slate-300 font-semibold block">HOA Fee ($/mo)</span>
            <input
              type="number"
              value={inputs.rentvestHoaMonthly}
              onChange={(e) => onChange({ rentvestHoaMonthly: Math.max(0, parseFloat(e.target.value) || 0) })}
              className="bg-slate-900 border border-slate-800 rounded px-2 py-1 text-purple-300 font-mono font-bold w-full"
            />
          </div>
          <div className="space-y-1">
            <span className="text-slate-300 font-semibold block">Maintenance Reserve (%/yr)</span>
            <input
              type="number"
              step={0.25}
              value={inputs.rentvestMaintenancePercentAnnual}
              onChange={(e) => onChange({ rentvestMaintenancePercentAnnual: Math.max(0, parseFloat(e.target.value) || 0) })}
              className="bg-slate-900 border border-slate-800 rounded px-2 py-1 text-teal-300 font-mono font-bold w-full"
            />
          </div>
        </div>

        {renderMarketPulse(rvZipData)}
      </div>
    );
  }

  if (mode === 'big_purchase') {
    const isCash = inputs.bigPurchaseFinancing === 'cash';
    const downAmt = isCash
      ? inputs.bigPurchasePrice
      : Math.round((inputs.bigPurchasePrice || 0) * ((inputs.bigPurchaseDownPaymentPercent ?? 20) / 100));

    return (
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl text-slate-100 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
              <Sliders className="w-6 h-6" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white flex items-center gap-2">
                <span>Big Purchase Stress-Test Configurator</span>
                <span className="text-[10px] font-mono bg-emerald-950 text-emerald-300 border border-emerald-800 px-2 py-0.5 rounded">
                  Stacked on Current Housing
                </span>
              </h3>
              <p className="text-xs text-slate-400">
                Your current rent or mortgage stays in your monthly budget. Test whether this major purchase fits comfortably.
              </p>
            </div>
          </div>

          {/* Quick Presets */}
          <div className="flex items-center gap-1.5 flex-wrap">
            {BIG_PURCHASE_PRESETS.map((preset) => {
              const Icon = preset.icon;
              const active = inputs.bigPurchasePreset === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => onChange(preset.defaults)}
                  className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[11px] font-bold border transition-all ${
                    active
                      ? 'bg-emerald-600 text-white border-emerald-400 shadow'
                      : 'bg-slate-950 text-slate-300 border-slate-800 hover:bg-slate-800'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{preset.label}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Row 1: Current Housing Baseline, Purchase Name, Total Price, Financing Toggle */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
          <div className="bg-slate-950 border border-amber-800/50 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-amber-300 flex items-center gap-1">
              <Key className="w-3.5 h-3.5 text-amber-400" /> Current Housing (Rent or Mortgage)
            </label>
            <div className="flex items-center gap-1 font-mono text-base font-bold text-amber-300">
              <span>$</span>
              <input
                type="number"
                value={inputs.currentRent}
                onChange={(e) => onChange({ currentRent: Math.max(0, parseFloat(e.target.value) || 0) })}
                className="bg-transparent text-amber-300 focus:outline-none w-full font-mono"
              />
              <span className="text-xs text-slate-400 font-normal">/mo</span>
            </div>
            <span className="text-[10px] text-slate-400 block">Stays in your monthly budget</span>
          </div>

          <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-slate-400">Purchase Name</label>
            <input
              type="text"
              value={inputs.bigPurchaseName}
              onChange={(e) => onChange({ bigPurchaseName: e.target.value })}
              className="bg-slate-900 border border-slate-800 rounded px-2.5 py-1.5 text-white focus:outline-none w-full font-semibold text-sm"
              placeholder="e.g. Family EV, Backyard ADU"
            />
            <span className="text-[10px] text-slate-400 block">What you are stress-testing</span>
          </div>

          <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
              <DollarSign className="w-3.5 h-3.5 text-emerald-400" /> Total Purchase Price
            </label>
            <div className="flex items-center gap-1 font-mono text-base font-bold text-emerald-300">
              <span>$</span>
              <input
                type="number"
                value={inputs.bigPurchasePrice}
                onChange={(e) => onChange({ bigPurchasePrice: Math.max(0, parseFloat(e.target.value) || 0) })}
                className="bg-transparent text-emerald-300 focus:outline-none w-full font-mono"
              />
            </div>
            <span className="text-[10px] text-slate-400 block">Out-the-door / all-in cost</span>
          </div>

          <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
            <label className="block text-[10px] uppercase font-bold text-slate-400">Financing Method</label>
            <div className="flex items-center gap-1 bg-slate-900 p-1 rounded-lg border border-slate-800">
              <button
                type="button"
                onClick={() => onChange({ bigPurchaseFinancing: 'loan' })}
                className={`flex-1 py-1.5 rounded text-xs font-bold transition-all ${
                  !isCash ? 'bg-indigo-600 text-white shadow' : 'text-slate-400 hover:text-white'
                }`}
              >
                Financed (Loan)
              </button>
              <button
                type="button"
                onClick={() => onChange({ bigPurchaseFinancing: 'cash' })}
                className={`flex-1 py-1.5 rounded text-xs font-bold transition-all ${
                  isCash ? 'bg-emerald-600 text-white shadow' : 'text-slate-400 hover:text-white'
                }`}
              >
                All Cash
              </button>
            </div>
            <span className="text-[10px] text-slate-400 block">
              Upfront cash needed: <strong className="text-slate-200 font-mono">${downAmt.toLocaleString()}</strong>
            </span>
          </div>
        </div>

        {/* Row 2: Loan Details (if financed) + Monthly Upkeep + Offset + Depreciation */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
          {!isCash && (
            <>
              <div className="bg-slate-950 border border-slate-800 p-3 rounded-xl space-y-1">
                <label className="block text-[10px] uppercase font-bold text-slate-400">Down Payment (%)</label>
                <div className="flex items-center gap-1 font-mono text-purple-300 font-bold text-base">
                  <input
                    type="number"
                    value={inputs.bigPurchaseDownPaymentPercent}
                    onChange={(e) => onChange({ bigPurchaseDownPaymentPercent: Math.min(100, Math.max(0, parseFloat(e.target.value) || 0)) })}
                    className="bg-transparent text-purple-300 focus:outline-none w-16 font-mono"
                  />
                  <span className="text-xs text-slate-400 font-normal">%</span>
                  <span className="text-xs text-slate-400 font-mono ml-auto">(${downAmt.toLocaleString()})</span>
                </div>
              </div>

              <div className="bg-slate-950 border border-slate-800 p-3 rounded-xl space-y-1">
                <label className="block text-[10px] uppercase font-bold text-slate-400">Loan APR (%) &amp; Term (Yrs)</label>
                <div className="flex items-center gap-2 font-mono font-bold text-amber-300">
                  <input
                    type="number"
                    step={0.1}
                    value={inputs.bigPurchaseInterestRate}
                    onChange={(e) => onChange({ bigPurchaseInterestRate: Math.max(0, parseFloat(e.target.value) || 0) })}
                    className="bg-slate-900 border border-slate-800 rounded px-2 py-1 text-amber-300 w-20 font-mono"
                  />
                  <span className="text-slate-400 text-xs">%</span>
                  <input
                    type="number"
                    min={1}
                    max={30}
                    value={inputs.bigPurchaseLoanTermYears}
                    onChange={(e) => onChange({ bigPurchaseLoanTermYears: Math.max(1, parseInt(e.target.value) || 5) })}
                    className="bg-slate-900 border border-slate-800 rounded px-2 py-1 text-cyan-300 w-16 font-mono ml-auto"
                  />
                  <span className="text-slate-400 text-xs">yrs</span>
                </div>
              </div>
            </>
          )}

          <div className="bg-slate-950 border border-slate-800 p-3 rounded-xl space-y-1">
            <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
              <Wrench className="w-3.5 h-3.5 text-teal-400" /> Monthly Upkeep / Carrying Cost
            </label>
            <div className="flex items-center gap-1 font-mono text-teal-300 font-bold text-base">
              <span>$</span>
              <input
                type="number"
                value={inputs.bigPurchaseMonthlyUpkeep}
                onChange={(e) => onChange({ bigPurchaseMonthlyUpkeep: Math.max(0, parseFloat(e.target.value) || 0) })}
                className="bg-transparent text-teal-300 focus:outline-none w-full font-mono"
              />
              <span className="text-xs text-slate-400 font-normal">/mo</span>
            </div>
            <span className="text-[10px] text-slate-400 block">Insurance delta, maintenance, tax, utilities</span>
          </div>

          <div className="bg-slate-950 border border-slate-800 p-3 rounded-xl space-y-1">
            <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
              <TrendingDown className="w-3.5 h-3.5 text-rose-400" /> Annual Depreciation (+% / -% Apprec)
            </label>
            <div className="flex items-center gap-1 font-mono text-rose-300 font-bold text-base">
              <input
                type="number"
                step={0.5}
                value={inputs.bigPurchaseAnnualDepreciationPercent}
                onChange={(e) => onChange({ bigPurchaseAnnualDepreciationPercent: parseFloat(e.target.value) || 0 })}
                className="bg-transparent text-rose-300 focus:outline-none w-full font-mono"
              />
              <span className="text-xs text-slate-400 font-normal">%/yr</span>
            </div>
            <span className="text-[10px] text-slate-400 block">
              {inputs.bigPurchaseAnnualDepreciationPercent >= 0 ? 'Asset loses value each year (e.g. +12% car)' : 'Asset appreciates (e.g. -3% real estate/ADU)'}
            </span>
          </div>

          {isCash && (
            <div className="bg-slate-950 border border-slate-800 p-3 rounded-xl space-y-1 sm:col-span-2">
              <label className="block text-[10px] uppercase font-bold text-slate-400">Optional Monthly Income / Savings Offset</label>
              <div className="flex items-center gap-1 font-mono text-emerald-300 font-bold text-base">
                <span>$</span>
                <input
                  type="number"
                  value={inputs.bigPurchaseMonthlyIncomeOffset}
                  onChange={(e) => onChange({ bigPurchaseMonthlyIncomeOffset: Math.max(0, parseFloat(e.target.value) || 0) })}
                  className="bg-transparent text-emerald-300 focus:outline-none w-full font-mono"
                />
                <span className="text-xs text-slate-400 font-normal">/mo</span>
              </div>
              <span className="text-[10px] text-slate-400 block">E.g. ADU rental income, fuel savings from EV, or weekend rental offset</span>
            </div>
          )}
        </div>
      </div>
    );
  }

  const activePropertyProfile = getPropertyTypeProfile(inputs.propertyType);
  const typeAdjustedZipMedian =
    zipData.medianPrice && zipData.medianPrice > 0
      ? Math.round(zipData.medianPrice * activePropertyProfile.priceMultiplier)
      : 0;

  const handlePropertyTypeChange = (nextType: PropertyType) => {
    const nextProfile = PROPERTY_TYPE_PROFILES[nextType];
    const defaultSqFts = Object.values(PROPERTY_TYPE_PROFILES).map((p) => p.defaultMinSqFt);
    const shouldUpdateSqFt = defaultSqFts.includes(inputs.minSqFt);
    onChange({
      propertyType: nextType,
      hasHoa: nextProfile.defaultHasHoa,
      hoaMonthly: nextProfile.defaultHoaMonthly,
      maintenancePercentAnnual: nextProfile.defaultMaintenancePct,
      ...(shouldUpdateSqFt ? { minSqFt: nextProfile.defaultMinSqFt } : {}),
    });
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl text-slate-100 space-y-6">
      
      {/* Section Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-rose-500/10 text-rose-400 border border-rose-500/20">
            <Home className="w-6 h-6" />
          </div>
          <div>
            <h3 className="text-base font-bold text-white flex items-center gap-2">
              <span>Housing, Mortgage & PITI Customization</span>
              <span className="text-[10px] font-mono bg-slate-800 text-slate-300 px-2 py-0.5 rounded">
                User Adjustable PITI Components
              </span>
            </h3>
            <p className="text-xs text-slate-400">
              Pick your preferred home type and customize loan term, HOA fees, property taxes, insurance &amp; maintenance.
            </p>
          </div>
        </div>
      </div>

      {/* Preferred House Type Selector */}
      <div className="bg-slate-950 border border-slate-800 rounded-xl p-3.5 space-y-2.5">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <span className="text-[11px] uppercase font-bold text-slate-300 flex items-center gap-1.5">
            <Building className="w-3.5 h-3.5 text-rose-400" /> Preferred Home Type
          </span>
          <span className="text-[10px] text-slate-400">
            Adjusts typical HOA, maintenance, area recommendations &amp; Redfin MLS filter
          </span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {(Object.values(PROPERTY_TYPE_PROFILES)).map((profile) => {
            const active = activePropertyProfile.id === profile.id;
            return (
              <button
                key={profile.id}
                type="button"
                onClick={() => handlePropertyTypeChange(profile.id)}
                className={`px-3 py-2 rounded-xl border text-left transition-all ${
                  active
                    ? 'bg-rose-600/20 border-rose-400 text-white shadow'
                    : 'bg-slate-900 border-slate-800 text-slate-300 hover:border-slate-700 hover:text-white'
                }`}
              >
                <div className="text-xs font-bold">{profile.label}</div>
                <div className="text-[10px] text-slate-400 mt-0.5">
                  {profile.defaultHasHoa ? `~$${profile.defaultHoaMonthly}/mo HOA` : 'No typical HOA'} • {profile.defaultMaintenancePct}% maint
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Primary Inputs Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
        
        {/* Current Rent */}
        <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
          <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
            <Key className="w-3.5 h-3.5 text-amber-400" /> Current Monthly Rent
          </label>
          <div className="flex items-center gap-1 font-mono text-base font-bold text-amber-300">
            <span>$</span>
            <input
              type="number"
              value={inputs.currentRent}
              onChange={(e) => onChange({ currentRent: Math.max(0, parseFloat(e.target.value) || 0) })}
              className="bg-transparent text-amber-300 focus:outline-none w-full font-mono"
              placeholder="3000"
            />
            <span className="text-xs text-slate-400 font-normal">/mo</span>
          </div>
          <span className="text-[10px] text-slate-400 block">Baseline rent cost to evaluate buying against</span>
        </div>

        {/* ZIP Code */}
        <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
          <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
            <MapPin className="w-3.5 h-3.5 text-rose-400" /> Target ZIP Code
          </label>
          <div className="flex items-center gap-2 font-mono text-base font-bold text-rose-300">
            <input
              type="text"
              value={inputs.zipCode}
              onChange={(e) => handleZipChange(e.target.value)}
              className="bg-slate-900 border border-slate-800 rounded px-2 py-1 text-rose-300 focus:outline-none w-full font-mono uppercase"
              placeholder="95113"
            />
          </div>
          <span className="text-[10px] text-slate-300 block font-semibold">
            📍 {zipData.city}, {zipData.state} ({zipData.propertyTaxRate}% Property Tax)
          </span>
        </div>

        {/* Target Home Purchase Price */}
        <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
          <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
            <DollarSign className="w-3.5 h-3.5 text-emerald-400" /> Target Home Price
          </label>
          <div className="flex items-center gap-1 font-mono text-base font-bold text-emerald-300">
            <span>$</span>
            <input
              type="number"
              value={inputs.targetHomePrice}
              onChange={(e) => onChange({ targetHomePrice: Math.max(0, parseFloat(e.target.value) || 0) })}
              className="bg-transparent text-emerald-300 focus:outline-none w-full font-mono"
              placeholder="850000"
            />
          </div>
          <div className="text-[10px] text-slate-400 font-mono flex items-center justify-between gap-1 flex-wrap">
            <span>{fmt(inputs.targetHomePrice)} listing price</span>
            {typeAdjustedZipMedian > 0 && inputs.targetHomePrice !== typeAdjustedZipMedian && (
              <button
                type="button"
                onClick={() => onChange({ targetHomePrice: typeAdjustedZipMedian })}
                className="text-[10px] text-emerald-400 hover:text-emerald-300 font-sans underline cursor-pointer"
                title={`Click to set target price to estimated ${activePropertyProfile.label} median for this ZIP`}
              >
                Use Est. {activePropertyProfile.shortLabel} (${typeAdjustedZipMedian.toLocaleString()})
              </button>
            )}
          </div>
        </div>

        {/* Down Payment % */}
        <div className="bg-slate-950 border border-slate-800 p-3.5 rounded-xl space-y-1.5">
          <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
            <Percent className="w-3.5 h-3.5 text-purple-400" /> Down Payment (%)
          </label>
          <div className="flex items-center gap-1 font-mono text-base font-bold text-purple-300">
            <input
              type="number"
              value={inputs.downPaymentPercent}
              onChange={(e) => onChange({ downPaymentPercent: Math.min(100, Math.max(0, parseFloat(e.target.value) || 0)) })}
              className="bg-transparent text-purple-300 focus:outline-none w-16 font-mono"
              placeholder="20"
            />
            <span className="text-xs font-normal text-slate-400">%</span>
            <span className="text-xs text-slate-400 font-mono ml-auto">
              (${Math.round(inputs.targetHomePrice * (inputs.downPaymentPercent / 100)).toLocaleString()})
            </span>
          </div>
          <span className="text-[10px] text-slate-400 block">
            {inputs.downPaymentPercent < 20 ? '⚠️ PMI applicable (<20%)' : '✓ No PMI required'}
          </span>
        </div>

      </div>

      {/* House Specs & Loan Term Customization */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs pt-2">
        
        {/* Loan Term Length Selector (15 vs 20 vs 30 Yrs) */}
        <div className="bg-slate-950 border border-slate-800 p-3 rounded-xl space-y-1">
          <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
            <Calendar className="w-3.5 h-3.5 text-amber-400" /> Loan Term Length
          </label>
          <div className="flex items-center gap-1 bg-slate-900 p-1 rounded-lg border border-slate-800">
            {[15, 20, 30].map((term) => (
              <button
                key={term}
                onClick={() => onChange({
                  loanTermYears: term,
                  interestRate: term === 15 ? 5.75 : term === 20 ? 6.15 : 6.5
                })}
                className={`flex-1 py-1 rounded text-xs font-mono font-bold transition-all ${
                  inputs.loanTermYears === term
                    ? 'bg-amber-500 text-slate-950 shadow'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {term} Yrs
              </button>
            ))}
          </div>
          <span className="text-[10px] text-slate-400 block">
            {inputs.loanTermYears === 15 ? '15-Yr Fixed (Faster payoff, lower rate)' : '30-Yr Fixed (Lower monthly payment)'}
          </span>
        </div>

        {/* Mortgage Interest Rate */}
        <div className="bg-slate-950 border border-slate-800 p-3 rounded-xl space-y-1">
          <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
            <Percent className="w-3.5 h-3.5 text-amber-400" /> Interest Rate (%)
          </label>
          <div className="flex items-center gap-1 font-mono text-amber-300 font-bold text-base">
            <input
              type="number"
              step={0.1}
              value={inputs.interestRate}
              onChange={(e) => onChange({ interestRate: Math.max(0, parseFloat(e.target.value) || 0) })}
              className="bg-transparent text-amber-300 focus:outline-none w-full font-mono"
            />
            <span className="text-xs font-normal text-slate-400">%</span>
          </div>
          <span className="text-[10px] text-slate-400 block">Annual fixed rate</span>
        </div>

        {/* Beds & Baths */}
        <div className="bg-slate-950 border border-slate-800 p-3 rounded-xl space-y-1">
          <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
            <Bed className="w-3.5 h-3.5 text-indigo-400" /> Beds & Baths Specs
          </label>
          <div className="flex items-center gap-2">
            <select
              value={inputs.targetBeds}
              onChange={(e) => onChange({ targetBeds: parseInt(e.target.value) || 3 })}
              className="bg-slate-900 border border-slate-800 rounded font-mono font-bold text-indigo-300 text-xs px-2 py-1 focus:outline-none flex-1"
            >
              <option value={1}>1 Bed</option>
              <option value={2}>2 Beds</option>
              <option value={3}>3 Beds</option>
              <option value={4}>4 Beds</option>
              <option value={5}>5+ Beds</option>
            </select>
            <select
              value={inputs.targetBaths}
              onChange={(e) => onChange({ targetBaths: parseInt(e.target.value) || 2 })}
              className="bg-slate-900 border border-slate-800 rounded font-mono font-bold text-cyan-300 text-xs px-2 py-1 focus:outline-none flex-1"
            >
              <option value={1}>1 Bath</option>
              <option value={2}>2 Baths</option>
              <option value={3}>3 Baths</option>
              <option value={4}>4+ Baths</option>
            </select>
          </div>
          <span className="text-[10px] text-slate-400 block">Target room count</span>
        </div>

        {/* Min SqFt */}
        <div className="bg-slate-950 border border-slate-800 p-3 rounded-xl space-y-1">
          <label className="block text-[10px] uppercase font-bold text-slate-400 flex items-center gap-1">
            <Maximize className="w-3.5 h-3.5 text-teal-400" /> Target Home Size
          </label>
          <div className="flex items-center gap-1 font-mono text-teal-300 font-bold text-base">
            <input
              type="number"
              value={inputs.minSqFt}
              onChange={(e) => onChange({ minSqFt: Math.max(0, parseInt(e.target.value) || 0) })}
              className="bg-transparent text-teal-300 focus:outline-none w-full font-mono"
            />
            <span className="text-xs font-normal text-slate-400">sqft</span>
          </div>
          <span className="text-[10px] text-slate-400 block">Minimum square footage</span>
        </div>

      </div>

      {/* PITI Fine-Tuning Controls (HOA, Property Tax, Insurance & Maintenance Reserve) */}
      <div className="bg-slate-950 border border-slate-800/80 p-4 rounded-xl space-y-3">
        <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center gap-2">
          <Building className="w-4 h-4 text-purple-400" />
          <span>User-Adjustable PITI Components (HOA, Property Tax, Maintenance Reserve)</span>
        </h4>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
          
          {/* HOA Fee Customization */}
          <div className="bg-slate-900 border border-slate-800 p-3 rounded-xl space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-slate-300 font-semibold">HOA Monthly Fee</span>
              <button
                onClick={() => onChange({ hasHoa: !(inputs.hasHoa ?? true) })}
                className={`text-[10px] font-bold px-2 py-0.5 rounded transition-all ${
                  (inputs.hasHoa ?? true)
                    ? 'bg-purple-600 text-white'
                    : 'bg-slate-800 text-slate-400'
                }`}
              >
                {(inputs.hasHoa ?? true) ? 'HOA Active' : 'No HOA ($0)'}
              </button>
            </div>
            {(inputs.hasHoa ?? true) && (
              <div className="flex items-center gap-1 font-mono text-purple-300 font-bold text-sm">
                <span>$</span>
                <input
                  type="number"
                  value={inputs.hoaMonthly}
                  onChange={(e) => onChange({ hoaMonthly: Math.max(0, parseFloat(e.target.value) || 0) })}
                  className="bg-slate-950 border border-slate-800 rounded px-2 py-0.5 text-purple-300 focus:outline-none w-full font-mono"
                  placeholder="150"
                />
                <span className="text-xs text-slate-400 font-normal">/mo</span>
              </div>
            )}
          </div>

          {/* Maintenance Reserve Fund Customization */}
          <div className="bg-slate-900 border border-slate-800 p-3 rounded-xl space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-slate-300 font-semibold flex items-center gap-1">
                <Wrench className="w-3.5 h-3.5 text-teal-400" /> Maintenance Reserve
              </span>
              <button
                onClick={() => onChange({ includeMaintenanceInPiti: !(inputs.includeMaintenanceInPiti ?? true) })}
                className={`text-[10px] font-bold px-2 py-0.5 rounded transition-all ${
                  (inputs.includeMaintenanceInPiti ?? true)
                    ? 'bg-teal-600 text-white'
                    : 'bg-slate-800 text-slate-400'
                }`}
              >
                {(inputs.includeMaintenanceInPiti ?? true) ? 'Reserve Active' : 'Exempt ($0)'}
              </button>
            </div>
            {(inputs.includeMaintenanceInPiti ?? true) && (
              <div className="flex items-center gap-2">
                <select
                  value={inputs.maintenancePercentAnnual}
                  onChange={(e) => onChange({ maintenancePercentAnnual: parseFloat(e.target.value) || 1.0 })}
                  className="bg-slate-950 border border-slate-800 rounded text-teal-300 font-mono font-bold text-xs px-2 py-1 w-full focus:outline-none"
                >
                  <option value={0.5}>0.5% / yr (${Math.round((inputs.targetHomePrice * 0.005) / 12)}/mo)</option>
                  <option value={1.0}>1.0% / yr (${Math.round((inputs.targetHomePrice * 0.01) / 12)}/mo)</option>
                  <option value={1.5}>1.5% / yr (${Math.round((inputs.targetHomePrice * 0.015) / 12)}/mo)</option>
                  <option value={2.0}>2.0% / yr (${Math.round((inputs.targetHomePrice * 0.02) / 12)}/mo)</option>
                </select>
              </div>
            )}
            <span className="text-[9px] text-slate-400 block leading-tight">
              *Out-of-pocket repairs reserve fund (roof/HVAC). Not held in escrow!
            </span>
          </div>

          {/* Property Tax Rate */}
          <div className="bg-slate-900 border border-slate-800 p-3 rounded-xl space-y-1.5">
            <span className="text-slate-300 font-semibold block">Property Tax Rate (%)</span>
            <div className="flex items-center gap-1 font-mono text-rose-300 font-bold text-sm">
              <input
                type="number"
                step={0.05}
                value={inputs.propertyTaxRate}
                onChange={(e) => onChange({ propertyTaxRate: Math.max(0, parseFloat(e.target.value) || 0) })}
                className="bg-slate-950 border border-slate-800 rounded px-2 py-0.5 text-rose-300 focus:outline-none w-full font-mono"
              />
              <span className="text-xs font-normal text-slate-400">%</span>
            </div>
            <span className="text-[9px] text-slate-400 block">
              ${Math.round((inputs.targetHomePrice * (inputs.propertyTaxRate / 100)) / 12)}/mo (Managed by Escrow)
            </span>
          </div>

          {/* Home Insurance Annual */}
          <div className="bg-slate-900 border border-slate-800 p-3 rounded-xl space-y-1.5">
            <span className="text-slate-300 font-semibold block">Home Insurance ($/yr)</span>
            <div className="flex items-center gap-1 font-mono text-cyan-300 font-bold text-sm">
              <span>$</span>
              <input
                type="number"
                value={inputs.homeInsuranceAnnual}
                onChange={(e) => onChange({ homeInsuranceAnnual: Math.max(0, parseFloat(e.target.value) || 0) })}
                className="bg-slate-950 border border-slate-800 rounded px-2 py-0.5 text-cyan-300 focus:outline-none w-full font-mono"
              />
              <span className="text-xs font-normal text-slate-400">/yr</span>
            </div>
            <span className="text-[9px] text-slate-400 block">
              ${Math.round(inputs.homeInsuranceAnnual / 12)}/mo (Managed by Escrow)
            </span>
          </div>

        </div>
      </div>

      {renderMarketPulse(zipData)}

    </div>
  );
};
