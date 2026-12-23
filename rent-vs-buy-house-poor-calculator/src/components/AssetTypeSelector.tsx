import React from 'react';
import type { AssetCategory, UserHousingInputs } from '../types';
import { Home, MapPinned, Sliders } from 'lucide-react';

interface AssetTypeSelectorProps {
  inputs: UserHousingInputs;
  onChange: (updated: Partial<UserHousingInputs>) => void;
}

const ASSET_TYPES: {
  id: AssetCategory;
  label: string;
  icon: typeof Home;
  description: string;
  badge: string;
  housingRule: string;
}[] = [
  {
    id: 'primary_home',
    label: 'Primary Home (Rent vs. Buy)',
    icon: Home,
    description: 'Buy where you live — new PITI replaces your current rent. Includes full Rent-vs-Buy & 5 Institutional Layers.',
    badge: 'Replaces Rent',
    housingRule: 'New PITI replaces current rent',
  },
  {
    id: 'rentvest',
    label: 'Rentvest (Buy Outside City)',
    icon: MapPinned,
    description: 'Keep renting in an unaffordable city while buying an affordable rental/investment property elsewhere.',
    badge: 'Local Rent + Out-of-Area Buy',
    housingRule: 'Local rent stays + net property carry',
  },
  {
    id: 'big_purchase',
    label: 'Big Purchase Stress-Test',
    icon: Sliders,
    description: 'Evaluate a Vehicle/EV, Home Renovation/ADU, 2nd Home, or Custom Goal on top of your current housing.',
    badge: 'Additive on Housing',
    housingRule: 'Current housing stays + purchase cost',
  },
];

export const AssetTypeSelector: React.FC<AssetTypeSelectorProps> = ({ inputs, onChange }) => {
  const currentAsset = inputs.assetType || 'primary_home';

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl text-slate-100 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div>
          <h3 className="text-sm sm:text-base font-extrabold text-white flex items-center gap-2">
            <span>Choose Your Step 2 Planning Mode</span>
            <span className="text-[10px] font-mono uppercase bg-indigo-950 text-indigo-300 border border-indigo-800 px-2 py-0.5 rounded-full">
              3 Real-World Paths
            </span>
          </h3>
          <p className="text-xs text-slate-400">
            Select whether this purchase replaces your current rent or stacks on top of your existing housing payment.
          </p>
        </div>
      </div>

      {/* 3 Grounded Mode Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
        {ASSET_TYPES.map((type) => {
          const Icon = type.icon;
          const isSelected = currentAsset === type.id;

          return (
            <button
              key={type.id}
              onClick={() => onChange({ assetType: type.id })}
              className={`p-4 rounded-xl border text-left transition-all flex flex-col justify-between space-y-3 ${
                isSelected
                  ? 'bg-gradient-to-br from-indigo-950/90 via-slate-900 to-slate-900 border-indigo-500 ring-2 ring-indigo-500/30 shadow-lg shadow-indigo-950'
                  : 'bg-slate-950 border-slate-800 hover:bg-slate-800/80 hover:border-slate-700 text-slate-300'
              }`}
            >
              <div className="flex items-center justify-between w-full gap-2">
                <div
                  className={`p-2 rounded-lg ${
                    isSelected ? 'bg-indigo-500/20 text-indigo-300 border border-indigo-500/30' : 'bg-slate-900 text-slate-400'
                  }`}
                >
                  <Icon className="w-5 h-5" />
                </div>
                <span
                  className={`text-[10px] font-mono font-bold px-2 py-0.5 rounded-full ${
                    isSelected ? 'bg-indigo-900 text-indigo-200 border border-indigo-700/60' : 'bg-slate-900 text-slate-400'
                  }`}
                >
                  {type.badge}
                </span>
              </div>

              <div className="space-y-1">
                <span className={`text-sm font-bold block ${isSelected ? 'text-white font-extrabold' : 'text-slate-200'}`}>
                  {type.label}
                </span>
                <p className="text-[11px] text-slate-400 leading-relaxed">
                  {type.description}
                </p>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
};
