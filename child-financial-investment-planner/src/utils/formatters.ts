import type { CSSProperties } from 'react';
import { AccountId } from '../types';

export function fmtCurrency(val: number): string {
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: 0,
  }).format(val);
}

export function fmtCompactCurrency(val: number): string {
  return val >= 1_000_000 ? `$${(val / 1_000_000).toFixed(1)}M` : `$${Math.round(val / 1000)}k`;
}

export const DARK_TOOLTIP_STYLE: CSSProperties = {
  backgroundColor: '#0f172a',
  borderColor: '#334155',
  borderRadius: '0.75rem',
  fontSize: '12px',
  color: '#f8fafc',
};

export const ACCOUNT_HEX_COLORS: Record<AccountId, string> = {
  '529_plan': '#4f46e5',
  trump_account: '#f59e0b',
  custodial_roth_ira: '#10b981',
  utma_ugma: '#0ea5e9',
  coverdell_esa: '#8b5cf6',
  taxable_brokerage: '#64748b',
};
