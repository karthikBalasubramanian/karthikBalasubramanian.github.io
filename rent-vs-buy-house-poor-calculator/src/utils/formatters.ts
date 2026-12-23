const USD_FORMATTER = new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: 'USD',
  maximumFractionDigits: 0,
});

export function fmtCurrency(val: number): string {
  return USD_FORMATTER.format(Number.isFinite(val) ? val : 0);
}
