import redfinRawData from './redfinZipData.json' with { type: 'json' };

export interface RedfinZipRecord {
  city?: string;
  state: string;
  ppsf: number;
  medianPrice: number;
  date: string;
  yoy?: number;        // Median sale price YoY %
  dom?: number;        // Median days on market
  saleToList?: number; // Average sale-to-list ratio %
  mos?: number;        // Months of supply
}

export const REDFIN_ZIP_DATA = redfinRawData as Record<string, RedfinZipRecord>;

export interface ZipRegionData {
  zip: string;
  city: string;
  state: string;
  county: string;
  propertyTaxRate: number; // percentage, e.g. 1.25 for 1.25%
  avgPricePerSqFt: number; // Redfin Median PPSF
  avgRent3Bed: number;     // Median 3-Bed Rent Estimate
  medianPrice?: number;    // Official Redfin Median Sale Price
  isRedfinData?: boolean;
  marketDate?: string;
  priceYoyPercent?: number;
  medianDaysOnMarket?: number;
  saleToListRatio?: number;
  monthsOfSupply?: number;
}

// Default State Tax Rates fallback
export const STATE_DEFAULT_TAX_RATES: Record<string, { propertyTaxRate: number; name: string }> = {
  AL: { propertyTaxRate: 0.42, name: 'Alabama' },
  AZ: { propertyTaxRate: 0.62, name: 'Arizona' },
  CA: { propertyTaxRate: 1.25, name: 'California' },
  CO: { propertyTaxRate: 0.55, name: 'Colorado' },
  FL: { propertyTaxRate: 0.98, name: 'Florida' },
  GA: { propertyTaxRate: 0.92, name: 'Georgia' },
  ID: { propertyTaxRate: 0.63, name: 'Idaho' },
  IL: { propertyTaxRate: 2.10, name: 'Illinois' },
  IN: { propertyTaxRate: 0.85, name: 'Indiana' },
  KY: { propertyTaxRate: 0.86, name: 'Kentucky' },
  LA: { propertyTaxRate: 0.56, name: 'Louisiana' },
  MA: { propertyTaxRate: 1.15, name: 'Massachusetts' },
  MD: { propertyTaxRate: 1.06, name: 'Maryland' },
  MI: { propertyTaxRate: 1.48, name: 'Michigan' },
  MN: { propertyTaxRate: 1.11, name: 'Minnesota' },
  MO: { propertyTaxRate: 0.97, name: 'Missouri' },
  NC: { propertyTaxRate: 0.82, name: 'North Carolina' },
  NJ: { propertyTaxRate: 2.45, name: 'New Jersey' },
  NV: { propertyTaxRate: 0.55, name: 'Nevada' },
  NY: { propertyTaxRate: 1.70, name: 'New York' },
  OH: { propertyTaxRate: 1.56, name: 'Ohio' },
  OK: { propertyTaxRate: 0.88, name: 'Oklahoma' },
  OR: { propertyTaxRate: 0.93, name: 'Oregon' },
  PA: { propertyTaxRate: 1.53, name: 'Pennsylvania' },
  SC: { propertyTaxRate: 0.56, name: 'South Carolina' },
  TN: { propertyTaxRate: 0.65, name: 'Tennessee' },
  TX: { propertyTaxRate: 1.80, name: 'Texas' },
  UT: { propertyTaxRate: 0.58, name: 'Utah' },
  VA: { propertyTaxRate: 0.82, name: 'Virginia' },
  WA: { propertyTaxRate: 0.98, name: 'Washington' },
  WI: { propertyTaxRate: 1.61, name: 'Wisconsin' },
  OTHER: { propertyTaxRate: 1.10, name: 'United States Average' },
};

export function lookupZipCode(zip: string, fallbackState: string = 'CA'): ZipRegionData {
  const cleanZip = zip.trim();

  // 1. Check official Redfin dataset first (24,500+ US ZIP codes)
  if (cleanZip && REDFIN_ZIP_DATA[cleanZip]) {
    const rf = REDFIN_ZIP_DATA[cleanZip];
    const stateCode = rf.state || fallbackState;
    const stateInfo = STATE_DEFAULT_TAX_RATES[stateCode] || STATE_DEFAULT_TAX_RATES['OTHER'];

    // Estimate 3-bed rent based on local PPSF & market scale
    const estimatedRent = Math.max(1800, Math.round(rf.ppsf * 4.5));

    return {
      zip: cleanZip,
      city: (rf.city && rf.city.length > 0) ? rf.city : `ZIP ${cleanZip}`,
      state: stateCode,
      county: `${stateInfo.name} Region`,
      propertyTaxRate: stateInfo.propertyTaxRate,
      avgPricePerSqFt: rf.ppsf,
      avgRent3Bed: estimatedRent,
      medianPrice: rf.medianPrice,
      isRedfinData: true,
      marketDate: rf.date,
      priceYoyPercent: rf.yoy,
      medianDaysOnMarket: rf.dom,
      saleToListRatio: rf.saleToList,
      monthsOfSupply: rf.mos,
    };
  }

  // 2. Fallback if ZIP is not in Redfin dataset
  const stateInfo = STATE_DEFAULT_TAX_RATES[fallbackState] || STATE_DEFAULT_TAX_RATES['OTHER'];
  return {
    zip: cleanZip || '90001',
    city: 'Target Location',
    state: fallbackState,
    county: `${stateInfo.name} Region`,
    propertyTaxRate: stateInfo.propertyTaxRate,
    avgPricePerSqFt: 450,
    avgRent3Bed: 3200,
    medianPrice: 850000,
    isRedfinData: false,
  };
}
