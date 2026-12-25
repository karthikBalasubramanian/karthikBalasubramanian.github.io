import { UserFinancialInputs, TaxBreakdownResult, StateTaxInfo, SankeyNodeData, SankeyLinkData, PayPeriodDetail, PaycheckScheduleResult, RsuVestSchedule } from '../types';
import { getTaxLimitsForYear, US_STATES } from '../data/taxRates';

export const BIWEEKLY_PERIOD_MONTHS = [
  'Jan', 'Jan', 'Feb', 'Feb', 'Mar', 'Mar', 'Apr', 'Apr', 'May', 'May', 'Jun', 'Jun',
  'Jul', 'Jul', 'Aug', 'Aug', 'Sep', 'Sep', 'Oct', 'Oct', 'Nov', 'Nov', 'Dec', 'Dec', 'Dec', 'Dec',
] as const;

export const QUARTERLY_RSU_VEST_PERIODS = [6, 12, 19, 25] as const;
export const MONTHLY_RSU_VEST_PERIODS = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25] as const;

export function getRsuVestPeriods(schedule: RsuVestSchedule = 'quarterly'): readonly number[] {
  return schedule === 'monthly' ? MONTHLY_RSU_VEST_PERIODS : QUARTERLY_RSU_VEST_PERIODS;
}

function getSupplementalStateTaxRate(
  stateInfo: StateTaxInfo,
  filingStatus: UserFinancialInputs['filingStatus']
): number {
  if (!stateInfo.hasStateTax) return 0;
  if (stateInfo.type === 'flat' && stateInfo.flatRate) return stateInfo.flatRate;
  if (stateInfo.code === 'CA') return 0.1023; // CA supplemental withholding rate
  if (stateInfo.brackets) {
    const bList = stateInfo.brackets[filingStatus === 'married' ? 'married' : 'single'];
    return bList[bList.length - 1]?.rate || 0.06;
  }
  return 0.05;
}

/** IRS supplemental federal withholding: 22% up to $1M cumulative supplemental wages, 37% above $1M */
function computeSupplementalFederalTax(amount: number, priorSupplementalWages = 0): number {
  if (amount <= 0) return 0;
  const millionThreshold = 1_000_000;
  const remainingAt22 = Math.max(0, millionThreshold - priorSupplementalWages);
  const at22 = Math.min(amount, remainingAt22);
  const at37 = Math.max(0, amount - at22);
  return at22 * 0.22 + at37 * 0.37;
}

export function getPayPeriodsCount(frequency: string): number {
  switch (frequency) {
    case 'biweekly':
      return 26;
    case 'semimonthly':
      return 24;
    case 'monthly':
      return 12;
    case 'annual':
      return 1;
    default:
      return 26;
  }
}

function computeAnnualFederalTax(
  taxableGrossAnnual: number,
  filingStatus: UserFinancialInputs['filingStatus'],
  taxLimits: ReturnType<typeof getTaxLimitsForYear>
): number {
  const stdDeduction = taxLimits.FEDERAL_STANDARD_DEDUCTION[filingStatus] || 15000;
  const federalTaxableBase = Math.max(0, taxableGrossAnnual - stdDeduction);
  const federalBrackets = taxLimits.FEDERAL_BRACKETS[filingStatus] || taxLimits.FEDERAL_BRACKETS.single;
  let federalIncomeTaxAnnual = 0;

  for (const b of federalBrackets) {
    if (federalTaxableBase > b.min) {
      const taxableInBracket = Math.min(federalTaxableBase, b.max) - b.min;
      federalIncomeTaxAnnual += taxableInBracket * b.rate;
    }
  }
  return federalIncomeTaxAnnual;
}

function computeAnnualStateTax(
  taxableGrossAnnual: number,
  filingStatus: UserFinancialInputs['filingStatus'],
  stateInfo: StateTaxInfo
): number {
  if (!stateInfo.hasStateTax) return 0;
  if (stateInfo.type === 'flat' && stateInfo.flatRate) {
    return taxableGrossAnnual * stateInfo.flatRate;
  }
  if (stateInfo.brackets) {
    const brackets = stateInfo.brackets[filingStatus === 'married' ? 'married' : 'single'] || stateInfo.brackets.single;
    let stateTaxAnnual = 0;
    for (const b of brackets) {
      if (taxableGrossAnnual > b.min) {
        const taxableInBracket = Math.min(taxableGrossAnnual, b.max) - b.min;
        stateTaxAnnual += taxableInBracket * b.rate;
      }
    }
    return stateTaxAnnual;
  }
  return 0;
}

export function calculatePaycheckTaxBreakdown(inputs: UserFinancialInputs): TaxBreakdownResult {
  const taxLimits = getTaxLimitsForYear(inputs.taxYear || 2027);
  const payPeriods = getPayPeriodsCount(inputs.payFrequency);

  // Normalize initial (pre-raise) gross to Annual and Biweekly equivalent
  let baseGrossAnnual = 0;
  if (inputs.payFrequency === 'annual') {
    baseGrossAnnual = inputs.grossSalary;
  } else {
    baseGrossAnnual = inputs.grossSalary * payPeriods;
  }
  const baseGrossBiweekly = baseGrossAnnual / 26;

  // Post-bonus pay increase takes effect on the paycheck immediately after bonusPayPeriodNumber
  const bonusPeriodNumber = Math.min(26, Math.max(1, inputs.bonusPayPeriodNumber || 4));
  const raisePct = Math.max(0, inputs.expectedYearlyPayIncreasePercent ?? 0);
  const hasRaise = raisePct > 0 && bonusPeriodNumber < 26;
  const preRaisePeriods = hasRaise ? bonusPeriodNumber : 26;
  const postRaisePeriods = hasRaise ? 26 - bonusPeriodNumber : 0;
  const postRaiseGrossBiweekly = baseGrossBiweekly * (1 + raisePct / 100);

  // Blended annual base salary across all 26 paychecks (pre-raise + post-raise)
  const grossAnnual = preRaisePeriods * baseGrossBiweekly + postRaisePeriods * postRaiseGrossBiweekly;
  const grossBiweekly = grossAnnual / 26; // Blended average biweekly equivalent

  // 1. Pre-Tax Deductions
  const rawPreTax401kBiweekly = inputs.traditional401kIsPercent
    ? (grossBiweekly * (inputs.traditional401k || 0)) / 100
    : (inputs.traditional401k || 0);
  
  const age = inputs.age || 30;
  const catchup401k = age >= 60 && age <= 63 && taxLimits.TRADITIONAL_401K_SUPER_CATCHUP
    ? taxLimits.TRADITIONAL_401K_SUPER_CATCHUP
    : age >= 50
      ? taxLimits.TRADITIONAL_401K_CATCHUP
      : 0;
  const max401kAnnual = taxLimits.TRADITIONAL_401K_MAX + catchup401k;

  let preTax401kBiweekly = rawPreTax401kBiweekly;
  if (preTax401kBiweekly * 26 > max401kAnnual) {
    preTax401kBiweekly = max401kAnnual / 26;
  }

  // Post-tax Roth 401k check for match calculation
  let roth401kBiweekly = 0;
  if (inputs.roth401kIsPercent) {
    roth401kBiweekly = (grossBiweekly * (inputs.roth401k || 0)) / 100;
  } else {
    roth401kBiweekly = inputs.roth401k || 0;
  }

  // 401(k) Employer Match Calculation with IRS §401(a)(17) Annual Compensation Limit
  const companyMatchPercent = inputs.employerMatchPercent ?? inputs.companyMatchPercent ?? 50;
  const companyMatchUpToPercent = inputs.employerMatchCapPercent ?? inputs.companyMatchUpToPercent ?? 6;

  const employee401kBiweekly = preTax401kBiweekly + roth401kBiweekly;
  const employee401kPercent = grossBiweekly > 0 ? (employee401kBiweekly / grossBiweekly) * 100 : 0;

  const eligibleMatchPercent = Math.min(employee401kPercent, companyMatchUpToPercent);

  // IRS §401(a)(17) caps compensation used for employer match at limit
  const eligibleSalaryForMatchAnnual = Math.min(grossAnnual, taxLimits.COMPENSATION_LIMIT_401K);

  const companyMatchAnnual = eligibleSalaryForMatchAnnual * (eligibleMatchPercent / 100) * (companyMatchPercent / 100);
  const companyMatchBiweekly = companyMatchAnnual / 26;

  const total401kAccumulationBiweekly = employee401kBiweekly + companyMatchBiweekly;
  const total401kAccumulationAnnual = total401kAccumulationBiweekly * 26;

  const employerHsaAnnual = inputs.employerHsaAnnual || 0;
  const employerHsaBiweekly = employerHsaAnnual / 26;

  const maxHsaStatutoryAnnual = inputs.hsaCoverage === 'family'
    ? taxLimits.HSA_FAMILY_MAX + (age >= 55 ? taxLimits.HSA_CATCHUP : 0)
    : taxLimits.HSA_SINGLE_MAX + (age >= 55 ? taxLimits.HSA_CATCHUP : 0);
  const maxEmployeeHsaAnnual = Math.max(0, maxHsaStatutoryAnnual - employerHsaAnnual);

  const rawHsaBiweekly = inputs.hsa || 0;
  let hsaBiweekly = rawHsaBiweekly;
  if (hsaBiweekly * 26 > maxEmployeeHsaAnnual) {
    hsaBiweekly = maxEmployeeHsaAnnual / 26;
  }

  const fsaBiweekly = inputs.fsa || 0;

  const preTaxDeductionsBiweekly = preTax401kBiweekly + hsaBiweekly + fsaBiweekly;
  const preTaxDeductionsAnnual = preTaxDeductionsBiweekly * 26;

  // Taxable Gross Income (Federal/State income tax base)
  const taxableGrossAnnual = Math.max(0, grossAnnual - preTaxDeductionsAnnual);
  const taxableGrossBiweekly = taxableGrossAnnual / 26;

  // FICA Base (401k does NOT reduce FICA, but HSA & FSA do reduce FICA!)
  const ficaDeductionsAnnual = (hsaBiweekly + fsaBiweekly) * 26;
  const ficaGrossAnnual = Math.max(0, grossAnnual - ficaDeductionsAnnual);

  // 2. Federal Income Tax Calculation
  const federalTaxAnnual = computeAnnualFederalTax(taxableGrossAnnual, inputs.filingStatus, taxLimits);
  const federalTaxBiweekly = federalTaxAnnual / 26;

  // 3. State Income Tax & SDI Calculation
  const stateInfo = US_STATES[inputs.state] || US_STATES['CA'];
  const stateTaxAnnual = computeAnnualStateTax(taxableGrossAnnual, inputs.filingStatus, stateInfo);
  const stateTaxBiweekly = stateTaxAnnual / 26;

  // 4. Social Security Tax (6.2% up to $176,100 wage cap)
  const ssSubjectWagesAnnual = Math.min(ficaGrossAnnual, taxLimits.SOCIAL_SECURITY_WAGE_CAP);
  const socialSecurityAnnual = ssSubjectWagesAnnual * taxLimits.SOCIAL_SECURITY_RATE;
  const socialSecurityBiweekly = socialSecurityAnnual / 26;

  // 5. Medicare Tax (1.45% standard + 0.9% additional over threshold)
  let medicareAnnual = ficaGrossAnnual * taxLimits.MEDICARE_RATE;
  const addMedicareThreshold = inputs.filingStatus === 'married'
    ? taxLimits.ADDITIONAL_MEDICARE_THRESHOLD_MARRIED
    : taxLimits.ADDITIONAL_MEDICARE_THRESHOLD_SINGLE;

  if (ficaGrossAnnual > addMedicareThreshold) {
    medicareAnnual += (ficaGrossAnnual - addMedicareThreshold) * taxLimits.ADDITIONAL_MEDICARE_RATE;
  }
  const medicareBiweekly = medicareAnnual / 26;

  // 6. State Disability / Paid Leave (SDI)
  let sdiAnnual = 0;
  if (stateInfo.hasSDI) {
    const sdiSubjectWages = stateInfo.sdiMaxWage ? Math.min(ficaGrossAnnual, stateInfo.sdiMaxWage) : ficaGrossAnnual;
    sdiAnnual = sdiSubjectWages * stateInfo.sdiRate;
  }
  const sdiBiweekly = sdiAnnual / 26;

  // Total Taxes
  const totalTaxesBiweekly = federalTaxBiweekly + stateTaxBiweekly + socialSecurityBiweekly + medicareBiweekly + sdiBiweekly;
  const totalTaxesAnnual = totalTaxesBiweekly * 26;

  // 7. Post-Tax Contributions
  const rothIraAnnual = Math.min((inputs.rothIra || 0) * 26, taxLimits.IRA_MAX);
  const rothIraBiweekly = rothIraAnnual / 26;
  const iraBiweekly = (inputs.ira || 0);
  const plan529Biweekly = (inputs.plan529 || 0);
  const custodialAccountBiweekly = (inputs.custodialAccount || 0);
  const trumpAccountBiweekly = (inputs.trumpAccount || 0);
  const custodialIraBiweekly = (inputs.custodialIra || 0);

  const rawEsppPct = Math.min(Math.max(0, inputs.esppPercent || 0), 25);
  const esppContributionBiweekly = grossBiweekly * (rawEsppPct / 100);
  const esppDiscountGainBiweekly = esppContributionBiweekly * ((inputs.esppDiscountPercent || 15) / 100);

  // IRS Section 423 annual ESPP payroll deduction cap ($21,250 max for 15% discount on $25,000 FMV)
  const discountFrac = (inputs.esppDiscountPercent || 15) / 100;
  const maxEsppAnnualPayroll = 25000 * (1 - discountFrac);
  const esppContributionAnnual = Math.min(esppContributionBiweekly * 26, maxEsppAnnualPayroll);

  const postTaxContributionsBiweekly =
    roth401kBiweekly +
    iraBiweekly +
    rothIraBiweekly +
    plan529Biweekly +
    custodialAccountBiweekly +
    trumpAccountBiweekly +
    custodialIraBiweekly +
    esppContributionBiweekly;
  const postTaxContributionsAnnual =
    (roth401kBiweekly +
      iraBiweekly +
      rothIraBiweekly +
      plan529Biweekly +
      custodialAccountBiweekly +
      trumpAccountBiweekly +
      custodialIraBiweekly) * 26 + esppContributionAnnual;

  // Default Net Income = Gross Income - Pre-Tax Deductions (401k, HSA, FSA) - Taxes
  const netTakeHomePayBiweekly = Math.max(0, grossBiweekly - preTaxDeductionsBiweekly - totalTaxesBiweekly);
  const netTakeHomePayAnnual = netTakeHomePayBiweekly * 26;

  // Net Cash after optional Post-Tax Allocations (Roth 401k/IRA, 529, Child Accounts, ESPP)
  const netTakeHomeAfterPostTaxBiweekly = Math.max(0, netTakeHomePayBiweekly - postTaxContributionsBiweekly);
  const netTakeHomeAfterPostTaxAnnual = netTakeHomeAfterPostTaxBiweekly * 26;

  // 8. Annual Bonus Calculations (computed on pre-raise base salary)
  const annualBonusIsPercent = inputs.annualBonusIsPercent ?? true;
  const annualBonusPercent = inputs.annualBonusPercent ?? 0;
  const grossAnnualBonus = annualBonusIsPercent
    ? baseGrossAnnual * (annualBonusPercent / 100)
    : (inputs.annualBonusAmount || 0);
  const grossTotalAnnualWithBonus = grossAnnual + grossAnnualBonus;

  const includeBonusIn401k = inputs.includeBonusIn401k ?? true;
  const includeBonusInHsa = inputs.includeBonusInHsa ?? false;
  const includeBonusInEspp = inputs.includeBonusInEspp ?? false;

  let bonus401kContribution = 0;
  let bonusHsaContribution = 0;
  let bonusEsppContribution = 0;
  let bonusCompanyMatch = 0;

  if (grossAnnualBonus > 0) {
    // Prior regular paychecks before the bonus paycheck (all at pre-raise salary)
    const priorPaycheckCount = Math.max(0, bonusPeriodNumber - 1);
    const preRaise401kPerCheck = inputs.traditional401kIsPercent
      ? (baseGrossBiweekly * (inputs.traditional401k || 0)) / 100
      : (inputs.traditional401k || 0);
    const preRaiseEsppPerCheck = baseGrossBiweekly * (rawEsppPct / 100);
    const prior401kContrib = preRaise401kPerCheck * priorPaycheckCount;
    const priorHsaContrib = rawHsaBiweekly * priorPaycheckCount;
    const priorEsppContrib = preRaiseEsppPerCheck * priorPaycheckCount;

    // 1. Bonus 401(k) Contribution (capped by remaining annual IRS limit at Paycheck #4)
    if (includeBonusIn401k) {
      const remaining401kCapacity = Math.max(0, max401kAnnual - prior401kContrib);
      const desiredBonus401k = grossAnnualBonus * (employee401kPercent / 100);
      bonus401kContribution = Math.min(desiredBonus401k, remaining401kCapacity);

      const eligibleMatchPercent = Math.min(employee401kPercent, companyMatchUpToPercent);
      const remainingMatchCompCapacity = Math.max(0, taxLimits.COMPENSATION_LIMIT_401K - (eligibleSalaryForMatchAnnual * (priorPaycheckCount / 26)));
      const eligibleBonusForMatch = Math.min(grossAnnualBonus, remainingMatchCompCapacity);

      bonusCompanyMatch = eligibleBonusForMatch * (eligibleMatchPercent / 100) * (companyMatchPercent / 100);
    }

    // 2. Bonus HSA Contribution (capped by remaining statutory HSA limit at Paycheck #4)
    if (includeBonusInHsa) {
      const remainingHsaCapacity = Math.max(0, maxEmployeeHsaAnnual - priorHsaContrib);
      const hsaPct = grossBiweekly > 0 ? (rawHsaBiweekly / grossBiweekly) : 0;
      const desiredBonusHsa = grossAnnualBonus * hsaPct;
      bonusHsaContribution = Math.min(desiredBonusHsa, remainingHsaCapacity);
    }

    // 3. Bonus ESPP Contribution (capped by remaining $21,250 annual payroll contribution limit at Paycheck #4)
    if (includeBonusInEspp && rawEsppPct > 0) {
      const remainingEsppCapacity = Math.max(0, 21250 - priorEsppContrib);
      const desiredBonusEspp = grossAnnualBonus * (rawEsppPct / 100);
      bonusEsppContribution = Math.min(desiredBonusEspp, remainingEsppCapacity);
    }
  }

  const bonusTaxableGross = Math.max(0, grossAnnualBonus - bonus401kContribution - bonusHsaContribution);

  // Bonus Federal Supplemental Tax (22% up to $1M, 37% above $1M)
  const bonusFederalTax = computeSupplementalFederalTax(bonusTaxableGross, 0);

  // Bonus State Supplemental Tax
  const bonusStateTaxRate = getSupplementalStateTaxRate(stateInfo, inputs.filingStatus);
  const bonusStateTax = bonusTaxableGross * bonusStateTaxRate;

  // Bonus FICA Tax (Social Security 6.2% up to cap, Medicare 1.45% + 0.9%)
  const ssUsedSoFar = Math.min(ficaGrossAnnual, taxLimits.SOCIAL_SECURITY_WAGE_CAP);
  const ssRemainingCap = Math.max(0, taxLimits.SOCIAL_SECURITY_WAGE_CAP - ssUsedSoFar);
  const bonusSubjectSS = Math.min(bonusTaxableGross, ssRemainingCap);
  const bonusSS = bonusSubjectSS * taxLimits.SOCIAL_SECURITY_RATE;

  let bonusMedicare = bonusTaxableGross * taxLimits.MEDICARE_RATE;
  if (ficaGrossAnnual + bonusTaxableGross > addMedicareThreshold) {
    const amountInAddMedicare = Math.max(
      0,
      (ficaGrossAnnual + bonusTaxableGross) - Math.max(ficaGrossAnnual, addMedicareThreshold)
    );
    bonusMedicare += amountInAddMedicare * taxLimits.ADDITIONAL_MEDICARE_RATE;
  }
  const bonusFicaTax = bonusSS + bonusMedicare;

  const bonusTotalTaxes = bonusFederalTax + bonusStateTax + bonusFicaTax;

  // Bonus Net Take-Home (Lump Sum Check in Hand) = Gross Bonus - 401k - HSA - Taxes - ESPP
  const bonusNetTakeHome = Math.max(0, grossAnnualBonus - bonus401kContribution - bonusHsaContribution - bonusTotalTaxes - bonusEsppContribution);

  // 9. Annual RSU Equity Compensation (Gross -> Supplemental Taxing on Vest)
  const annualRsuGross = Math.max(0, inputs.annualRsuGross || 0);
  const rsuVestSchedule: RsuVestSchedule = inputs.rsuVestSchedule === 'monthly' ? 'monthly' : 'quarterly';
  const rsuVestPeriods = getRsuVestPeriods(rsuVestSchedule);
  const rsuVestCount = rsuVestPeriods.length;
  const rsuGrossPerVest = annualRsuGross > 0 ? annualRsuGross / rsuVestCount : 0;

  // Compute RSU taxes chronologically via the 26-paycheck schedule so YTD SS cap & Additional Medicare are exact
  const rsuTaxSummary = { federal: 0, state: 0, fica: 0, sdi: 0 };

  const totalCombinedWealthInvestedAnnual =
    preTaxDeductionsAnnual +
    postTaxContributionsAnnual +
    bonus401kContribution +
    bonusHsaContribution +
    bonusEsppContribution +
    companyMatchAnnual +
    bonusCompanyMatch;

  // Percentages relative to Gross Biweekly
  const pct = (val: number) => (grossBiweekly > 0 ? (val / grossBiweekly) * 100 : 0);

  const schedule = generatePaycheckSchedule(
    inputs,
    {
      grossAnnualBonus,
      bonusFederalTax,
      bonusStateTax,
      netTakeHomePayBiweekly,
    },
    rsuTaxSummary
  );

  const rsuFederalTax = rsuTaxSummary.federal;
  const rsuStateTax = rsuTaxSummary.state;
  const rsuFicaTax = rsuTaxSummary.fica;
  const rsuSdiTax = rsuTaxSummary.sdi;
  const rsuTotalTaxes = rsuFederalTax + rsuStateTax + rsuFicaTax + rsuSdiTax;
  const rsuNetAnnual = schedule.totalRsuNetAnnual;
  const rsuNetPerVest = rsuVestCount > 0 ? rsuNetAnnual / rsuVestCount : 0;
  const rsuNetMonthlyAvg = rsuNetAnnual / 12;
  const totalCombinedNetAnnual = netTakeHomePayAnnual + bonusNetTakeHome + rsuNetAnnual;

  return {
    payPeriodsPerYear: 26,
    grossAnnual,
    grossBiweekly,

    companyMatchBiweekly,
    companyMatchAnnual,
    employee401kPercent,
    total401kAccumulationBiweekly,
    total401kAccumulationAnnual,

    preTax401kBiweekly,
    hsaBiweekly,
    employerHsaBiweekly,
    employerHsaAnnual,
    fsaBiweekly,
    preTaxDeductionsBiweekly,
    preTaxDeductionsAnnual,

    taxableGrossBiweekly,
    taxableGrossAnnual,

    federalTaxBiweekly,
    federalTaxAnnual,
    stateTaxBiweekly,
    stateTaxAnnual,
    socialSecurityBiweekly,
    socialSecurityAnnual,
    medicareBiweekly,
    medicareAnnual,
    sdiBiweekly,
    sdiAnnual,
    totalTaxesBiweekly,
    totalTaxesAnnual,

    roth401kBiweekly,
    iraBiweekly,
    rothIraBiweekly,
    plan529Biweekly,
    custodialAccountBiweekly,
    trumpAccountBiweekly,
    custodialIraBiweekly,
    esppContributionBiweekly,
    esppDiscountGainBiweekly,
    postTaxContributionsBiweekly,
    postTaxContributionsAnnual,

    netTakeHomePayBiweekly,
    netTakeHomePayAnnual,
    netTakeHomeAfterPostTaxBiweekly,
    netTakeHomeAfterPostTaxAnnual,

    // Annual Bonus Breakdown
    grossAnnualBonus,
    grossTotalAnnualWithBonus,
    bonus401kContribution,
    bonusHsaContribution,
    bonusEsppContribution,
    bonusCompanyMatch,
    bonusTaxableGross,
    bonusFederalTax,
    bonusStateTax,
    bonusFicaTax,
    bonusTotalTaxes,
    bonusNetTakeHome,

    // Annual RSU Breakdown
    annualRsuGross,
    rsuVestSchedule,
    rsuVestCount,
    rsuGrossPerVest,
    rsuFederalTax,
    rsuStateTax,
    rsuFicaTax,
    rsuSdiTax,
    rsuTotalTaxes,
    rsuNetAnnual,
    rsuNetPerVest,
    rsuNetMonthlyAvg,

    totalCombinedNetAnnual,
    totalCombinedWealthInvestedAnnual,

    percentages: {
      preTax: pct(preTaxDeductionsBiweekly),
      taxes: pct(totalTaxesBiweekly),
      postTax: pct(postTaxContributionsBiweekly),
      takeHome: pct(netTakeHomePayBiweekly),

      federalTax: pct(federalTaxBiweekly),
      stateTax: pct(stateTaxBiweekly),
      socialSecurity: pct(socialSecurityBiweekly),
      medicare: pct(medicareBiweekly),
      sdi: pct(sdiBiweekly),
    },

    schedule,
  };
}

export function generatePaycheckSchedule(
  inputs: UserFinancialInputs,
  taxResultWithoutSchedule: {
    grossAnnualBonus: number;
    bonusFederalTax: number;
    bonusStateTax: number;
    netTakeHomePayBiweekly: number;
  },
  rsuTaxOut?: { federal: number; state: number; fica: number; sdi: number }
): PaycheckScheduleResult {
  const taxLimits = getTaxLimitsForYear(inputs.taxYear || 2027);
  const payPeriods = getPayPeriodsCount(inputs.payFrequency);
  const bonusPeriodNumber = Math.min(26, Math.max(1, inputs.bonusPayPeriodNumber || 4));
  const stateInfo = US_STATES[inputs.state] || US_STATES['CA'];
  const age = inputs.age || 30;
  const catchup401k = age >= 60 && age <= 63 && taxLimits.TRADITIONAL_401K_SUPER_CATCHUP
    ? taxLimits.TRADITIONAL_401K_SUPER_CATCHUP
    : age >= 50
      ? taxLimits.TRADITIONAL_401K_CATCHUP
      : 0;
  const max401kAnnual = taxLimits.TRADITIONAL_401K_MAX + catchup401k;
  const maxHsaStatutoryAnnual = inputs.hsaCoverage === 'family'
    ? taxLimits.HSA_FAMILY_MAX + (age >= 55 ? taxLimits.HSA_CATCHUP : 0)
    : taxLimits.HSA_SINGLE_MAX + (age >= 55 ? taxLimits.HSA_CATCHUP : 0);
  const discountFrac = (inputs.esppDiscountPercent || 15) / 100;
  const maxEsppAnnualPayroll = 25000 * (1 - discountFrac);

  // Pre-raise vs post-raise biweekly salary
  const baseGrossAnnual = inputs.payFrequency === 'annual'
    ? inputs.grossSalary
    : inputs.grossSalary * payPeriods;
  const preRaiseGrossBiweekly = baseGrossAnnual / 26;
  const raisePct = Math.max(0, inputs.expectedYearlyPayIncreasePercent ?? 0);
  const hasRaise = raisePct > 0 && bonusPeriodNumber < 26;
  const raiseStartPeriod = hasRaise ? bonusPeriodNumber + 1 : null;
  const postRaiseGrossBiweekly = preRaiseGrossBiweekly * (1 + raisePct / 100);

  const companyMatchPercent = inputs.employerMatchPercent ?? inputs.companyMatchPercent ?? 50;
  const companyMatchUpToPercent = inputs.employerMatchCapPercent ?? inputs.companyMatchUpToPercent ?? 6;
  const addMedicareThreshold = inputs.filingStatus === 'married'
    ? taxLimits.ADDITIONAL_MEDICARE_THRESHOLD_MARRIED
    : taxLimits.ADDITIONAL_MEDICARE_THRESHOLD_SINGLE;

  const periods: PayPeriodDetail[] = [];

  let ytdGross = 0;
  let ytd401kEmployee = 0;
  let ytdHsaTotal = inputs.employerHsaAnnual || 0;
  let ytdEsppPayroll = 0;
  let ytdSocialSecurityWages = 0;
  let ytdMatchComp = 0;
  let ytdSdiWages = 0;
  let ytdSupplementalWages = 0;

  const annualRsuGross = Math.max(0, inputs.annualRsuGross || 0);
  const rsuVestSchedule: RsuVestSchedule = inputs.rsuVestSchedule === 'monthly' ? 'monthly' : 'quarterly';
  const rsuVestPeriodSet = new Set<number>(annualRsuGross > 0 ? getRsuVestPeriods(rsuVestSchedule) : []);
  const rsuGrossPerVest = annualRsuGross > 0 ? annualRsuGross / rsuVestPeriodSet.size : 0;
  const supplementalStateRate = getSupplementalStateTaxRate(stateInfo, inputs.filingStatus);

  let maxOutPayPeriod401k: number | null = null;
  let maxOutPayPeriodHsa: number | null = null;
  let maxOutPayPeriodSS: number | null = null;

  for (let p = 1; p <= 26; p++) {
    const isBonusPeriod = (p === bonusPeriodNumber);
    const isRsuVestPeriod = rsuVestPeriodSet.has(p);
    const isPostRaisePeriod = hasRaise && (p > bonusPeriodNumber);
    const isRaiseStartPeriod = hasRaise && (p === bonusPeriodNumber + 1);
    const grossSalary = isPostRaisePeriod ? postRaiseGrossBiweekly : preRaiseGrossBiweekly;
    const grossBonus = isBonusPeriod ? taxResultWithoutSchedule.grossAnnualBonus : 0;
    const grossRsu = isRsuVestPeriod ? rsuGrossPerVest : 0;
    const totalGross = grossSalary + grossBonus + grossRsu;

    // 1. Employee 401(k) Deferral (percentage elections scale automatically with raised salary)
    const remaining401kCap = Math.max(0, max401kAnnual - ytd401kEmployee);
    const desired401kSal = inputs.traditional401kIsPercent
      ? grossSalary * ((inputs.traditional401k || 0) / 100)
      : (inputs.traditional401k || 0);
    const period401kPct = grossSalary > 0 ? (desired401kSal / grossSalary) * 100 : 0;
    const desired401kBon = (isBonusPeriod && (inputs.includeBonusIn401k ?? true))
      ? grossBonus * (period401kPct / 100)
      : 0;
    const employee401k = Math.min(desired401kSal + desired401kBon, remaining401kCap);
    const salary401k = Math.min(desired401kSal, employee401k);

    if (ytd401kEmployee < max401kAnnual && (ytd401kEmployee + employee401k >= max401kAnnual)) {
      maxOutPayPeriod401k = p;
    }
    ytd401kEmployee += employee401k;
    const is401kCapHit = (ytd401kEmployee >= max401kAnnual);

    // 2. Employer Match (scales with raised salary & respects IRS §401(a)(17) compensation cap)
    const remainingMatchComp = Math.max(0, taxLimits.COMPENSATION_LIMIT_401K - ytdMatchComp);
    const eligibleSalForMatch = Math.min(grossSalary, remainingMatchComp);
    const eligibleBonForMatch = (isBonusPeriod && (inputs.includeBonusIn401k ?? true))
      ? Math.min(grossBonus, Math.max(0, remainingMatchComp - eligibleSalForMatch))
      : 0;
    ytdMatchComp += grossSalary + grossBonus;

    const actualSal401kPct = grossSalary > 0 ? (salary401k / grossSalary) * 100 : 0;
    const salMatchPct = Math.min(actualSal401kPct, companyMatchUpToPercent);
    const bonMatchPct = Math.min(period401kPct, companyMatchUpToPercent);
    const employerMatch =
      eligibleSalForMatch * (salMatchPct / 100) * (companyMatchPercent / 100) +
      eligibleBonForMatch * (bonMatchPct / 100) * (companyMatchPercent / 100);

    // 3. HSA Contribution
    const remainingHsaCap = Math.max(0, maxHsaStatutoryAnnual - ytdHsaTotal);
    const desiredHsaSal = inputs.hsa || 0;
    const desiredHsaBon = (isBonusPeriod && (inputs.includeBonusInHsa ?? false))
      ? grossBonus * (grossSalary > 0 ? desiredHsaSal / grossSalary : 0)
      : 0;
    const hsa = Math.min(desiredHsaSal + desiredHsaBon, remainingHsaCap);
    const salaryHsa = Math.min(desiredHsaSal, hsa);

    if (ytdHsaTotal < maxHsaStatutoryAnnual && (ytdHsaTotal + hsa >= maxHsaStatutoryAnnual)) {
      maxOutPayPeriodHsa = p;
    }
    ytdHsaTotal += hsa;
    const isHsaCapHit = (ytdHsaTotal >= maxHsaStatutoryAnnual);

    // 4. FSA & Pre-Tax bases
    const fsa = inputs.fsa || 0;
    const totalPreTax = employee401k + hsa + fsa;
    const salaryPreTax = salary401k + salaryHsa + fsa;
    const taxableGross = Math.max(0, totalGross - totalPreTax); // Income Tax Base (Fed & State)
    const salaryTaxableGross = Math.max(0, grossSalary - salaryPreTax);
    const ficaTaxableGross = Math.max(0, totalGross - hsa - fsa); // FICA & SDI Base (401k does NOT lower FICA)

    // 5. Taxes for Pay Period (IRS Payroll Withholding & FICA Rules)
    // Split base+bonus FICA vs marginal RSU FICA so RSU net cash is exact
    const baseAndBonusFicaWages = Math.max(0, grossSalary + grossBonus - hsa - fsa);
    const remainingSSCap = Math.max(0, taxLimits.SOCIAL_SECURITY_WAGE_CAP - ytdSocialSecurityWages);
    const baseBonusSSSubject = Math.min(baseAndBonusFicaWages, remainingSSCap);
    const rsuSSSubject = Math.min(grossRsu, Math.max(0, remainingSSCap - baseBonusSSSubject));
    const socialSecurity = (baseBonusSSSubject + rsuSSSubject) * taxLimits.SOCIAL_SECURITY_RATE;
    const rsuSS = rsuSSSubject * taxLimits.SOCIAL_SECURITY_RATE;

    if (ytdSocialSecurityWages < taxLimits.SOCIAL_SECURITY_WAGE_CAP && (ytdSocialSecurityWages + ficaTaxableGross >= taxLimits.SOCIAL_SECURITY_WAGE_CAP)) {
      maxOutPayPeriodSS = p;
    }
    const prevYtdFica = ytdSocialSecurityWages;
    const afterBaseBonusFica = prevYtdFica + baseAndBonusFicaWages;
    ytdSocialSecurityWages += ficaTaxableGross;
    const isSocialSecurityCapHit = (ytdSocialSecurityWages >= taxLimits.SOCIAL_SECURITY_WAGE_CAP);

    let baseBonusMedicare = baseAndBonusFicaWages * taxLimits.MEDICARE_RATE;
    if (afterBaseBonusFica > addMedicareThreshold) {
      baseBonusMedicare += Math.max(0, afterBaseBonusFica - Math.max(prevYtdFica, addMedicareThreshold)) * taxLimits.ADDITIONAL_MEDICARE_RATE;
    }
    let rsuMedicare = grossRsu * taxLimits.MEDICARE_RATE;
    if (ytdSocialSecurityWages > addMedicareThreshold) {
      rsuMedicare += Math.max(0, ytdSocialSecurityWages - Math.max(afterBaseBonusFica, addMedicareThreshold)) * taxLimits.ADDITIONAL_MEDICARE_RATE;
    }
    const medicare = baseBonusMedicare + rsuMedicare;

    let baseBonusSdi = 0;
    let rsuSdi = 0;
    if (stateInfo.hasSDI) {
      const remSdiCap = stateInfo.sdiMaxWage ? Math.max(0, stateInfo.sdiMaxWage - ytdSdiWages) : Infinity;
      const baseBonusSdiSubject = Math.min(baseAndBonusFicaWages, remSdiCap);
      const rsuSdiSubject = Math.min(grossRsu, Math.max(0, remSdiCap - baseBonusSdiSubject));
      baseBonusSdi = baseBonusSdiSubject * stateInfo.sdiRate;
      rsuSdi = rsuSdiSubject * stateInfo.sdiRate;
      ytdSdiWages += ficaTaxableGross;
    }
    const sdi = baseBonusSdi + rsuSdi;

    // Annualized payroll withholding on regular salary + supplemental withholding on bonus & RSU vest
    const fedSalaryTax = computeAnnualFederalTax(salaryTaxableGross * 26, inputs.filingStatus, taxLimits) / 26;
    const fedBonusTax = isBonusPeriod ? taxResultWithoutSchedule.bonusFederalTax : 0;
    if (isBonusPeriod) ytdSupplementalWages += grossBonus;
    const fedRsuTax = grossRsu > 0 ? computeSupplementalFederalTax(grossRsu, ytdSupplementalWages) : 0;
    if (grossRsu > 0) ytdSupplementalWages += grossRsu;
    const federalTax = fedSalaryTax + fedBonusTax + fedRsuTax;

    const stateSalaryTax = computeAnnualStateTax(salaryTaxableGross * 26, inputs.filingStatus, stateInfo) / 26;
    const stateBonusTax = isBonusPeriod ? taxResultWithoutSchedule.bonusStateTax : 0;
    const stateRsuTax = grossRsu * supplementalStateRate;
    const stateTax = stateSalaryTax + stateBonusTax + stateRsuTax;

    const rsuTotalPeriodTax = fedRsuTax + stateRsuTax + rsuSS + rsuMedicare + rsuSdi;
    const rsuNetTakeHome = Math.max(0, grossRsu - rsuTotalPeriodTax);
    if (rsuTaxOut && grossRsu > 0) {
      rsuTaxOut.federal += fedRsuTax;
      rsuTaxOut.state += stateRsuTax;
      rsuTaxOut.fica += rsuSS + rsuMedicare;
      rsuTaxOut.sdi += rsuSdi;
    }

    const totalTaxes = federalTax + stateTax + socialSecurity + medicare + sdi;

    // 6. ESPP Contribution (scales automatically with raised salary)
    const remainingEsppCap = Math.max(0, maxEsppAnnualPayroll - ytdEsppPayroll);
    const desiredEsppSal = grossSalary * ((inputs.esppPercent || 0) / 100);
    const desiredEsppBon = (isBonusPeriod && (inputs.includeBonusInEspp ?? false)) ? grossBonus * ((inputs.esppPercent || 0) / 100) : 0;
    const esppContribution = Math.min(desiredEsppSal + desiredEsppBon, remainingEsppCap);
    ytdEsppPayroll += esppContribution;
    const isEsppCapHit = (ytdEsppPayroll >= maxEsppAnnualPayroll);

    const rothIra = inputs.rothIra || 0;
    const plan529 = inputs.plan529 || 0;
    const childAccounts = (inputs.custodialAccount || 0) + (inputs.trumpAccount || 0);
    const totalPostTax = rothIra + plan529 + childAccounts + esppContribution;

    // Net Take-Home Paycheck in Hand (Total Gross - PreTax 401k/HSA/FSA - Taxes - ESPP Payroll Deduction)
    const netTakeHomePay = Math.max(0, totalGross - totalPreTax - totalTaxes - esppContribution);
    const netTakeHomeAfterPostTax = Math.max(0, netTakeHomePay - (rothIra + plan529 + childAccounts));

    ytdGross += totalGross;

    const monthLabel = BIWEEKLY_PERIOD_MONTHS[p - 1] || 'Dec';
    const tags = [isBonusPeriod ? 'BONUS' : '', isRsuVestPeriod ? 'RSU' : ''].filter(Boolean);
    const label = `Paycheck #${p} (${monthLabel})${tags.length ? ` [${tags.join(' + ')}]` : ''}`;

    periods.push({
      periodNumber: p,
      label,
      isBonusPeriod,
      isRsuVestPeriod,
      isPostRaisePeriod,
      isRaiseStartPeriod,
      grossSalary,
      grossBonus,
      grossRsu,
      totalGross,
      employee401k,
      employerMatch,
      hsa,
      fsa,
      totalPreTax,
      is401kCapHit,
      isHsaCapHit,
      isEsppCapHit,
      isSocialSecurityCapHit,
      taxableGross,
      federalTax,
      stateTax,
      socialSecurity,
      medicare,
      sdi,
      totalTaxes,
      rothIra,
      plan529,
      childAccounts,
      esppContribution,
      totalPostTax,
      netTakeHomePay,
      netTakeHomeAfterPostTax,
      rsuNetTakeHome,
      ytdGross,
      ytd401kEmployee,
      ytdHsaTotal,
      ytdEsppPayroll,
      ytdSocialSecurityWages,
    });
  }

  const regularNonBonusPeriods = periods.filter(p => !p.isBonusPeriod);
  const earlyPreRaise = regularNonBonusPeriods.filter(p => !p.isPostRaisePeriod && !p.is401kCapHit && !p.isHsaCapHit);
  const postRaisePreCap = regularNonBonusPeriods.filter(p => p.isPostRaisePeriod && !p.is401kCapHit && !p.isHsaCapHit);
  const earlyAny = regularNonBonusPeriods.filter(p => !p.is401kCapHit && !p.isHsaCapHit);
  const lateNonBonus = regularNonBonusPeriods.filter(p => p.is401kCapHit || p.isHsaCapHit);

  const earlyBase = earlyPreRaise.length > 0 ? earlyPreRaise : earlyAny;
  const earlyPhaseNetBiweekly = earlyBase.length > 0
    ? earlyBase.reduce((sum, p) => sum + (p.netTakeHomePay - p.rsuNetTakeHome), 0) / earlyBase.length
    : taxResultWithoutSchedule.netTakeHomePayBiweekly;

  const postRaisePhaseNetBiweekly = hasRaise && postRaisePreCap.length > 0
    ? postRaisePreCap.reduce((sum, p) => sum + (p.netTakeHomePay - p.rsuNetTakeHome), 0) / postRaisePreCap.length
    : null;

  const latePhaseNetBiweekly = lateNonBonus.length > 0
    ? lateNonBonus.reduce((sum, p) => sum + (p.netTakeHomePay - p.rsuNetTakeHome), 0) / lateNonBonus.length
    : (postRaisePhaseNetBiweekly ?? earlyPhaseNetBiweekly);

  const totalNetTakeHomeAnnual = periods.reduce((sum, p) => sum + p.netTakeHomePay, 0);
  const totalRsuNetAnnual = periods.reduce((sum, p) => sum + p.rsuNetTakeHome, 0);
  const totalNetTakeHomeWithoutRsuAnnual = Math.max(0, totalNetTakeHomeAnnual - totalRsuNetAnnual);
  const totalGrossAnnual = periods.reduce((sum, p) => sum + p.totalGross, 0);
  const annualRaiseGain = hasRaise ? (26 - bonusPeriodNumber) * (postRaiseGrossBiweekly - preRaiseGrossBiweekly) : 0;

  return {
    periods,
    bonusPeriodNumber,
    raiseStartPeriod,
    preRaiseGrossBiweekly,
    postRaiseGrossBiweekly,
    annualRaiseGain,
    totalNetTakeHomeAnnual,
    totalNetTakeHomeWithoutRsuAnnual,
    totalRsuNetAnnual,
    totalGrossAnnual,
    earlyPhaseNetBiweekly,
    postRaisePhaseNetBiweekly,
    latePhaseNetBiweekly,
    maxOutPayPeriod401k,
    maxOutPayPeriodHsa,
    maxOutPayPeriodSS,
  };
}

export function generateSankeyData(
  inputs: UserFinancialInputs,
  res: TaxBreakdownResult
): { nodes: SankeyNodeData[]; links: SankeyLinkData[] } {
  const isBiweekly = inputs.payFrequency !== 'annual';
  const mul = isBiweekly ? 1 : 26;
  const val = (b: number) => Math.max(0, b * mul);

  const formatCurrency = (amt: number) => {
    return new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 }).format(amt);
  };

  const grossVal = val(res.grossBiweekly);

  const nodes: SankeyNodeData[] = [
    {
      id: 'gross',
      name: 'Gross Paycheck',
      category: 'gross',
      valueBiweekly: res.grossBiweekly,
      valueAnnual: res.grossAnnual,
      percentageOfGross: 100,
      color: '#3b82f6', // blue
    },
  ];

  const links: SankeyLinkData[] = [];

  // Pre-tax Node
  const preTaxVal = val(res.preTaxDeductionsBiweekly);
  if (preTaxVal > 0) {
    nodes.push({
      id: 'preTax',
      name: 'Pre-Tax Deductions',
      category: 'preTax',
      valueBiweekly: res.preTaxDeductionsBiweekly,
      valueAnnual: res.preTaxDeductionsAnnual,
      percentageOfGross: res.percentages.preTax,
      color: '#8b5cf6', // purple
    });

    links.push({
      source: 'gross',
      target: 'preTax',
      value: preTaxVal,
      formattedValue: formatCurrency(preTaxVal),
      percentage: res.percentages.preTax,
      color: '#c4b5fd',
    });

    // Sub-nodes for Pre-tax
    if (res.preTax401kBiweekly > 0) {
      nodes.push({
        id: 'trad401k',
        name: '401(k) Employee',
        category: 'preTax',
        valueBiweekly: res.preTax401kBiweekly,
        valueAnnual: res.preTax401kBiweekly * 26,
        percentageOfGross: (res.preTax401kBiweekly / res.grossBiweekly) * 100,
        color: '#7c3aed',
      });
      links.push({
        source: 'preTax',
        target: 'trad401k',
        value: val(res.preTax401kBiweekly),
        formattedValue: formatCurrency(val(res.preTax401kBiweekly)),
        percentage: (res.preTax401kBiweekly / res.grossBiweekly) * 100,
      });
    }

    if (res.companyMatchBiweekly > 0) {
      const matchP = inputs.companyMatchPercent ?? 100;
      const matchCap = inputs.companyMatchUpToPercent ?? 6;
      nodes.push({
        id: 'coMatch',
        name: `Employer Match (${matchP}% up to ${matchCap}%)`,
        category: 'preTax',
        valueBiweekly: res.companyMatchBiweekly,
        valueAnnual: res.companyMatchAnnual,
        percentageOfGross: (res.companyMatchBiweekly / res.grossBiweekly) * 100,
        color: '#10b981',
      });
      links.push({
        source: 'preTax',
        target: 'coMatch',
        value: val(res.companyMatchBiweekly),
        formattedValue: formatCurrency(val(res.companyMatchBiweekly)),
        percentage: (res.companyMatchBiweekly / res.grossBiweekly) * 100,
        color: '#a7f3d0',
      });
    }

    if (res.hsaBiweekly > 0) {
      nodes.push({
        id: 'hsa',
        name: 'HSA (Health Savings)',
        category: 'preTax',
        valueBiweekly: res.hsaBiweekly,
        valueAnnual: res.hsaBiweekly * 26,
        percentageOfGross: (res.hsaBiweekly / res.grossBiweekly) * 100,
        color: '#0d9488',
      });
      links.push({
        source: 'preTax',
        target: 'hsa',
        value: val(res.hsaBiweekly),
        formattedValue: formatCurrency(val(res.hsaBiweekly)),
        percentage: (res.hsaBiweekly / res.grossBiweekly) * 100,
      });
    }

    if (res.fsaBiweekly > 0) {
      nodes.push({
        id: 'fsa',
        name: 'FSA Account',
        category: 'preTax',
        valueBiweekly: res.fsaBiweekly,
        valueAnnual: res.fsaBiweekly * 26,
        percentageOfGross: (res.fsaBiweekly / res.grossBiweekly) * 100,
        color: '#0284c7',
      });
      links.push({
        source: 'preTax',
        target: 'fsa',
        value: val(res.fsaBiweekly),
        formattedValue: formatCurrency(val(res.fsaBiweekly)),
        percentage: (res.fsaBiweekly / res.grossBiweekly) * 100,
      });
    }
  }

  // Taxes
  const taxesVal = val(res.totalTaxesBiweekly);
  if (taxesVal > 0) {
    const stateName = US_STATES[inputs.state]?.code || inputs.state;

    if (inputs.dissectTaxesInSankey) {
      // Dissected Taxes (Detailed nodes directly from gross)
      if (res.federalTaxBiweekly > 0) {
        nodes.push({
          id: 'tax_federal',
          name: 'Federal Income Tax',
          category: 'taxChild',
          valueBiweekly: res.federalTaxBiweekly,
          valueAnnual: res.federalTaxAnnual,
          percentageOfGross: res.percentages.federalTax,
          color: '#e11d48',
        });
        links.push({
          source: 'gross',
          target: 'tax_federal',
          value: val(res.federalTaxBiweekly),
          formattedValue: formatCurrency(val(res.federalTaxBiweekly)),
          percentage: res.percentages.federalTax,
          color: '#fda4af',
        });
      }

      if (res.stateTaxBiweekly > 0) {
        nodes.push({
          id: 'tax_state',
          name: `${stateName} State Income Tax`,
          category: 'taxChild',
          valueBiweekly: res.stateTaxBiweekly,
          valueAnnual: res.stateTaxAnnual,
          percentageOfGross: res.percentages.stateTax,
          color: '#f43f5e',
        });
        links.push({
          source: 'gross',
          target: 'tax_state',
          value: val(res.stateTaxBiweekly),
          formattedValue: formatCurrency(val(res.stateTaxBiweekly)),
          percentage: res.percentages.stateTax,
          color: '#fecdd3',
        });
      }

      if (res.socialSecurityBiweekly > 0) {
        nodes.push({
          id: 'tax_ss',
          name: 'Social Security (6.2%)',
          category: 'taxChild',
          valueBiweekly: res.socialSecurityBiweekly,
          valueAnnual: res.socialSecurityAnnual,
          percentageOfGross: res.percentages.socialSecurity,
          color: '#d97706',
        });
        links.push({
          source: 'gross',
          target: 'tax_ss',
          value: val(res.socialSecurityBiweekly),
          formattedValue: formatCurrency(val(res.socialSecurityBiweekly)),
          percentage: res.percentages.socialSecurity,
          color: '#fde68a',
        });
      }

      if (res.medicareBiweekly > 0) {
        nodes.push({
          id: 'tax_medicare',
          name: 'Medicare Tax (1.45%+)',
          category: 'taxChild',
          valueBiweekly: res.medicareBiweekly,
          valueAnnual: res.medicareAnnual,
          percentageOfGross: res.percentages.medicare,
          color: '#ea580c',
        });
        links.push({
          source: 'gross',
          target: 'tax_medicare',
          value: val(res.medicareBiweekly),
          formattedValue: formatCurrency(val(res.medicareBiweekly)),
          percentage: res.percentages.medicare,
          color: '#ffedd5',
        });
      }

      if (res.sdiBiweekly > 0) {
        nodes.push({
          id: 'tax_sdi',
          name: `${stateName} SDI / Paid Leave`,
          category: 'taxChild',
          valueBiweekly: res.sdiBiweekly,
          valueAnnual: res.sdiAnnual,
          percentageOfGross: res.percentages.sdi,
          color: '#ca8a04',
        });
        links.push({
          source: 'gross',
          target: 'tax_sdi',
          value: val(res.sdiBiweekly),
          formattedValue: formatCurrency(val(res.sdiBiweekly)),
          percentage: res.percentages.sdi,
          color: '#fef08a',
        });
      }
    } else {
      // Aggregated Taxes Node
      nodes.push({
        id: 'taxes',
        name: 'Total Taxes',
        category: 'taxes',
        valueBiweekly: res.totalTaxesBiweekly,
        valueAnnual: res.totalTaxesAnnual,
        percentageOfGross: res.percentages.taxes,
        color: '#f43f5e', // rose
      });

      links.push({
        source: 'gross',
        target: 'taxes',
        value: taxesVal,
        formattedValue: formatCurrency(taxesVal),
        percentage: res.percentages.taxes,
        color: '#fecdd3',
      });

      // Sub-tax nodes connected from 'taxes'
      if (res.federalTaxBiweekly > 0) {
        nodes.push({
          id: 'tax_federal',
          name: 'Federal Income Tax',
          category: 'taxChild',
          valueBiweekly: res.federalTaxBiweekly,
          valueAnnual: res.federalTaxAnnual,
          percentageOfGross: res.percentages.federalTax,
          color: '#e11d48',
        });
        links.push({
          source: 'taxes',
          target: 'tax_federal',
          value: val(res.federalTaxBiweekly),
          formattedValue: formatCurrency(val(res.federalTaxBiweekly)),
          percentage: res.percentages.federalTax,
        });
      }

      if (res.stateTaxBiweekly > 0) {
        nodes.push({
          id: 'tax_state',
          name: `${stateName} State Tax`,
          category: 'taxChild',
          valueBiweekly: res.stateTaxBiweekly,
          valueAnnual: res.stateTaxAnnual,
          percentageOfGross: res.percentages.stateTax,
          color: '#f43f5e',
        });
        links.push({
          source: 'taxes',
          target: 'tax_state',
          value: val(res.stateTaxBiweekly),
          formattedValue: formatCurrency(val(res.stateTaxBiweekly)),
          percentage: res.percentages.stateTax,
        });
      }

      if (res.socialSecurityBiweekly > 0) {
        nodes.push({
          id: 'tax_ss',
          name: 'Social Security',
          category: 'taxChild',
          valueBiweekly: res.socialSecurityBiweekly,
          valueAnnual: res.socialSecurityAnnual,
          percentageOfGross: res.percentages.socialSecurity,
          color: '#d97706',
        });
        links.push({
          source: 'taxes',
          target: 'tax_ss',
          value: val(res.socialSecurityBiweekly),
          formattedValue: formatCurrency(val(res.socialSecurityBiweekly)),
          percentage: res.percentages.socialSecurity,
        });
      }

      if (res.medicareBiweekly > 0) {
        nodes.push({
          id: 'tax_medicare',
          name: 'Medicare',
          category: 'taxChild',
          valueBiweekly: res.medicareBiweekly,
          valueAnnual: res.medicareAnnual,
          percentageOfGross: res.percentages.medicare,
          color: '#ea580c',
        });
        links.push({
          source: 'taxes',
          target: 'tax_medicare',
          value: val(res.medicareBiweekly),
          formattedValue: formatCurrency(val(res.medicareBiweekly)),
          percentage: res.percentages.medicare,
        });
      }

      if (res.sdiBiweekly > 0) {
        nodes.push({
          id: 'tax_sdi',
          name: 'SDI / Disability Tax',
          category: 'taxChild',
          valueBiweekly: res.sdiBiweekly,
          valueAnnual: res.sdiAnnual,
          percentageOfGross: res.percentages.sdi,
          color: '#ca8a04',
        });
        links.push({
          source: 'taxes',
          target: 'tax_sdi',
          value: val(res.sdiBiweekly),
          formattedValue: formatCurrency(val(res.sdiBiweekly)),
          percentage: res.percentages.sdi,
        });
      }
    }
  }

  // Post-Tax Investments & Deductions (Roth 401k/IRA, 529, Child Accounts, ESPP)
  const postTaxVal = val(res.postTaxContributionsBiweekly);
  if (postTaxVal > 0) {
    nodes.push({
      id: 'postTax',
      name: 'Post-Tax & Child Allocations',
      category: 'postTax',
      valueBiweekly: res.postTaxContributionsBiweekly,
      valueAnnual: res.postTaxContributionsAnnual,
      percentageOfGross: res.percentages.postTax,
      color: '#059669', // emerald
    });

    links.push({
      source: 'gross',
      target: 'postTax',
      value: postTaxVal,
      formattedValue: formatCurrency(postTaxVal),
      percentage: res.percentages.postTax,
      color: '#a7f3d0',
    });

    // Sub-postTax nodes
    if (res.roth401kBiweekly > 0) {
      nodes.push({
        id: 'roth401k',
        name: 'Roth 401(k)',
        category: 'postTax',
        valueBiweekly: res.roth401kBiweekly,
        valueAnnual: res.roth401kBiweekly * 26,
        percentageOfGross: (res.roth401kBiweekly / res.grossBiweekly) * 100,
        color: '#10b981',
      });
      links.push({
        source: 'postTax',
        target: 'roth401k',
        value: val(res.roth401kBiweekly),
        formattedValue: formatCurrency(val(res.roth401kBiweekly)),
        percentage: (res.roth401kBiweekly / res.grossBiweekly) * 100,
      });
    }

    if (res.rothIraBiweekly > 0 || res.iraBiweekly > 0) {
      const iraTot = res.rothIraBiweekly + res.iraBiweekly;
      nodes.push({
        id: 'ira',
        name: res.rothIraBiweekly > 0 ? 'Roth IRA / IRA' : 'Traditional IRA (Post-Tax)',
        category: 'postTax',
        valueBiweekly: iraTot,
        valueAnnual: iraTot * 26,
        percentageOfGross: (iraTot / res.grossBiweekly) * 100,
        color: '#047857',
      });
      links.push({
        source: 'postTax',
        target: 'ira',
        value: val(iraTot),
        formattedValue: formatCurrency(val(iraTot)),
        percentage: (iraTot / res.grossBiweekly) * 100,
      });
    }

    if (res.plan529Biweekly > 0) {
      nodes.push({
        id: 'plan529',
        name: '529 College Savings',
        category: 'postTax',
        valueBiweekly: res.plan529Biweekly,
        valueAnnual: res.plan529Biweekly * 26,
        percentageOfGross: (res.plan529Biweekly / res.grossBiweekly) * 100,
        color: '#0284c7',
      });
      links.push({
        source: 'postTax',
        target: 'plan529',
        value: val(res.plan529Biweekly),
        formattedValue: formatCurrency(val(res.plan529Biweekly)),
        percentage: (res.plan529Biweekly / res.grossBiweekly) * 100,
      });
    }

    if (res.custodialAccountBiweekly > 0 || res.trumpAccountBiweekly > 0 || res.custodialIraBiweekly > 0) {
      const childTotal = res.custodialAccountBiweekly + res.trumpAccountBiweekly + res.custodialIraBiweekly;
      nodes.push({
        id: 'childAccounts',
        name: 'Child Accounts (Trump / UTMA / IRA)',
        category: 'postTax',
        valueBiweekly: childTotal,
        valueAnnual: childTotal * 26,
        percentageOfGross: (childTotal / res.grossBiweekly) * 100,
        color: '#14b8a6',
      });
      links.push({
        source: 'postTax',
        target: 'childAccounts',
        value: val(childTotal),
        formattedValue: formatCurrency(val(childTotal)),
        percentage: (childTotal / res.grossBiweekly) * 100,
      });
    }

    if (res.esppContributionBiweekly > 0) {
      nodes.push({
        id: 'espp',
        name: `ESPP (${inputs.esppPercent}%)`,
        category: 'postTax',
        valueBiweekly: res.esppContributionBiweekly,
        valueAnnual: res.esppContributionBiweekly * 26,
        percentageOfGross: (res.esppContributionBiweekly / res.grossBiweekly) * 100,
        color: '#0d9488',
      });
      links.push({
        source: 'postTax',
        target: 'espp',
        value: val(res.esppContributionBiweekly),
        formattedValue: formatCurrency(val(res.esppContributionBiweekly)),
        percentage: (res.esppContributionBiweekly / res.grossBiweekly) * 100,
      });
    }
  }

  // Net Take-Home Pay Node (AFTER Post-Tax Contributions & Allocations)
  const netTakeHomeAfterPostTaxBiweekly = Math.max(
    0,
    res.netTakeHomePayBiweekly - res.postTaxContributionsBiweekly
  );
  const takeHomeVal = val(netTakeHomeAfterPostTaxBiweekly);
  const takeHomeAnnual = netTakeHomeAfterPostTaxBiweekly * 26;
  const takeHomePct = res.grossBiweekly > 0 ? (netTakeHomeAfterPostTaxBiweekly / res.grossBiweekly) * 100 : 0;

  if (takeHomeVal > 0) {
    nodes.push({
      id: 'takeHome',
      name: 'Net Liquid Cash in Hand',
      category: 'takeHome',
      valueBiweekly: netTakeHomeAfterPostTaxBiweekly,
      valueAnnual: takeHomeAnnual,
      percentageOfGross: takeHomePct,
      color: '#16a34a', // bright green
    });

    links.push({
      source: 'gross',
      target: 'takeHome',
      value: takeHomeVal,
      formattedValue: formatCurrency(takeHomeVal),
      percentage: takeHomePct,
      color: '#86efac',
    });
  }

  return { nodes, links };
}

export function getMaximizedInputs(current: UserFinancialInputs): UserFinancialInputs {
  const taxLimits = getTaxLimitsForYear(current.taxYear || 2027);
  const grossBiweekly = current.grossSalary;
  const max401kAnnual = current.age >= 50
    ? taxLimits.TRADITIONAL_401K_MAX + taxLimits.TRADITIONAL_401K_CATCHUP
    : taxLimits.TRADITIONAL_401K_MAX;
  const biweekly401k = Math.round((max401kAnnual / 26) * 100) / 100;

  const employerHsaAnnual = current.employerHsaAnnual || 0;
  const maxHsaStatutoryAnnual = current.hsaCoverage === 'family'
    ? taxLimits.HSA_FAMILY_MAX + (current.age >= 55 ? taxLimits.HSA_CATCHUP : 0)
    : taxLimits.HSA_SINGLE_MAX + (current.age >= 55 ? taxLimits.HSA_CATCHUP : 0);
  const maxEmployeeHsaAnnual = Math.max(0, maxHsaStatutoryAnnual - employerHsaAnnual);
  const biweeklyHsa = Math.round((maxEmployeeHsaAnnual / 26) * 100) / 100;

  const maxIraAnnual = current.age >= 50
    ? taxLimits.IRA_MAX + taxLimits.IRA_CATCHUP
    : taxLimits.IRA_MAX;
  const biweeklyIra = Math.round((maxIraAnnual / 26) * 100) / 100;

  return {
    ...current,
    traditional401k: biweekly401k,
    traditional401kIsPercent: false,
    hsa: biweeklyHsa,
    rothIra: biweeklyIra,
    esppPercent: 15,
    plan529: 250, // $250/biweekly per child default for education
    custodialAccount: 150, // $150/biweekly for child growth
  };
}
