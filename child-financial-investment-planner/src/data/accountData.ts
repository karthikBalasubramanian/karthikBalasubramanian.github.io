import { AccountInfo, AccountId, ScenarioRate, ReferenceLink } from '../types';

/** Official 2027 IRS Retirement & Gift Limits (IRS Notice 2026-66) */
export const IRS_2027_LIMITS = {
  employee401k: 25500,
  total415c: 75000,
  catchup50: 8500,
  superCatchup60to63: 11750,
  rothCatchupFicaThreshold: 155000,
  iraMax: 7500,
  iraCatchup50: 1100,
  giftExclusion: 20000,
  superfund529Individual: 100000,
  superfund529Joint: 200000,
} as const;

export interface MegaBackdoorRothInfo {
  id: 'mega_backdoor_roth';
  name: string;
  shortName: string;
  badge: string;
  colorHex: string;
  bgColor: string;
  borderColor: string;
  annualLimit: string;
  taxTreatment: string;
  ageOfControl: string;
  flexibility: 'High';
  description: string;
  bestFor: string;
  pros: string[];
  cons: string[];
  keyRules: string[];
  officialLinks: ReferenceLink[];
}

export const MEGA_BACKDOOR_ROTH_INFO: MegaBackdoorRothInfo = {
  id: 'mega_backdoor_roth',
  name: 'Parent Mega Backdoor Roth (401k → Roth IRA)',
  shortName: 'Mega Backdoor Roth',
  badge: 'Parent-Controlled • $75k 2027 Cap',
  colorHex: '#14b8a6',
  bgColor: 'bg-teal-50 dark:bg-teal-950/30',
  borderColor: 'border-teal-300 dark:border-teal-700',
  annualLimit: '$75,000 total 401(k) §415(c) cap in 2027 (minus $25.5k deferral & match)',
  taxTreatment: '100% Tax-Free growth & withdrawals at Parent Age 59½; converted basis accessible earlier via Roth IRA',
  ageOfControl: 'Parent maintains 100% control for life (no mandatory handoff)',
  flexibility: 'High',
  description:
    'Employer-sponsored after-tax 401(k) contributions converted immediately into a Roth IRA / Roth 401(k). For parents in their 30s–40s, funds unlock 100% tax-free right around college, grad school, or a child’s first home — with 0% FAFSA asset impact.',
  bestFor:
    'Parents whose employer 401(k) offers after-tax contributions + in-plan Roth conversion or in-service Roth IRA rollovers.',
  pros: [
    'Massive 2027 capacity: up to $75,000 total 401(k) additions (§415(c)), plus $8,500 catch-up at 50+ ($11,750 ages 60–63)',
    '100% parent control forever — no age 18/21 irrevocable handoff like UTMA/UGMA or Trump Account',
    '0% FAFSA asset impact (retirement accounts are excluded from federal financial aid formulas)',
    'Zero education lock-in: spend tax-free at Parent Age 59½ on college, first home, wedding, or your own retirement',
    'When rolled into a Roth IRA, converted after-tax principal comes out first, tax- and penalty-free even before 59½',
  ],
  cons: [
    'Requires an employer 401(k) that explicitly allows voluntary after-tax contributions AND in-service Roth conversions/rollovers (~15–20% of employers)',
    'If left inside a Roth 401(k), withdrawals before 59½ are pro-rata (mixing basis with taxable/penalized earnings) — roll to a Roth IRA for clean early access',
    'Does not offer an upfront state tax deduction (unlike 529 plans in 30+ states outside CA)',
  ],
  keyRules: [
    '2027 Headroom Formula: After-Tax Room = $75,000 − (Employee 401k up to $25,500 + Employer Match).',
    'Same-Day / Automated Conversion: Convert after-tax dollars immediately so pre-conversion earnings stay near $0 (avoiding taxes & the 5-year taxable-conversion penalty clock).',
    'Roth 401(k) vs. Roth IRA Early Access: Always roll converted MBDR funds into a Roth IRA before taking any pre-59½ principal withdrawal so IRS ordering rules let basis come out first.',
    '2027 Mandatory Roth Catch-Up: Earners age 50+ with >$155,000 prior-year FICA wages must make catch-up contributions on a Roth basis.',
  ],
  officialLinks: [
    {
      title: 'IRS Retirement Topics: 401(k) & §415(c) Contribution Limits',
      url: 'https://www.irs.gov/retirement-plans/plan-participant-employee/retirement-topics-ira-contribution-limits',
      source: 'IRS.gov',
      description: 'Official IRS retirement contribution and rollover guidelines.',
    },
    {
      title: 'IRS Publication 590-B: Roth IRA Ordering & Distribution Rules',
      url: 'https://www.irs.gov/publications/p590b',
      source: 'IRS.gov',
      description: 'Official IRS ordering rules for withdrawing contributions and converted basis from a Roth IRA before 59½.',
    },
    {
      title: 'IRS Roth IRAs Overview',
      url: 'https://www.irs.gov/retirement-plans/roth-iras',
      source: 'IRS.gov',
      description: 'IRS rules on Roth IRA tax-free growth and qualified withdrawals at age 59½.',
    },
  ],
};

export const SCENARIO_RATES: Record<'conservative' | 'moderate' | 'optimistic', ScenarioRate> = {
  conservative: {
    name: 'Conservative',
    cagr: 0.05, // 5.0% annual growth
    color: '#3b82f6', // blue
    description: 'Bonds & conservative index funds (5.0% CAGR)',
  },
  moderate: {
    name: 'Moderate',
    cagr: 0.075, // 7.5% annual growth
    color: '#10b981', // emerald
    description: 'Balanced stock market index portfolio (7.5% CAGR)',
  },
  optimistic: {
    name: 'Optimistic',
    cagr: 0.10, // 10.0% annual growth
    color: '#8b5cf6', // purple
    description: 'Growth stocks & S&P 500 historical average (10.0% CAGR)',
  },
};

export const ACCOUNT_DATA: Record<AccountId, AccountInfo> = {
  '529_plan': {
    id: '529_plan',
    name: '529 College Savings Plan',
    shortName: '529 Plan',
    badge: 'Tax-Free Education & Roth Rollover',
    color: 'emerald',
    bgColor: 'bg-emerald-50 dark:bg-emerald-950/30',
    borderColor: 'border-emerald-200 dark:border-emerald-800',
    annualLimit: '$19,000/yr (2026 gift tax exclusion) or $95,000 5-yr superfund',
    taxTreatment: '100% Tax-Free growth & withdrawals for qualified education + State tax deduction',
    ageOfControl: 'Parent maintains control indefinitely (Beneficiary changed anytime)',
    flexibility: 'Education Only',
    secure20Eligible: true,
    iraRolloverEligible: true,
    description: 'The premier tax-advantaged account for college, trade school, K-12 tuition ($10k/yr limit), and student loans. Under SECURE 2.0, up to $35,000 in leftover funds can be rolled into a Roth IRA!',
    bestFor: 'Parents prioritizing college, university, trade school, or tax-deductible state contributions.',
    pros: [
      '100% tax-free growth and withdrawals for qualified education expenses',
      'SECURE 2.0 Act: Up to $35,000 lifetime rollover to child Roth IRA (no tax/penalty)',
      'State tax deduction or credit in over 30 states',
      'Parent retains full control of the account; beneficiary can be transferred to siblings',
      'Superfunding option: Contribute up to $95k per parent ($190k joint) upfront using the 5-year gift rule (2026)',
    ],
    cons: [
      'Non-qualified withdrawals incur income tax + 10% penalty on earnings (waived for scholarships)',
      'Qualified expenses restricted to tuition, room, board, books, computer, student loans ($10k cap)',
      'Roth IRA rollover requires 15-year account age and annual IRA contribution limits',
    ],
    keyRules: [
      'SECURE 2.0 Roth Rollover: Account must be open for 15+ years; earnings/contributions subject to annual IRA cap ($7,500/yr in 2026 up to $35,000 lifetime max).',
      'K-12 Expense Limit: Up to $10,000 per year per student for private elementary or high school tuition.',
      'Student Loan Repayment: Up to $10,000 lifetime limit per beneficiary.',
    ],
    officialLinks: [
      {
        title: 'IRS Publication 970: Tax Benefits for Education (529 Plans)',
        url: 'https://www.irs.gov/publications/p970',
        source: 'IRS.gov',
        description: 'Official IRS rules on qualified higher education expenses, tax-free distributions, and state plan details.',
      },
      {
        title: 'SEC Investor.gov: 529 College Savings Plan Guide',
        url: 'https://www.investor.gov/introduction-investing/investing-basics/glossary/529-plans',
        source: 'SEC / Investor.gov',
        description: 'U.S. Securities and Exchange Commission overview of 529 plan options and fees.',
      },
      {
        title: 'IRS 529 Plans: Questions and Answers',
        url: 'https://www.irs.gov/newsroom/529-plans-questions-and-answers',
        source: 'IRS.gov',
        description: 'Official IRS Q&A covering 529 qualified expenses, beneficiary rules, and rollover provisions.',
      },
    ],
    defaultAllocationPct: {
      education_focused: 60,
      balanced_growth: 45,
      long_term_wealth: 25,
      maximum_flexibility: 15,
    },
  },
  'trump_account': {
    id: 'trump_account',
    name: 'Trump Child Savings / Custodial Account',
    shortName: 'Trump Account',
    badge: '$5k Annual Cap & IRA Rollover',
    color: 'amber',
    bgColor: 'bg-amber-50 dark:bg-amber-950/30',
    borderColor: 'border-amber-200 dark:border-amber-800',
    annualLimit: '$5,000 / year contribution limit',
    taxTreatment: 'Tax-deferred growth with custodial tax rules & seamless IRA rollover at adulthood',
    ageOfControl: 'Age 18 (converts or rolls over to child IRA / adult account)',
    flexibility: 'Moderate',
    secure20Eligible: false,
    iraRolloverEligible: true,
    description: 'A specialized child savings framework with a $5,000 annual contribution cap until age 18. Designed for tax-efficient accumulation during childhood and direct rollover into an IRA to compound until retirement age 60.',
    bestFor: 'Parents looking for a structured $5,000/yr savings vehicle that seamlessly bridges into early adult IRA wealth.',
    pros: [
      'Dedicated $5,000 annual contribution cap creates a disciplined savings structure',
      'Tax-efficient growth during childhood years (ages 0-18)',
      'Direct rollover pathway into a Traditional or Roth IRA at age 18 for lifetime compounding',
      'Generates incredible wealth by age 60 even if no further contributions are made after age 18',
      'Can be used for first-home down payment or education upon conversion',
    ],
    cons: [
      'Capped strictly at $5,000 per year per child',
      'Child takes control at age 18 upon conversion',
      'Earnings taxed at standard rates if withdrawn before IRA rollover without qualifying exception',
    ],
    keyRules: [
      'Annual Cap: Maximum $5,000 total contributions per calendar year per beneficiary child.',
      'Age 18 Milestone: At age 18, funds convert to the adult beneficiary or roll over into an IRA to grow tax-sheltered until age 60.',
      'Compounding Power: $5,000/yr for 18 years ($90k principal) at 8% CAGR grows to ~$187,000 at age 18. Left to compound until age 60 at 8%, it reaches $4.6 Million!',
    ],
    officialLinks: [
      {
        title: 'IRS Publication 590-A: Contributions to Individual Retirement Arrangements (IRAs)',
        url: 'https://www.irs.gov/publications/p590a',
        source: 'IRS.gov',
        description: 'Official IRS rules governing IRA contributions, rollovers, and lifetime tax-advantaged growth.',
      },
      {
        title: 'IRS Retirement Topics: IRA Contribution Limits',
        url: 'https://www.irs.gov/retirement-plans/plan-participant-employee/retirement-topics-ira-contribution-limits',
        source: 'IRS.gov',
        description: 'Official IRS annual contribution caps and rollover rules for Traditional and Roth IRAs.',
      },
      {
        title: 'IRS Publication 590-B: Distributions from Individual Retirement Arrangements (IRAs)',
        url: 'https://www.irs.gov/publications/p590b',
        source: 'IRS.gov',
        description: 'Official IRS distribution rules, early withdrawal exceptions, and retirement age thresholds.',
      },
    ],
    defaultAllocationPct: {
      education_focused: 20,
      balanced_growth: 30,
      long_term_wealth: 45,
      maximum_flexibility: 30,
    },
  },
  'custodial_roth_ira': {
    id: 'custodial_roth_ira',
    name: 'Custodial Roth IRA',
    shortName: 'Custodial Roth IRA',
    badge: '100% Tax-Free Retirement & Flexibility',
    color: 'purple',
    bgColor: 'bg-purple-50 dark:bg-purple-950/30',
    borderColor: 'border-purple-200 dark:border-purple-800',
    annualLimit: 'Up to 100% of earned income ($7,500 max in 2026)',
    taxTreatment: '100% Tax-Free growth & 100% Tax-Free qualified withdrawals in retirement',
    ageOfControl: 'Age 18 or 21 (transfers to standard Roth IRA)',
    flexibility: 'High',
    secure20Eligible: true,
    iraRolloverEligible: true,
    description: 'The ultimate wealth-building account for working kids. Every dollar earned (babysitting, modeling, family biz, yard work) can be contributed up to $7,500/yr for 100% tax-free lifetime compounding.',
    bestFor: 'Children who have legitimate earned income (W-2 or 1099/self-employed earnings).',
    pros: [
      '100% Tax-Free compounding forever — zero tax on gains or retirement withdrawals',
      'Original contributions can be withdrawn at ANY time for ANY reason with NO tax or penalty',
      'Up to $10,000 in earnings can be withdrawn penalty-free for child\'s first home purchase',
      'Earnings can be used penalty-free for qualified higher education expenses',
      'Establishes decades of tax-free growth history early in life',
    ],
    cons: [
      'Strict Requirement: Child MUST have legitimate, documented earned income',
      'Subject to annual IRA limits ($7,500 in 2026 or earned income amount, whichever is lower)',
      'Requires income records (Form 1040, W-2, or detailed self-employment log)',
    ],
    keyRules: [
      'Earned Income Rule: Child cannot contribute more than they earned in that tax year.',
      'Parent Matching: Parents can gift money to fund the IRA as long as the child has matching legitimate earned income.',
      'Early Withdrawal: Contributions can be pulled out penalty-free; earnings withdrawals before age 59.5 incur taxes/penalties unless for first home ($10k cap) or college.',
    ],
    officialLinks: [
      {
        title: 'IRS Roth IRAs Overview & Eligibility',
        url: 'https://www.irs.gov/retirement-plans/roth-iras',
        source: 'IRS.gov',
        description: 'Official IRS rules on Roth IRA contributions, earned income eligibility, and tax-free qualified withdrawals.',
      },
      {
        title: 'SEC Investor.gov: Roth IRA Glossary & Basics',
        url: 'https://www.investor.gov/introduction-investing/investing-basics/glossary/roth-ira',
        source: 'SEC / Investor.gov',
        description: 'Securities and Exchange Commission overview of Roth IRA accounts and tax-free compounding.',
      },
      {
        title: 'IRS Topic No. 451: Individual Retirement Arrangements (IRAs)',
        url: 'https://www.irs.gov/taxtopics/tc451',
        source: 'IRS.gov',
        description: 'Official IRS summary of Traditional and Roth IRA compensation requirements and contribution rules.',
      },
    ],
    defaultAllocationPct: {
      education_focused: 10,
      balanced_growth: 15,
      long_term_wealth: 20,
      maximum_flexibility: 20,
    },
  },
  'utma_ugma': {
    id: 'utma_ugma',
    name: 'UTMA / UGMA Custodial Brokerage',
    shortName: 'UTMA/UGMA',
    badge: 'No Contribution Limit & Unrestricted Use',
    color: 'blue',
    bgColor: 'bg-blue-50 dark:bg-blue-950/30',
    borderColor: 'border-blue-200 dark:border-blue-800',
    annualLimit: 'Unlimited ($19,000/yr per donor 2026 gift tax exclusion)',
    taxTreatment: 'Kiddie Tax rules (First $1,350 tax-free, next $1,350 at child rate, rest at parent rate)',
    ageOfControl: 'Age 18, 21, or 25 depending on state laws',
    flexibility: 'High',
    secure20Eligible: false,
    iraRolloverEligible: false,
    description: 'A flexible custodial account with no contribution caps. Funds can be spent at any time before adulthood on anything that benefits the child (sports, car, music, computer, trips).',
    bestFor: 'Parents wanting maximum flexibility beyond education without contribution limits.',
    pros: [
      'Zero contribution limits (save as much as you want)',
      'Zero restrictions on how funds are spent (must benefit the child)',
      'First $1,350 of unearned income is completely tax-free every year (2026)',
      'Next $1,350 is taxed at the child’s low tax rate',
      'Can hold stocks, ETFs, mutual funds, bonds, real estate, and digital assets',
    ],
    cons: [
      'Child receives 100% irrevocable ownership and control at age 18/21',
      'Unearned income over $2,700 per year is taxed at the parent’s marginal income tax rate (Kiddie Tax)',
      'Impacts financial aid eligibility more heavily than 529 plans (counted as 20% child asset)',
    ],
    keyRules: [
      'Irrevocable Gift: Once deposited, funds legally belong to the child and cannot be taken back by parents.',
      'Age of Majority: Custodianship terminates at age 18, 21, or 25 depending on state statute.',
      'Kiddie Tax: Tax brackets adjust annually (2026: $0–$1,350 at 0%, $1,350–$2,700 at child rate, >$2,700 at parent rate).',
    ],
    officialLinks: [
      {
        title: 'IRS Topic No. 553: Tax on Unearned Income of Certain Children (Kiddie Tax)',
        url: 'https://www.irs.gov/taxtopics/tc553',
        source: 'IRS.gov',
        description: 'Official IRS rules explaining threshold amounts, child rates, and parent marginal tax rate calculations.',
      },
      {
        title: 'SEC Investor.gov: Custodial Accounts (UGMA/UTMA)',
        url: 'https://www.investor.gov/introduction-investing/investing-basics/glossary/custodial-account',
        source: 'SEC / Investor.gov',
        description: 'SEC summary of custodial account transfer rules, age of majority, and fiduciary custodian duties.',
      },
      {
        title: 'IRS Gift Tax Annual Exclusion Rules',
        url: 'https://www.irs.gov/businesses/small-businesses-self-employed/gift-tax',
        source: 'IRS.gov',
        description: 'Official IRS annual gift tax exclusion thresholds and reporting rules for gifts to minors.',
      },
    ],
    defaultAllocationPct: {
      education_focused: 5,
      balanced_growth: 10,
      long_term_wealth: 10,
      maximum_flexibility: 25,
    },
  },
  'coverdell_esa': {
    id: 'coverdell_esa',
    name: 'Coverdell Education Savings Account (ESA)',
    shortName: 'Coverdell ESA',
    badge: 'K-12 & College Tax-Free',
    color: 'sky',
    bgColor: 'bg-sky-50 dark:bg-sky-950/30',
    borderColor: 'border-sky-200 dark:border-sky-800',
    annualLimit: '$2,000 max per beneficiary per year',
    taxTreatment: '100% Tax-Free growth and tax-free withdrawals for K-12 and college',
    ageOfControl: 'Parent maintains control until age 30',
    flexibility: 'Education Only',
    secure20Eligible: false,
    iraRolloverEligible: false,
    description: 'Tax-free education account for elementary, secondary, and college expenses. Offers broad investment choices (individual stocks), but capped strictly at $2,000/yr.',
    bestFor: 'Parents wanting tax-free K-12 school supplies/tuition with custom individual stock selection.',
    pros: [
      '100% Tax-Free growth and distributions for both K-12 and higher education',
      'Broader investment choices than most 529 state plans (can buy individual stocks)',
      'Covers tutoring, textbooks, uniforms, computers, and K-12 tuition',
    ],
    cons: [
      'Strict $2,000 annual contribution limit per child across ALL contributors',
      'Parent income phase-outs ($95k-$110k single, $190k-$220k joint MAGI)',
      'Must be fully disbursed or rolled over to another family member by age 30',
    ],
    keyRules: [
      'Age 30 Rule: Account must be emptied or transferred to a younger relative before beneficiary reaches 30.',
      'Income Cap: Parents above income limits must use a workaround or have the child/grandparent contribute.',
    ],
    officialLinks: [
      {
        title: 'IRS Topic No. 310: Coverdell Education Savings Accounts',
        url: 'https://www.irs.gov/taxtopics/tc310',
        source: 'IRS.gov',
        description: 'IRS overview of $2,000 annual contribution limits, qualified education expenses, and distribution rules.',
      },
      {
        title: 'SEC Investor.gov: Coverdell ESA Basics',
        url: 'https://www.investor.gov/introduction-investing/investing-basics/glossary/coverdell-education-savings-accounts-esas',
        source: 'SEC / Investor.gov',
        description: 'Overview of Coverdell account self-directed stock capabilities and comparison with 529 plans.',
      },
    ],
    defaultAllocationPct: {
      education_focused: 5,
      balanced_growth: 0,
      long_term_wealth: 0,
      maximum_flexibility: 0,
    },
  },
  'taxable_brokerage': {
    id: 'taxable_brokerage',
    name: 'Taxable Brokerage / Parent Trust Account',
    shortName: 'Taxable Trust',
    badge: 'Parent Retains 100% Lifetime Control',
    color: 'slate',
    bgColor: 'bg-slate-50 dark:bg-slate-900/30',
    borderColor: 'border-slate-200 dark:border-slate-800',
    annualLimit: 'Unlimited',
    taxTreatment: 'Standard capital gains and dividend taxes assessed annually',
    ageOfControl: 'Parent retains control for life (No mandatory transfer age)',
    flexibility: 'High',
    secure20Eligible: false,
    iraRolloverEligible: false,
    description: 'An account held in the parent\'s name earmarked for the child. Provides 100% parental control forever with no age of majority handoffs, but lacks tax sheltering.',
    bestFor: 'Parents who want full discretion on when and how much money the child receives as an adult.',
    pros: [
      'Parent retains total legal ownership and veto power over money indefinitely',
      'Zero contribution limits, zero withdrawal penalties, zero usage restrictions',
      'Can be transferred via step-up in basis or formal trust later',
    ],
    cons: [
      'No tax exemption: Dividends and capital gains taxed every year',
      'No state tax deductions',
      'Reduces total long-term compounding compared to tax-sheltered accounts',
    ],
    keyRules: [
      'Legal Ownership: Held in parent\'s SSN. Does not automatically transfer to child at 18.',
      'Capital Gains: Long-term capital gains rates (0%, 15%, or 20%) apply upon selling assets.',
    ],
    officialLinks: [
      {
        title: 'IRS Topic No. 409: Capital Gains and Losses',
        url: 'https://www.irs.gov/taxtopics/tc409',
        source: 'IRS.gov',
        description: 'IRS rules regarding long-term vs. short-term capital gains tax rates and step-up in basis rules.',
      },
      {
        title: 'SEC Investor.gov: Understanding Brokerage Accounts',
        url: 'https://www.investor.gov/introduction-investing/investing-basics/glossary/brokerage-account',
        source: 'SEC / Investor.gov',
        description: 'SEC guide to standard taxable brokerage accounts, ownership, and fee considerations.',
      },
    ],
    defaultAllocationPct: {
      education_focused: 0,
      balanced_growth: 0,
      long_term_wealth: 0,
      maximum_flexibility: 10,
    },
  },
};

export const US_STATES = [
  { code: 'NY', name: 'New York', taxDeduction: 'Up to $10,000/yr ($5k single) state 529 deduction' },
  { code: 'CA', name: 'California', taxDeduction: 'No state income tax deduction for 529' },
  { code: 'TX', name: 'Texas', taxDeduction: 'No state income tax in Texas' },
  { code: 'FL', name: 'Florida', taxDeduction: 'No state income tax in Florida' },
  { code: 'IL', name: 'Illinois', taxDeduction: 'Up to $20,000/yr ($10k single) state 529 deduction' },
  { code: 'PA', name: 'Pennsylvania', taxDeduction: 'Up to $36,000/yr ($18k single) deduction for ANY state 529 plan!' },
  { code: 'VA', name: 'Virginia', taxDeduction: 'Up to $4,000 per account per year state deduction' },
  { code: 'OH', name: 'Ohio', taxDeduction: 'Up to $4,000 per beneficiary per year state deduction' },
  { code: 'GA', name: 'Georgia', taxDeduction: 'Up to $8,000/yr ($4k single) state 529 deduction' },
  { code: 'IN', name: 'Indiana', taxDeduction: '20% state tax credit on contributions up to $5,000 ($1,000 max credit)' },
  { code: 'OTHER', name: 'Other State / General', taxDeduction: 'Check your state 529 tax incentive rules' },
];
