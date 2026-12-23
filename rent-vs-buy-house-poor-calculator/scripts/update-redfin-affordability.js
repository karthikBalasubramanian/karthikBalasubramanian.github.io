import fs from 'fs';
import path from 'path';
import readline from 'readline';
import { fileURLToPath } from 'url';
import { parseCsvLine, parseNum } from './csvUtils.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const OUTPUT_FILE = path.join(__dirname, '../src/data/redfinCountyAffordability.json');
const inputPath = process.argv[2];

if (!inputPath) {
  console.error('Usage: node scripts/update-redfin-affordability.js <path-to-redfin-affordability-counties.csv>');
  process.exit(1);
}

const resolvedInput = path.resolve(process.cwd(), inputPath);
if (!fs.existsSync(resolvedInput)) {
  console.error(`❌ Input file not found: ${resolvedInput}`);
  process.exit(1);
}

console.log(`🚀 Processing Redfin County Affordability dataset: ${resolvedInput}`);

const rl = readline.createInterface({
  input: fs.createReadStream(resolvedInput),
  crlfDelay: Infinity,
});

let headerMap = {};
let lineCount = 0;

// Map: "Santa Clara County, CA" -> record
const countyMap = {};

rl.on('line', (line) => {
  if (!line) return;
  lineCount++;
  const parts = parseCsvLine(line);

  if (lineCount === 1) {
    parts.forEach((col, idx) => {
      headerMap[col.toUpperCase()] = idx;
    });
    return;
  }

  const regionType = parts[headerMap['REGION TYPE']] || '';
  if (regionType.toLowerCase() !== 'county') return;

  const regionName = parts[headerMap['REGION NAME']] || '';
  if (!regionName) return;

  const incomeGroup = parts[headerMap['INCOME GROUP']] || '';
  if (incomeGroup !== 'All' && incomeGroup !== 'Homeowner' && incomeGroup !== 'Renter') return;

  const periodEnd = parts[headerMap['PERIOD END']] || '';
  const dpStr = parts[headerMap['DOWN PAYMENT PERCENT (%)']] || '';
  if (!periodEnd || !dpStr) return;

  // Parse state code from "Santa Clara County, CA"
  const stateMatch = regionName.match(/,\s*([A-Z]{2})$/);
  const state = stateMatch ? stateMatch[1] : '';
  if (!state) return;

  let entry = countyMap[regionName];
  if (!entry) {
    entry = {
      name: regionName,
      state,
      date: periodEnd,
      medianPrice: 0,
      medianIncomeAll: 0,
      medianIncomeHomeowner: 0,
      medianIncomeRenter: 0,
      homesSold: 0,
      tiers: {}, // key: "3.5" | "5" | "10" | "15" | "20"
    };
    countyMap[regionName] = entry;
  }

  // Only keep the latest month per county
  if (periodEnd < entry.date) return;
  if (periodEnd > entry.date) {
    entry.date = periodEnd;
    entry.tiers = {};
  }

  const medInc = parseNum(parts[headerMap['MEDIAN HOUSEHOLD INCOME ($)']]);
  if (incomeGroup === 'Homeowner') {
    if (medInc) entry.medianIncomeHomeowner = Math.round(medInc);
    return;
  }
  if (incomeGroup === 'Renter') {
    if (medInc) entry.medianIncomeRenter = Math.round(medInc);
    return;
  }

  // incomeGroup === 'All'
  if (medInc) entry.medianIncomeAll = Math.round(medInc);
  const medPrice = parseNum(parts[headerMap['MEDIAN SALE PRICE ($)']]);
  if (medPrice) entry.medianPrice = Math.round(medPrice);
  const homesSold = parseNum(parts[headerMap['HOMES SOLD']]);
  if (homesSold) entry.homesSold = Math.round(homesSold);

  const incomeReq = parseNum(parts[headerMap['INCOME REQUIRED ($)']]);
  const shareOfInc = parseNum(parts[headerMap['SHARE OF INCOME ON HOUSING (%)']]);
  const affShare = parseNum(parts[headerMap['AFFORDABLE LISTING SHARE (%)']]);
  const yrsToSave = parseNum(parts[headerMap['YEARS TO SAVE DOWN PAYMENT']]);
  const monthlyPay = parseNum(parts[headerMap['MONTHLY HOUSING PAYMENT ($)']]);

  if (incomeReq !== null) {
    entry.tiers[dpStr] = {
      incomeReq: Math.round(incomeReq),
      shareOfInc: shareOfInc !== null ? Math.round(shareOfInc * 10) / 10 : 0,
      affShare: affShare !== null ? Math.round(affShare * 10) / 10 : 0,
      yrsToSave: yrsToSave !== null ? Math.round(yrsToSave * 10) / 10 : 0,
      monthlyPay: monthlyPay !== null ? Math.round(monthlyPay) : 0,
    };
  }
});

rl.on('close', () => {
  const counties = Object.values(countyMap)
    .filter((c) => Object.keys(c.tiers).length > 0 && c.medianIncomeAll > 0)
    .sort((a, b) => a.name.localeCompare(b.name));

  fs.writeFileSync(OUTPUT_FILE, JSON.stringify(counties), 'utf8');
  const stats = fs.statSync(OUTPUT_FILE);
  console.log(`✅ Processed ${lineCount.toLocaleString()} lines -> ${counties.length} US counties.`);
  console.log(`📦 Saved ${OUTPUT_FILE} (${(stats.size / 1024).toFixed(1)} KB)`);
});
