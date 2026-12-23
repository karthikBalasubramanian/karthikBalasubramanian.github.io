import fs from 'fs';
import path from 'path';
import readline from 'readline';
import zlib from 'zlib';
import { fileURLToPath } from 'url';
import { parseCsvLine, parseNum } from './csvUtils.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const OUTPUT_FILE = path.join(__dirname, '../src/data/redfinZipData.json');
const inputPath = process.argv[2];

if (!inputPath) {
  console.error('Usage: node scripts/update-redfin-data.js <path-to-redfin-zips.csv[.gz]>');
  console.error('Download the Housing Market (Zip Code) CSV from https://www.redfin.com/news/data-center/');
  process.exit(1);
}

const resolvedInput = path.resolve(process.cwd(), inputPath);
if (!fs.existsSync(resolvedInput)) {
  console.error(`❌ Input file not found: ${resolvedInput}`);
  process.exit(1);
}

// Extract city/metro and 2-letter state from Redfin METRO string e.g. "San Jose, CA metro area"
function parseMetro(metroStr) {
  if (!metroStr || metroStr === 'NA') return { city: '', state: '' };
  const cleaned = metroStr.replace(/\s+metro area$/i, '').trim();
  const match = cleaned.match(/^(.+?),\s*([A-Z]{2})(?:-[A-Z]{2})*$/);
  if (match) {
    return { city: match[1].trim(), state: match[2].trim() };
  }
  return { city: cleaned, state: '' };
}

// Load existing data as baseline so ZIPs missing from a partial export aren't lost
let zipMap = {};
if (fs.existsSync(OUTPUT_FILE)) {
  try {
    zipMap = JSON.parse(fs.readFileSync(OUTPUT_FILE, 'utf8'));
    console.log(`📂 Loaded ${Object.keys(zipMap).length} existing ZIP records as baseline.`);
  } catch {
    zipMap = {};
  }
}

console.log(`🚀 Processing Redfin ZIP dataset: ${resolvedInput}`);

const rawStream = fs.createReadStream(resolvedInput);
const inputStream = resolvedInput.endsWith('.gz') ? rawStream.pipe(zlib.createGunzip()) : rawStream;
const rl = readline.createInterface({ input: inputStream, crlfDelay: Infinity });

let headerMap = {};
let lineCount = 0;
let updatedCount = 0;

rl.on('line', (line) => {
  if (!line) return;
  lineCount++;
  const isTsv = lineCount === 1 && line.includes('\t');
  const parts = isTsv
    ? line.split('\t').map((p) => p.replace(/^"|"$/g, '').trim())
    : parseCsvLine(line);

  if (lineCount === 1) {
    parts.forEach((col, idx) => {
      headerMap[col.toUpperCase()] = idx;
    });
    return;
  }

  const regionType = parts[headerMap['REGION TYPE']] || '';
  if (regionType && regionType.toLowerCase() !== 'zip') return;

  const rawZip = (parts[headerMap['REGION NAME']] || '').replace(/^Zip Code:\s*/i, '').trim();
  if (!/^\d{5}$/.test(rawZip)) return;

  const periodEnd = parts[headerMap['PERIOD END']] || parts[headerMap['PERIOD BEGIN']] || '';
  if (!periodEnd) return;

  const ppsf = parseNum(parts[headerMap['MEDIAN SALE PRICE PER SQ.FT. ($)']]);
  const medianPrice = parseNum(parts[headerMap['MEDIAN SALE PRICE NSA ($)']]);
  if ((!ppsf || ppsf <= 0) && (!medianPrice || medianPrice <= 0)) return;

  const existing = zipMap[rawZip];
  if (existing && existing.date && periodEnd < existing.date) {
    return; // Keep newer record
  }

  const yoy = parseNum(parts[headerMap['MEDIAN SALE PRICE NSA YOY (%)']]);
  const dom = parseNum(parts[headerMap['MEDIAN DAYS ON MARKET (DAYS)']]);
  const saleToList = parseNum(parts[headerMap['AVERAGE SALE TO LIST RATIO (%)']]);
  const mos = parseNum(parts[headerMap['MONTHS OF SUPPLY']]);
  const metroInfo = parseMetro(parts[headerMap['METRO']] || '');

  const record = {
    city: (existing && existing.city) ? existing.city : metroInfo.city,
    state: (existing && existing.state) ? existing.state : metroInfo.state,
    ppsf: ppsf && ppsf > 0 ? Math.round(ppsf) : (existing?.ppsf || 0),
    medianPrice: medianPrice && medianPrice > 0 ? Math.round(medianPrice) : (existing?.medianPrice || 0),
    date: periodEnd,
  };

  if (yoy !== null) record.yoy = Math.round(yoy * 10) / 10;
  if (dom !== null) record.dom = Math.round(dom);
  if (saleToList !== null) record.saleToList = Math.round(saleToList * 10) / 10;
  if (mos !== null) record.mos = Math.round(mos * 10) / 10;

  zipMap[rawZip] = record;
  updatedCount++;
});

rl.on('close', () => {
  fs.writeFileSync(OUTPUT_FILE, JSON.stringify(zipMap), 'utf8');
  const stats = fs.statSync(OUTPUT_FILE);
  const dates = Object.values(zipMap).map((x) => x.date).filter(Boolean).sort();
  console.log(`✅ Processed ${lineCount.toLocaleString()} lines (${updatedCount.toLocaleString()} ZIP updates applied).`);
  console.log(`📊 Total ZIPs: ${Object.keys(zipMap).length.toLocaleString()} | Latest Date: ${dates[dates.length - 1]}`);
  console.log(`📦 Saved ${OUTPUT_FILE} (${(stats.size / 1024).toFixed(1)} KB)`);
});
