import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { find } from 'zipcodes-us';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const REDFIN_ZIP_FILE = path.join(__dirname, '../src/data/redfinZipData.json');
const OUTPUT_FILE = path.join(__dirname, '../src/data/zipCoords.json');

const redfinZips = JSON.parse(fs.readFileSync(REDFIN_ZIP_FILE, 'utf8'));
const coords = {};
let mapped = 0;

for (const zip of Object.keys(redfinZips)) {
  const info = find(zip);
  if (info && info.isValid && Number.isFinite(info.latitude) && Number.isFinite(info.longitude)) {
    // Store rounded to 2 decimal places (~1.1 km precision) as [lat, lng] to keep JSON compact
    coords[zip] = [Math.round(info.latitude * 100) / 100, Math.round(info.longitude * 100) / 100];
    mapped++;
  }
}

fs.writeFileSync(OUTPUT_FILE, JSON.stringify(coords), 'utf8');
const stats = fs.statSync(OUTPUT_FILE);
console.log(`✅ Mapped coordinates for ${mapped.toLocaleString()}/${Object.keys(redfinZips).length.toLocaleString()} Redfin ZIPs.`);
console.log(`📦 Saved ${OUTPUT_FILE} (${(stats.size / 1024).toFixed(1)} KB)`);
