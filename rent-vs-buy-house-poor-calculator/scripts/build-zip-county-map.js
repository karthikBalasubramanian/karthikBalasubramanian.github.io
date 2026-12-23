import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { findByCounty, findByCity } from 'zipcodes-us';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const AFFORDABILITY_FILE = path.join(__dirname, '../src/data/redfinCountyAffordability.json');
const OUTPUT_FILE = path.join(__dirname, '../src/data/zipToCountyIndex.json');

const counties = JSON.parse(fs.readFileSync(AFFORDABILITY_FILE, 'utf8'));

const COUNTY_ALIASES = {
  'San Francisco County, CA': ['City and County of San Francisco'],
  'Hartford County, CT': ['Capitol Region'],
  'New Haven County, CT': ['South Central Regional'],
};

// Normalize county name from Redfin format e.g. "Santa Clara County, CA" -> ["Santa Clara", "Santa Clara County"]
function getCandidateCountyNames(redfinCountyName) {
  const withoutState = redfinCountyName.replace(/,\s*[A-Z]{2}$/, '').trim();
  const stripped = withoutState
    .replace(/\s+(County|Parish|Borough|Census Area|Municipality)$/i, '')
    .trim();
  const candidates = new Set([...(COUNTY_ALIASES[redfinCountyName] || []), stripped, withoutState]);
  // Handle "St. Louis" vs "Saint Louis" and "District of Columbia"
  if (/^St\.\s+/i.test(stripped)) {
    candidates.add(stripped.replace(/^St\.\s+/i, 'Saint '));
    candidates.add(stripped.replace(/^St\.\s+/i, 'St '));
  }
  if (/^Saint\s+/i.test(stripped)) {
    candidates.add(stripped.replace(/^Saint\s+/i, 'St. '));
  }
  if (/city$/i.test(stripped)) {
    candidates.add(stripped.replace(/\s+city$/i, '').trim());
  }
  return [...candidates];
}

const zipToCountyIndex = {};
let matchedCounties = 0;
const unmatchedCounties = [];

counties.forEach((county, idx) => {
  const candidates = getCandidateCountyNames(county.name);
  let foundZips = [];

  for (const cand of candidates) {
    const res = findByCounty(cand, county.state) || [];
    if (res.length > 0) {
      foundZips = res;
      break;
    }
  }

  // Fallback for independent cities (e.g. "Alexandria, VA", "Norfolk, VA")
  if (foundZips.length === 0 && !/county|parish|borough/i.test(county.name)) {
    const cityOnly = county.name.replace(/,\s*[A-Z]{2}$/, '').trim();
    const res = findByCity(cityOnly, county.state) || [];
    if (res.length > 0) {
      foundZips = res;
    }
  }

  if (foundZips.length > 0) {
    matchedCounties++;
    for (const item of foundZips) {
      const zip = typeof item === 'string' ? item : (item.zip || item.zipCode || item.code);
      if (zip && /^\d{5}$/.test(zip)) {
        zipToCountyIndex[zip] = idx;
      }
    }
  } else {
    unmatchedCounties.push(county.name);
  }
});

fs.writeFileSync(OUTPUT_FILE, JSON.stringify(zipToCountyIndex), 'utf8');
const stats = fs.statSync(OUTPUT_FILE);

console.log(`✅ Matched ${matchedCounties}/${counties.length} Redfin counties.`);
console.log(`📮 Mapped ${Object.keys(zipToCountyIndex).length.toLocaleString()} exact 5-digit ZIP codes.`);
console.log(`📦 Saved ${OUTPUT_FILE} (${(stats.size / 1024).toFixed(1)} KB)`);
if (unmatchedCounties.length > 0) {
  console.log(`⚠️ Unmatched counties (${unmatchedCounties.length}):`, unmatchedCounties.slice(0, 15));
}
