import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, '..');
const makotecRoot = path.resolve(webRoot, '..');
const projectsRoot = path.resolve(makotecRoot, '..');

const SOURCES = {
  archiaManifest: path.join(makotecRoot, 'deliverables', 'archia-claim-manifest.json'),
  splendorManifest: path.join(makotecRoot, 'deliverables', 'splendor-claim-manifest.json'),
  archiaDemo: path.join(projectsRoot, 'archia', 'archia-artifact.html'),
  splendorReplay: path.join(makotecRoot, 'splendor-puffer', 'docs', 'replay-g10-vs-mcts1024.html')
};

const srcManifestDir = path.join(webRoot, 'src', 'data', 'manifests');
const pubManifestDir = path.join(webRoot, 'public', 'manifests');
const pubDemosDir = path.join(webRoot, 'public', 'demos');

fs.mkdirSync(srcManifestDir, { recursive: true });
fs.mkdirSync(pubManifestDir, { recursive: true });
fs.mkdirSync(pubDemosDir, { recursive: true });

function assertNoLocalPaths(raw, label) {
  if (/\/home\/oswin/i.test(raw) || /\/Users\//i.test(raw)) {
    throw new Error(`[sync-manifests] Local machine path leaked in ${label}`);
  }
}

function validateArchia(raw, data) {
  assertNoLocalPaths(raw, 'archia-claim-manifest.json');
  const league = data?.eval_regimes?.['2000g_3seed_league'];
  if (!league) throw new Error('[sync-manifests] Missing ARCHIA 2000g_3seed_league');

  const vsRandCi = league?.head_to_head_matchups_seed401_champion?.vs_3x_random?.ci_95_pct;
  if (!Array.isArray(vsRandCi) || (vsRandCi[0] === 100 && vsRandCi[1] === 100)) {
    throw new Error(`[sync-manifests] Degenerate ARCHIA vs_3x_random CI detected: ${JSON.stringify(vsRandCi)}`);
  }

  const v3Seat = league?.seat_order_fairness?.pass_v3_0d08ae4?.spread_pp;
  const v4Seat = league?.seat_order_fairness?.pass_v4?.spread_pp;
  if (v3Seat !== 12.8 || v4Seat !== 7.2) {
    throw new Error(`[sync-manifests] Unexpected ARCHIA seat spread: ${v3Seat} -> ${v4Seat}`);
  }

  const kib = data?.js_web_export?.kib;
  if (typeof kib !== 'number' || kib < 260 || kib > 275) {
    throw new Error(`[sync-manifests] Unexpected ARCHIA export KiB: ${kib}`);
  }
}

function validateSplendor(raw, data) {
  assertNoLocalPaths(raw, 'splendor-claim-manifest.json');
  const totalPos = data?.official_space_cowboys_337_76?.exit_flywheel_summary?.total_positions;
  if (totalPos !== 2396885) {
    throw new Error(`[sync-manifests] Expected Splendor total_positions === 2396885, got ${totalPos}`);
  }

  const rulesLabel = data?.official_space_cowboys_337_76?.rules_label ?? '';
  if (/100%\s+Official\s+Space\s+Cowboys/i.test(rulesLabel)) {
    throw new Error(`[sync-manifests] Splendor rules_label still implies publisher endorsement: ${rulesLabel}`);
  }
}

// 1. Validate & copy manifests
const archiaRaw = fs.readFileSync(SOURCES.archiaManifest, 'utf8');
const archiaJson = JSON.parse(archiaRaw);
validateArchia(archiaRaw, archiaJson);

const splendorRaw = fs.readFileSync(SOURCES.splendorManifest, 'utf8');
const splendorJson = JSON.parse(splendorRaw);
validateSplendor(splendorRaw, splendorJson);

for (const [name, raw] of [
  ['archia-claim-manifest.json', archiaRaw],
  ['splendor-claim-manifest.json', splendorRaw]
]) {
  fs.writeFileSync(path.join(srcManifestDir, name), raw);
  fs.writeFileSync(path.join(pubManifestDir, name), raw);
}

// 2. Copy Day-1 static browser demos
for (const [src, destName] of [
  [SOURCES.archiaDemo, 'archia.html'],
  [SOURCES.splendorReplay, 'splendor-replay.html']
]) {
  if (!fs.existsSync(src)) {
    throw new Error(`[sync-manifests] Missing static demo artifact: ${src}`);
  }
  fs.copyFileSync(src, path.join(pubDemosDir, destName));
}

console.log('[sync-manifests] OK: synced & validated archia + splendor manifests and static demos.');
