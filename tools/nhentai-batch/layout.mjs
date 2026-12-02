// Precompute the Embedding Map layout for nhentaiGPPLWeb, per embedding mode, with the same code as
// the browser (js/pca.js, js/tsne.js, js/popularity.js), so the map only displays it:
//   layout: {
//     [mode]: {                       'cover' | 'pages' | 'all'
//       ids: [...],                   newest MAX_LAYOUT galleries with that mode's vectors
//       tsne: [x0, y0, ...],          512-D → PCA 48-D → t-SNE 2-D
//       pca:  [x0, y0, ...],          first two principal components
//       pop:  { p: base64 uint8, auc, shrink, known } | null,
//       perplexity, iters, at }
//   }
// Run after embed.mjs (same OUT_DIR); reads and rewrites nhentai.json in place.
import { readFile, writeFile } from 'node:fs/promises';
import { pcaProject } from '../../js/pca.js';
import { TSNE } from '../../js/tsne.js';
import { POP_PERIODS, rankScore, popularityScores } from '../../js/popularity.js';

const OUT = process.env.OUT_DIR || 'data';
const MAX_LAYOUT = Number(process.env.MAX_LAYOUT) || 1000;   // t-SNE is O(N²) per step
const ITERS = Number(process.env.LAYOUT_ITERS) || 600;      // same as the browser's budget
const MODES = { cover: 1, pages: 2, all: 3 };               // index into items[id]
const started = Date.now();

const file = `${OUT}/nhentai.json`;
const data = JSON.parse(await readFile(file, 'utf8'));
const items = data.items || {};
const bytes = arr => Buffer.from(Uint8Array.from(arr, x => Math.max(0, Math.min(255, Math.round(x * 255))))).toString('base64');
const round2 = x => Math.round(x * 100) / 100;

function dequantize([scale, b64]) {
  const vec = Float32Array.from(new Int8Array(Buffer.from(b64, 'base64')), x => x * scale);
  let n = 0; for (const x of vec) n += x * x; n = Math.sqrt(n) || 1;
  return vec.map(x => x / n);
}

// Popularity prior inputs shared by all modes: best rankScore each gallery has in the rankings.
const known = new Map();
for (const { period } of POP_PERIODS) {
  const list = data.ranking?.[period] || [];
  list.forEach((id, rank) => { const s = rankScore(period, rank, list.length); if (!known.has(String(id)) || known.get(String(id)) < s) known.set(String(id), s); });
}

data.layout = {};
for (const [mode, idx] of Object.entries(MODES)) {
  const ids = Object.keys(items)
    .filter(id => items[id][idx])
    .sort((a, b) => items[b][0] - items[a][0])
    .slice(0, MAX_LAYOUT);
  if (ids.length < 3) { console.log(`layout ${mode}: only ${ids.length} items, skipped`); continue; }
  const t0 = Date.now();
  const vecs = ids.map(id => dequantize(items[id][idx]));
  const pca48 = pcaProject(vecs, 48);
  const perplexity = Math.min(30, Math.max(5, Math.floor(ids.length / 4)));   // same rule as js/viz.js
  const tsne = new TSNE(pca48, { perplexity });
  while (tsne.iter < ITERS) tsne.step(50);
  const pca2 = pcaProject(pca48, 2);
  const pop = popularityScores(ids, new Map(ids.map((id, i) => [id, pca48[i]])), known);
  data.layout[mode] = {
    ids, perplexity, iters: ITERS, at: new Date().toISOString(),
    tsne: tsne.Y.flatMap(([x, y]) => [round2(x), round2(y)]),
    pca: pca2.flatMap(p => [round2(p[0]), round2(p[1] ?? 0)]),
    pop: pop && { p: bytes(ids.map(id => pop.score.get(id) ?? 0)), auc: pop.auc, shrink: pop.shrink, known: pop.known },
  };
  console.log(`layout ${mode}: ${ids.length} items in ${((Date.now() - t0) / 1e3).toFixed(0)} s`);
}

await writeFile(file, JSON.stringify(data));
try {
  const status = JSON.parse(await readFile(`${OUT}/nhentai-status.json`, 'utf8'));
  status.layout = Object.fromEntries(Object.entries(data.layout).map(([m, L]) => [m, { count: L.ids.length, at: L.at }]));
  status.layoutElapsedMin = +((Date.now() - started) / 60e3).toFixed(1);
  await writeFile(`${OUT}/nhentai-status.json`, JSON.stringify(status, null, 1));
} catch { /* no status file */ }
console.log(`layout done in ${((Date.now() - started) / 1e3).toFixed(0)} s`);
