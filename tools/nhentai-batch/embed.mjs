// Precompute CLIP ViT-B/32 embeddings for nhentaiGPPLWeb's three modes:
//   cover = the gallery's cover thumbnail
//   pages = mean of up to 8 evenly spaced page thumbnails
//   all   = mean of every page thumbnail
// Runs in GitHub Actions (see .github/workflows/nhentai-embed.yml), or locally with Node 20+.
//
// nhentai is read through the app's Cloudflare Worker (API_BASE env or ../../config.js), which applies
// the fixed filter (language:japanese, -yaoi, -"males only", -"sole male", -torture) and optionally an API key.
// API calls are throttled (SEARCH_DELAY_MS / DETAIL_DELAY_MS) to stay under nhentai's rate limits.
//
// Output (OUT_DIR, default ./data):
//   nhentai.json        { version, model, dtype, updatedAt, count,
//                         items: { [id]: [addedAt, cover?[s,b64], pages?[s,b64], all?[s,b64]] },
//                         meta:  { [id]: {title, pageUrl, thumbnail, numPages, numFavorites} },
//                         ranking: { fetchedAt, "today": [...], "week": [...], "month": [...], "all": [...] },
//                         clipText: { [caption]: [s,b64] } }
//   nhentai-status.json what the last run did (counts, first errors)
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { env, AutoProcessor, AutoTokenizer, CLIPVisionModelWithProjection, CLIPTextModelWithProjection, RawImage } from 'transformers3';
import { DEFAULT_TAGS, splitPrompts } from '../../js/tags.js';
import { BASE_QUERY, sampleIndices, thumbUrl, imageUrl } from '../../js/nhentai.js';
import { POP_PERIODS } from '../../js/popularity.js';

const MODEL_ID = 'Xenova/clip-vit-base-patch32';
const DTYPE = 'q8';
const PAGE_SAMPLE = 8;
const MAX_ITEMS = Number(process.env.MAX_ITEMS) || 4000;      // keep the newest this many
const NEW_PAGES = Number(process.env.NEW_PAGES) || 8;         // new-arrival search pages to read
const MAX_NEW = Number(process.env.MAX_NEW) || 800;           // at most this many galleries per run
const BUDGET_MS = (Number(process.env.TIME_BUDGET_MIN) || 300) * 60e3;
const SEARCH_DELAY = Number(process.env.SEARCH_DELAY_MS) || 6000;    // anon search limit is 10/min
const DETAIL_DELAY = Number(process.env.DETAIL_DELAY_MS) || 3400;    // anon detail limit is 20/min
const OUT = process.env.OUT_DIR || 'data';
const started = Date.now();
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function apiBase() {
  if (process.env.API_BASE) return process.env.API_BASE.replace(/\/+$/, '');
  const cfg = await readFile(new URL('../../config.js', import.meta.url), 'utf8');
  const m = cfg.match(/"(https:\/\/[^"]*workers\.dev)"/);
  if (!m) throw new Error('API_BASE not set and no worker URL found in config.js');
  return m[1].replace(/\/+$/, '');
}
const API = await apiBase();
if (process.env.HF_CACHE_DIR) env.cacheDir = process.env.HF_CACHE_DIR;   // kept between Actions runs (actions/cache)

const listErrors = [];
async function api(path) {
  const res = await fetch(`${API}${path}`, { headers: { 'user-agent': 'nhentaiGPPLWeb-batch/1.0' } });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.error) throw new Error(data.error || `Worker HTTP ${res.status}`);
  return data;
}

const ranking = { fetchedAt: Date.now() };

/** Ranking galleries first (what most people see), then the newest search pages. */
async function candidates() {
  const out = new Map();
  for (const { period, sort } of POP_PERIODS) {
    ranking[period] = [];
    try {
      const d = await api(`/search?q=&page=1&sort=${sort}`);
      for (const v of d.items || []) {
        if (v.blacklisted || !v.thumbnail) continue;
        if (!ranking[period].includes(v.id)) ranking[period].push(v.id);
        if (!out.has(v.id)) out.set(v.id, v);
      }
    } catch (error) { console.warn(`ranking ${period}: ${error.message}`); listErrors.push(`ranking ${period}: ${error.message}`); }
    await sleep(SEARCH_DELAY);
  }
  for (let page = 1; page <= NEW_PAGES; page++) {
    try {
      const d = await api(`/search?q=&page=${page}&sort=date`);
      for (const v of d.items || []) {
        if (v.blacklisted || !v.thumbnail) continue;
        if (!out.has(v.id)) out.set(v.id, v);
      }
      if (!(d.items || []).length) break;
    } catch (error) { console.warn(`list page ${page}: ${error.message}`); listErrors.push(`list page ${page}: ${error.message}`); break; }
    await sleep(SEARCH_DELAY);
  }
  return [...out.values()];
}

// ---------- image fetching ----------
async function fetchImage(path, kind = 'thumb') {
  const direct = kind === 'page' ? imageUrl(path) : thumbUrl(path);
  try {
    const res = await fetch(direct, { headers: { 'user-agent': 'nhentaiGPPLWeb-batch/1.0' } });
    if (res.ok) return RawImage.fromBlob(await res.blob());
  } catch { /* fall through to the worker proxy */ }
  const res = await fetch(`${API}/image?src=${encodeURIComponent(direct)}`);
  if (!res.ok) throw new Error(`image ${res.status}`);
  return RawImage.fromBlob(await res.blob());
}

function quantize(vec) {
  let m = 0; for (const x of vec) m = Math.max(m, Math.abs(x));
  const scale = m / 127 || 1;
  const q = Int8Array.from(vec, x => Math.round(x / scale));
  return [scale, Buffer.from(q.buffer).toString('base64')];
}

const normalize = vec => { let n = 0; for (const x of vec) n += x * x; n = Math.sqrt(n) || 1; return Float32Array.from(vec, x => x / n); };
const mean = vectors => {
  const out = new Float32Array(vectors[0].length);
  for (const v of vectors) for (let i = 0; i < out.length; i++) out[i] += v[i];
  return normalize(out);
};

// ---------- main ----------
await mkdir(OUT, { recursive: true });
let data = { items: {} };
try { data = JSON.parse(await readFile(`${OUT}/nhentai.json`, 'utf8')); } catch { /* first run */ }
const items = data.items || {};
const meta = data.meta || {};
const status = { startedAt: new Date(started).toISOString(), api: API, candidates: 0, todo: 0, added: 0, cover: 0, pages: 0, all: 0, failed: 0, errors: [] };

async function save(final = false) {
  const ids = Object.keys(items).sort((a, b) => items[b][0] - items[a][0]).slice(0, MAX_ITEMS);
  const kept = Object.fromEntries(ids.map(id => [id, items[id]]));
  const keptMeta = Object.fromEntries(ids.filter(id => meta[id]).map(id => [id, meta[id]]));
  const out = { version: 1, model: MODEL_ID, dtype: DTYPE, pageSample: PAGE_SAMPLE,
    updatedAt: new Date().toISOString(), count: ids.length, items: kept, meta: keptMeta, ranking,
    clipText: data.clipText };
  await writeFile(`${OUT}/nhentai.json`, JSON.stringify(out));
  await writeFile(`${OUT}/nhentai-status.json`, JSON.stringify({ ...status, total: ids.length, final,
    elapsedMin: +((Date.now() - started) / 60e3).toFixed(1), updatedAt: out.updatedAt }, null, 1));
}

const list = await candidates();
status.candidates = list.length;
for (const v of list) meta[v.id] = { title: v.title, pageUrl: v.pageUrl, thumbnail: thumbUrl(v.thumbnail), numPages: v.numPages, numFavorites: v.numFavorites };
status.listErrors = listErrors.slice(0, 6);

// Galleries missing at least one mode, newest first (candidates() already ranks popular first).
const MODE_MISSING = [
  ['all', 3], ['pages', 2], ['cover', 1],   // all first: it is the most expensive and most valuable
];
const todo = list.filter(v => MODE_MISSING.some(([, idx]) => !items[v.id]?.[idx])).slice(0, MAX_NEW);
status.todo = todo.length;
console.log(`candidates ${list.length}, to embed ${todo.length}, stored ${Object.keys(items).length}`);

const processor = await AutoProcessor.from_pretrained(MODEL_ID);
const model = await CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, { dtype: DTYPE, device: 'cpu' });
console.log(`model ready in ${((Date.now() - started) / 1e3).toFixed(0)} s`);

async function embedOne(image) {
  const { image_embeds } = await model(await processor([image]));   // one image per call, like the browser (q8)
  return normalize(Float32Array.from(image_embeds.data.subarray(0, image_embeds.dims.at(-1))));
}

let lastDetail = 0;
async function galleryDetail(id) {
  const wait = Math.max(0, lastDetail + DETAIL_DELAY - Date.now());
  if (wait) await sleep(wait);
  lastDetail = Date.now();
  const d = await api(`/gallery/${id}`);
  return d.gallery;
}

for (const [k, v] of todo.entries()) {
  if (Date.now() - started > BUDGET_MS) { console.log('time budget reached'); break; }
  const t0 = Date.now();
  const id = String(v.id);
  try {
    const had = items[id] || (items[id] = [Date.now()]);
    had[0] = had[0] || Date.now();
    // cover: the search thumbnail is enough, no detail call needed
    if (!had[1]) {
      try {
        had[1] = quantize(await embedOne(await fetchImage(v.thumbnail)));
        status.cover++;
      } catch (error) { if (status.errors.length < 10) status.errors.push(`${id} cover: ${error.message}`); }
    }
    // pages / all need the page list from the gallery detail
    const needPages = !had[2] || !had[3];
    if (needPages) {
      let gallery = null;
      try { gallery = await galleryDetail(v.id); } catch (error) { if (status.errors.length < 10) status.errors.push(`${id} detail: ${error.message}`); }
      const pages = gallery?.pages || [];
      if (pages.length) {
        if (!had[2]) {
          const idx = sampleIndices(pages.length, PAGE_SAMPLE);
          const vecs = [];
          for (const i of idx) vecs.push(await embedOne(await fetchImage(pages[i].thumbnail)));
          had[2] = quantize(mean(vecs));
          status.pages++;
        }
        if (!had[3]) {
          const vecs = [];
          for (const p of pages) vecs.push(await embedOne(await fetchImage(p.thumbnail)));
          had[3] = quantize(mean(vecs));
          status.all++;
        }
      }
    }
    if (!had[1] && !had[2] && !had[3]) { status.failed++; if (status.errors.length < 10) status.errors.push(`${id}: no embeddings`); }
    else status.added++;
    console.log(`${k + 1}/${todo.length} ${id} cover=${!!had[1]} pages=${!!had[2]} all=${!!had[3]} ${((Date.now() - t0) / 1e3).toFixed(1)}s`);
  } catch (error) {
    status.failed++;
    if (status.errors.length < 10) status.errors.push(`${id}: ${String(error.message).slice(0, 200)}`);
    console.log(`${k + 1}/${todo.length} ${id} failed: ${error.message}`);
  }
  if ((status.added) % 10 === 9) await save();
}

// captions of the default tags (same as the browser's text embedder: q8, one per call)
const clipText = data.clipText || {};
const captions = [...new Set(DEFAULT_TAGS.flatMap(t => [...splitPrompts(t.pos), ...splitPrompts(t.neg)]))];
const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const textModel = await CLIPTextModelWithProjection.from_pretrained(MODEL_ID, { dtype: DTYPE, device: 'cpu' });
for (const text of captions) {
  if (clipText[text]) continue;
  const { text_embeds } = await textModel(tokenizer([text], { padding: true, truncation: true }));
  const vec = normalize(Float32Array.from(text_embeds.data.subarray(0, text_embeds.dims.at(-1))));
  clipText[text] = quantize(vec);
}
data.clipText = Object.fromEntries(captions.map(t => [t, clipText[t]]));

await save(true);
console.log(`done: galleries ${status.added}, cover ${status.cover}, pages ${status.pages}, all ${status.all}, failed ${status.failed}, stored ${Math.min(Object.keys(items).length, MAX_ITEMS)}`);
