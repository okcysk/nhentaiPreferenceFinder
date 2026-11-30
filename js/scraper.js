// Web version: nhentai.net is read through this app's Cloudflare Worker (worker/src/index.js),
// because nhentai.net sends no CORS headers.
//   GET /search?q=&page=&sort=    → { items: [{id, mediaId, title, pageUrl, thumbnail, numPages,
//                                        numFavorites, tagIds, blacklisted}], numPages, total, auth }
//   GET /gallery/{id}             → { gallery: {..., pages: [{number, path, thumbnail, ...}]}, auth }
//   GET /image?src=               → image proxy (CLIP fetch goes through here; <img> uses the direct URL)
// nhentai's API v2 ignores per_page (always 25) and rate-limits anonymous callers hard
// (search 10/min, gallery detail 20/min), so every call is sequential with a delay that
// shrinks when the Worker reports it has an API key (auth: "key").
import { POP_PERIODS, rankScore } from './popularity.js';
import { thumbUrl } from './nhentai.js';

const API = (window.GPPL_API_BASE || '').replace(/\/+$/, '');
const sleep = ms => new Promise(r => setTimeout(r, ms));

// Anonymous limits are 10 search + 20 gallery calls per minute; stay a little under them.
const SEARCH_DELAY_ANON = 6500, SEARCH_DELAY_KEY = 3200;
const DETAIL_DELAY_ANON = 3400, DETAIL_DELAY_KEY = 1400;

async function api(path) {
  if (!API) throw new Error('config.js の GPPL_API_BASE が未設定です');
  const res = await fetch(`${API}${path}`);
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.error) throw new Error(data.error || `Worker HTTP ${res.status}`);
  return data;
}

const normItem = it => ({ ...it, id: String(it.id), thumbnail: it.thumbnail ? thumbUrl(it.thumbnail) : '' });

/**
 * Collect up to `target` galleries from date-sorted search pages.
 * @param {{target?: number, query?: string, startPage?: number, delayMs?: number, onProgress?: (n:number, page:number)=>void}} opts
 */
export async function collectPool({ target = 300, query = '', startPage = 1, delayMs = SEARCH_DELAY_ANON, onProgress } = {}) {
  const out = []; const seen = new Set();
  let delay = delayMs, auth = 'anon';
  for (let page = startPage; out.length < target && page <= 100; page++) {
    let data;
    try {
      data = await api(`/search?q=${encodeURIComponent(query)}&page=${page}&sort=date`);
    } catch (error) {
      if (out.length) break;           // past the last page, or a transient failure after some results
      throw error;
    }
    auth = data.auth || auth;
    delay = auth === 'key' ? SEARCH_DELAY_KEY : delayMs;
    const items = (data.items || []).filter(v => v.thumbnail && !v.blacklisted && !seen.has(v.id) && seen.add(v.id)).map(normItem);
    if (!items.length) break;
    out.push(...items);
    onProgress?.(out.length, page);
    if (out.length < target) await sleep(delay);
  }
  return out.slice(0, target);
}

/**
 * Galleries in nhentai's popularity rankings, each with `pop = {s, period, rank, seenAt}`.
 * One page per period (25 items); pages that fail are skipped.
 */
export async function collectRanking({ delayMs = SEARCH_DELAY_ANON, onProgress } = {}) {
  const byId = new Map();
  let delay = delayMs, auth = 'anon';
  for (const { period, sort } of POP_PERIODS) {
    try {
      const data = await api(`/search?q=&page=1&sort=${sort}`);
      auth = data.auth || auth;
      delay = auth === 'key' ? SEARCH_DELAY_KEY : delayMs;
      const list = [];
      for (const v of (data.items || []).filter(x => x.thumbnail && !x.blacklisted)) {
        const item = normItem(v);
        if (!list.some(x => x.id === item.id)) list.push(item);
      }
      const seenAt = Date.now();
      list.forEach((v, rank) => {
        const pop = { s: rankScore(period, rank, list.length), period, rank: rank + 1, seenAt };
        if (!byId.has(v.id) || byId.get(v.id).pop.s < pop.s) byId.set(v.id, { ...v, pop });
      });
    } catch { /* ranking unavailable */ }
    onProgress?.(byId.size, period);
    await sleep(delay);
  }
  return [...byId.values()];
}

// ---------- gallery details (page list for the viewer and pages/all embeddings) ----------
const detailCache = new Map();   // id → Promise<gallery>
let detailChain = Promise.resolve();
let lastDetailAt = 0;

/** Queue one /gallery/{id} call behind the others so the rate limit is never exceeded. */
function fetchGallery(id) {
  const pending = detailChain.then(async () => {
    const wait = Math.max(0, lastDetailAt + (detailDelay) - Date.now());
    if (wait) await sleep(wait);
    lastDetailAt = Date.now();
    const data = await api(`/gallery/${id}`);
    detailDelay = data.auth === 'key' ? DETAIL_DELAY_KEY : DETAIL_DELAY_ANON;
    return data.gallery;
  });
  detailChain = pending.catch(() => {});
  return pending;
}
let detailDelay = DETAIL_DELAY_ANON;

/** Gallery detail for a search-result item (cached; also usable for viewer + pages/all modes). */
export function galleryFor(item) {
  const id = String(item.id);
  if (!detailCache.has(id)) {
    const p = fetchGallery(id);
    detailCache.set(id, p);
    p.catch(() => detailCache.delete(id));
  }
  return detailCache.get(id);
}

/** Worker-proxied image URL: CLIP fetches go through the Worker because nhentai CDNs send no CORS. */
export function imageProxyUrl(src) {
  return `${API}/image?src=${encodeURIComponent(src)}`;
}
