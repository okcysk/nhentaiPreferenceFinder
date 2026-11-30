import * as db from './db.js';
import { collectPool, collectRanking, galleryFor, imageProxyUrl } from './scraper.js';
import { mergePop, POP_PERIODS, POP_LABELS, rankScore } from './popularity.js';
import { Embedder } from './embed.js';
import { computeRound, topSeen } from './engine.js';
import { rankingToPairs, KERNELS } from './gppl.js';
import { nextBeta } from './acquisition.js';
import { meanEmbedding, sampleIndices, imageUrl, thumbUrl } from './nhentai.js';
import { loadPrecomputed, dequantize } from './precomputed.js';

const MIN_POOL = 12;          // embedded galleries needed before the first round
const STREAK_TO_FINISH = 3;   // best ranked #1 this many rounds in a row → show results
const PAGE_SAMPLE = 8;        // page thumbnails averaged in 'pages' mode ('all' uses every page)
const EMBED_CONCURRENCY = { cover: 3, pages: 2, all: 1 };   // 'all' is heavy: one gallery at a time
const MODES = ['cover', 'pages', 'all'];
const MODE_STORE = { cover: 'coverEmbeddings', pages: 'pageEmbeddings', all: 'allEmbeddings' };
const MODE_LABEL = { cover: '表紙サムネ', pages: 'ページサムネ8枚', all: '全ページサムネ' };
// precomputed items[id] = [addedAt, cover?, pages?, all?] — index into MODES + 1
const MODE_INDEX = { cover: 1, pages: 2, all: 3 };

const $ = id => document.getElementById(id);
const ui = {
  query: $('query'), target: $('target'), start: $('start'), status: $('status'), meter: $('meter-fill'),
  round: $('round'), bestThumb: $('best-thumb'), showResults: $('show-results'), reset: $('reset'),
  grid: $('grid'), actions: $('actions'), undo: $('undo'), skip: $('skip'), submit: $('submit'),
  empty: $('empty'), results: $('results'), resultsTitle: $('results-title'),
  resultsList: $('results-list'), closeResults: $('close-results'),
  help: $('help'), helpButton: $('help-button'), embedMode: $('embed-mode'), clipDevice: $('clip-device'), popWeight: $('pop-weight'), kernel: $('kernel'),
  notice: $('notice'),
};
$('app-version').textContent = 'v' + (window.GPPL_VERSION || '0.0.0');

/** id → {id, title, pageUrl, thumbnail, numPages, numFavorites, pop?, pages?} */
const videos = new Map();
/**
 * Embedding stores per mode: 'cover' = CLIP of the cover thumbnail,
 * 'pages' = mean of up to PAGE_SAMPLE page thumbnails, 'all' = mean of every page thumbnail.
 * Same CLIP space, different representations — never mixed in one pool.
 */
const coverEmb = new Map();
const pageEmb = new Map();
const allEmb = new Map();
const embOf = mode => (mode === 'all' ? allEmb : mode === 'pages' ? pageEmb : coverEmb);
const failedIn = { cover: new Set(), pages: new Set(), all: new Set() };   // per mode: failed this session
let embedMode = 'cover';
let clipDevice = 'wasm';         // 'wasm' (q8, ~90MB) or 'webgpu' (fp32, ~350MB, faster)
const POP_WEIGHTS = { off: 0, low: 0.3, mid: 0.6, high: 1 };   // popularity prior strength (GP prior mean scale)
let popLevel = 'mid';
let kernel = 'rbf';              // GP kernel: 'rbf' (several peaks) / 'linear' (one direction) / 'quad' (one elliptical peak)
const saveSettings = () => db.kvSet('settings', { embedMode, clipDevice, popLevel, kernel });
/** Embeddings are stored per CLIP backend (q8 WASM vs fp32 WebGPU give different vectors). */
const storeOf = kind => (clipDevice === 'webgpu' ? `${kind}Gpu` : kind);
/** id → Float32Array for the active mode. Only embedded galleries: this IS the candidate pool. */
let pool = new Map();
let clip = null;                 // the one Embedder (CLIP)
let embedding = false;
let lastRound = null;   // result of computeRound for the current screen

const newSession = () => ({ pairs: [], shown: [], broken: [], excluded: [], current: [], round: 0, beta: 2, streak: 0, query: '' });
let session = newSession();
let order = [];         // ids in the order the user clicked (best first)
let skipped = new Set(); // galleries on screen the user chose not to rate this round (Q / 評価しない)
let activeIndex = 0;    // focused cell: page-turn shortcuts act on it (A/D, Tab, or click)
const pagePos = new Map();   // gallery id → current page index in the viewer (kept across rounds)

/** A notice that stays until closed (the status line is overwritten by progress updates). */
function showNotice(text) {
  ui.notice.querySelector('span').textContent = text;
  ui.notice.hidden = false;
}
ui.notice.querySelector('button').addEventListener('click', () => { ui.notice.hidden = true; });
const NOTICE_KEY = 'gppl-notice';   // carries a notice across the reload that a backend switch needs

/** Disable the WebGPU option up front when this browser cannot provide a GPU adapter. */
async function checkWebGPUOption() {
  const option = ui.clipDevice.querySelector('option[value="webgpu"]');
  let problem = null;
  if (!navigator.gpu) problem = 'このブラウザは WebGPU に対応していません';
  else if (!(await navigator.gpu.requestAdapter().catch(() => null))) problem = 'GPU アダプタを取得できません';
  if (problem) {
    option.disabled = true;
    option.textContent = '計算: WebGPU（この環境では使えません）';
    ui.clipDevice.title = `WebGPU: ${problem}`;
  }
}

function setStatus(text, fraction = null) {
  ui.status.textContent = text;
  ui.status.title = text;   // the header may cut it: the full text on hover
  if (fraction !== null) ui.meter.style.width = `${Math.round(Math.max(0, Math.min(1, fraction)) * 100)}%`;
}
const save = () => db.kvSet('session', session);
/** Common computeRound inputs; `shown` can be widened (e.g. to avoid what is on screen). */
const roundArgs = (shown = new Set(session.shown)) => ({
  embeddings: pool, pairs: session.pairs.filter(([w, l]) => pool.has(w) && pool.has(l)),
  shown, beta: session.beta, excluded: new Set(session.excluded),
  popularity: popularityMap(), popWeight: POP_WEIGHTS[popLevel] ?? 0, kernel,
});
/** id → ranking score for galleries that appeared in a nhentai ranking (popularity.js). */
function popularityMap() {
  const m = new Map();
  for (const v of videos.values()) if (v.pop && pool.has(v.id)) m.set(v.id, v.pop.s);
  return m;
}
const popLabel = pop => (pop ? `人気 ${POP_LABELS[pop.period] || pop.period} ${pop.rank}位` : '');

// ---------- boot ----------
async function boot() {
  for (const v of await db.getAll('videos')) videos.set(v.id, v);
  const saved = await db.kvGet('session');
  if (saved) session = { ...newSession(), ...saved };
  const settings = await db.kvGet('settings');
  embedMode = MODES.includes(settings?.embedMode) ? settings.embedMode : 'cover';
  clipDevice = settings?.clipDevice === 'webgpu' ? 'webgpu' : 'wasm';
  popLevel = settings?.popLevel in POP_WEIGHTS ? settings.popLevel : 'mid';
  ui.popWeight.value = popLevel;
  kernel = KERNELS.includes(settings?.kernel) ? settings.kernel : 'rbf';
  ui.kernel.value = kernel;
  ui.embedMode.value = embedMode;
  ui.clipDevice.value = clipDevice;
  try {
    const notice = sessionStorage.getItem(NOTICE_KEY);
    if (notice) { sessionStorage.removeItem(NOTICE_KEY); showNotice(notice); }
  } catch { /* ignore */ }
  checkWebGPUOption();
  for (const e of await db.getAll(storeOf('coverEmbeddings'))) coverEmb.set(e.id, e.vec);
  for (const e of await db.getAll(storeOf('pageEmbeddings'))) pageEmb.set(e.id, e.vec);
  for (const e of await db.getAll(storeOf('allEmbeddings'))) allEmb.set(e.id, e.vec);
  buildPool();
  // The batch's file is imported even with an empty local DB: it adds candidates and vectors
  // without needing the CLIP model (local embedding only covers what the batch missed).
  const pre = await loadPrecomputed();
  const preAdded = await addPrecomputedCandidates(pre);
  const preImported = await importPrecomputed(pre);
  if (preAdded || preImported) buildPool();
  ui.query.value = session.query || '';
  setStatus(videos.size ? `候補 ${videos.size} 冊 / 埋め込み済み ${pool.size} 冊` : '「プール取得」で候補を集めてください', videos.size ? pool.size / videos.size : 0);
  if (pool.size < videos.size) startEmbedding();   // also picks up the batch's new galleries
  if (session.current.length === 4 && session.current.every(id => pool.has(id))) {
    // Resume: rebuild the posterior (for the best thumbnail / results) but keep the same four on screen.
    if (session.pairs.length) lastRound = computeRound(roundArgs());
    showRound(session.current);
  } else if (pool.size >= MIN_POOL) nextRound();
  else if (videos.size) waitForPool();
  updateHeader();
}

/** Candidate pool for the active embedding mode. A new Map each time so the PCA cache is rebuilt. */
function buildPool() {
  const broken = new Set(session.broken);
  const src = embOf(embedMode);
  pool = new Map([...src].filter(([id]) => videos.has(id) && !broken.has(id)));
}

function waitForPool() {
  ui.grid.replaceChildren();
  ui.grid.hidden = true;
  ui.actions.hidden = true;
  ui.empty.hidden = false;
  lastRound = null;
  setStatus(`${MODE_LABEL[embedMode]}の埋め込みが ${MIN_POOL} 冊たまるとラウンドを始めます（現在 ${pool.size} 冊）`);
}

/** Switch the embedding used by GPPL. Comparisons are kept: they are about galleries, not features. */
function refreshForMode() {
  buildPool();
  if (pool.size < MIN_POOL) { waitForPool(); return; }
  if (!ui.grid.hidden && session.current.length === 4 && session.current.every(id => pool.has(id))) {
    lastRound = session.pairs.length ? computeRound(roundArgs()) : null;   // same four stay on screen
  } else nextRound();
}

// The CLIP backend is fixed when the worker loads the model, so a change takes effect after a reload.
ui.clipDevice.addEventListener('change', async () => {
  clipDevice = ui.clipDevice.value;
  await saveSettings();
  location.reload();
});

ui.popWeight.addEventListener('change', async () => {
  popLevel = ui.popWeight.value;
  await saveSettings();
  if (pool.size >= MIN_POOL && !ui.grid.hidden) {
    lastRound = session.pairs.length ? computeRound(roundArgs()) : lastRound;   // same four stay on screen
    updateHeader();
  }
  setStatus(`人気の事前情報: ${ui.popWeight.selectedOptions[0].textContent}（次のラウンドから反映）`);
});

ui.kernel.addEventListener('change', async () => {
  kernel = ui.kernel.value;
  await saveSettings();
  if (pool.size >= MIN_POOL && !ui.grid.hidden && session.pairs.length) {
    lastRound = computeRound(roundArgs());   // same four stay on screen; the best / results use the new kernel
    updateHeader();
  }
  const lm = lastRound?.model?.logMarginal;
  setStatus(`${ui.kernel.selectedOptions[0].textContent}（次のラウンドから反映）${Number.isFinite(lm) ? `・周辺尤度 ${lm.toFixed(2)}（大きいほど今までの回答をよく説明）` : ''}`);
});

ui.embedMode.addEventListener('change', async () => {
  embedMode = ui.embedMode.value;
  await saveSettings();
  refreshForMode();
  if (pool.size >= MIN_POOL) setStatus(`${MODE_LABEL[embedMode]}に切り替えました（プール ${pool.size} 冊）`);
  if (embedMode === 'all') showNotice('全ページサムネ: 1冊あたり全ページをCLIPにかけるため非常に重いです。GitHub Actions の事前計算（nhentai-data ブランチ）が主で、未計算の冊はこのブラウザで少しずつ計算します。');
  startEmbedding();
  updateHeader();
});

// ---------- pool collection ----------
ui.start.addEventListener('click', async () => {
  ui.start.disabled = true;
  try {
    const query = ui.query.value.trim();
    const target = Number(ui.target.value);
    setStatus('nhentai から一覧を取得中…', 0);
    const listed = await collectPool({ target, query, onProgress: (n, page) => setStatus(`一覧取得中… ${n}/${target} 冊（${page} ページ）`, n / target) });
    // Popularity rankings: added to the pool when browsing the new list; with a search query only
    // the galleries already collected get their ranking (the rankings are not about the query).
    setStatus('人気ランキングを取得中…');
    const ranked = await collectRanking({ onProgress: (n, period) => setStatus(`人気ランキングを取得中… ${period} まで ${n} 冊`) }).catch(() => []);
    const byId = new Map(listed.map(v => [v.id, v]));
    for (const r of ranked) {
      if (byId.has(r.id)) byId.get(r.id).pop = r.pop;
      else if (!query) byId.set(r.id, r);
      else if (videos.has(r.id)) byId.set(r.id, { ...videos.get(r.id), pop: r.pop });
    }
    const items = [...byId.values()].map(v => ({ ...videos.get(v.id), ...v, pop: mergePop(videos.get(v.id)?.pop, v.pop) }));
    const fresh = items.filter(v => !videos.has(v.id));
    for (const v of items) videos.set(v.id, v);
    await db.putMany('videos', items);
    if (query !== session.query) { session.query = query; await save(); }
    const rankedIn = items.filter(v => v.pop).length;
    setStatus(`候補 ${videos.size} 冊（新規 ${fresh.length}・人気ランキング ${rankedIn} 冊）。埋め込みを開始します…`, pool.size / videos.size);
    startEmbedding();
  } catch (error) {
    setStatus(`一覧取得に失敗: ${error.message}`);
  } finally {
    ui.start.disabled = false;
  }
});

// ---------- embedding ----------
/**
 * Add the batch's galleries as candidates, so the app works without "プール取得": rankings first,
 * then the newest, at most the pool size (プール本数) per page load. Only without a search query.
 * Returns how many were added.
 */
async function addPrecomputedCandidates(data) {
  if (!data?.meta || session.query) return 0;
  const pops = new Map();
  for (const { period } of POP_PERIODS) {
    const ids = data.ranking?.[period] || [];
    ids.forEach((id, rank) => {
      const pop = { s: rankScore(period, rank, ids.length), period, rank: rank + 1, seenAt: data.ranking.fetchedAt };
      const sid = String(id);
      if (!pops.has(sid) || pops.get(sid).s < pop.s) pops.set(sid, pop);
    });
  }
  const ids = Object.keys(data.items || {}).filter(id => data.meta[id]?.thumbnail);
  ids.sort((a, b) => (pops.has(b) - pops.has(a)) || (data.items[b][0] - data.items[a][0]));
  const target = Number(ui.target.value) || 300;
  const rows = [];
  let added = 0;
  for (const id of ids) {
    const old = videos.get(id);
    if (old) {
      const pop = mergePop(old.pop, pops.get(id));
      if (pop !== old.pop) rows.push({ ...old, pop });
    } else if (added < target) {
      const v = { id, ...data.meta[id] };
      if (pops.has(id)) v.pop = pops.get(id);
      rows.push(v);
      added++;
    }
  }
  for (const v of rows) videos.set(v.id, v);
  if (rows.length) await db.putMany('videos', rows);
  return added;
}

/** Copy precomputed vectors (all modes present in the file) for candidates that lack them. Returns rows written. */
async function importPrecomputed(data) {
  const items = data?.items;
  if (!items) return 0;
  const rowsByStore = { coverEmbeddings: [], pageEmbeddings: [], allEmbeddings: [] };
  const maps = { coverEmbeddings: coverEmb, pageEmbeddings: pageEmb, allEmbeddings: allEmb };
  for (const id of videos.keys()) {
    const item = items[String(id)];
    if (!item) continue;
    for (const mode of MODES) {
      const q = item[MODE_INDEX[mode]];
      if (!q) continue;
      const store = MODE_STORE[mode];
      const map = maps[store];
      if (map.has(id)) continue;
      const vec = dequantize(q[0], q[1]);
      map.set(id, vec);
      rowsByStore[store].push({ id, vec });
      if (embedMode === mode && !session.broken.includes(id)) pool.set(id, vec);
    }
  }
  for (const [store, rows] of Object.entries(rowsByStore)) {
    if (rows.length) await db.putMany(storeOf(store), rows);
  }
  return Object.values(rowsByStore).reduce((s, r) => s + r.length, 0);
}

/** The one CLIP embedder, created on first use. */
function getClip() {
  clip ??= new Embedder({
    device: clipDevice,
    onModelProgress: p => setStatus(`CLIP モデルを読み込み中… ${p.file ?? ''} ${Math.round(p.progress ?? 0)}%`, (p.progress ?? 0) / 100),
    onReady: async (device, fallbackReason) => {
      if (device === clipDevice) { setStatus(`CLIP 準備完了（${device}）`); return; }
      // WebGPU was requested but is unavailable: vectors would differ, so switch the setting (and stores) to WASM,
      // and keep the reason visible after the reload.
      try { sessionStorage.setItem(NOTICE_KEY, `WebGPU を使えなかったため WASM に戻しました。理由: ${fallbackReason || '不明'}`); } catch { /* ignore */ }
      clipDevice = 'wasm';
      await saveSettings();
      location.reload();
    },
  });
  return clip;
}

/** Fetch image blobs through the Worker proxy (nhentai CDNs send no CORS headers). */
async function fetchThumbBlobs(paths) {
  return Promise.all(paths.map(async path => {
    const res = await fetch(imageProxyUrl(path));
    if (!res.ok) throw new Error(`image ${res.status}`);
    return res.blob();
  }));
}

/** CLIP embedding of a gallery's page thumbnails: `count` = PAGE_SAMPLE indices or 'all'. */
async function pageEmbedding(clipper, gallery, count) {
  const pages = gallery?.pages || [];
  const idx = count === 'all' ? pages.map((_, i) => i) : sampleIndices(pages.length, count);
  const paths = idx.map(i => pages[i]?.thumbnail).filter(Boolean);
  if (!paths.length) throw new Error('no page thumbnails');
  const blobs = await fetchThumbBlobs(paths.map(thumbUrl));
  const vecs = await clipper.embedBlobs(blobs);
  return meanEmbedding(vecs);
}

function startEmbedding() {
  if (embedding) return;
  embedding = true;
  const mode = embedMode;
  const clipper = getClip();
  (async () => {
    const data = await loadPrecomputed();
    const added = await addPrecomputedCandidates(data);
    const n = await importPrecomputed(data);
    if (added || n) setStatus(`事前計算から候補 ${added} 冊を追加し、埋め込みを ${n} 件読み込みました（無い冊だけこのブラウザで計算します）`, videos.size ? pool.size / videos.size : 0);
    if (n && ui.grid.hidden && pool.size >= MIN_POOL) nextRound();
    const broken = new Set(session.broken);
    const src = embOf(mode);
    const needed = v => !src.has(v.id) && !broken.has(v.id) && !failedIn[mode].has(v.id);
    const todo = [...videos.values()].filter(v => needed(v) && (v.thumbnail || v.pages?.length));
    let done = 0, failed = 0;
    const label = `${MODE_LABEL[mode]}の埋め込み中`;
    const embedOne = async v => {
      try {
        if (mode === 'cover') {
          const vec = await clipper.embedThumbnail(v.id, imageProxyUrl(v.thumbnail));
          coverEmb.set(v.id, vec);
          await db.put(storeOf('coverEmbeddings'), { id: v.id, vec });
          if (embedMode === 'cover') pool.set(v.id, vec);
        } else {
          const gallery = await galleryFor(v);
          const vec = await pageEmbedding(clipper, gallery, mode === 'all' ? 'all' : PAGE_SAMPLE);
          (mode === 'all' ? allEmb : pageEmb).set(v.id, vec);
          await db.put(storeOf(MODE_STORE[mode]), { id: v.id, vec });
          if (embedMode === mode) pool.set(v.id, vec);
          // Keep the cover vector too (the map's tags / text search use it) — one extra image.
          if (!coverEmb.has(v.id) && v.thumbnail) {
            try {
              const t = await clipper.embedThumbnail(v.id, imageProxyUrl(v.thumbnail));
              coverEmb.set(v.id, t);
              await db.put(storeOf('coverEmbeddings'), { id: v.id, vec: t });
            } catch { /* tags only */ }
          }
        }
      } catch (error) {
        failed++;
        console.debug('[gppl] embedding failed', mode, v.id, error?.message);
        failedIn[mode].add(v.id);
      } finally {
        done++;
        progress();
      }
    };
    const progress = () => {
      if (embedMode !== mode) return;   // switched away: the new mode owns the status line
      setStatus(`${label} ${done}/${todo.length}（失敗 ${failed}）・プール ${pool.size} 冊${clipper.device ? ` · ${clipper.device}` : ''}`, done / todo.length);
      if (ui.grid.hidden && pool.size >= MIN_POOL) nextRound();
    };
    let next = 0;
    await Promise.all(Array.from({ length: EMBED_CONCURRENCY[mode] }, async () => {
      while (next < todo.length && embedMode === mode) await embedOne(todo[next++]);
    }));
    embedding = false;
    if (embedMode !== mode) { startEmbedding(); return; }   // mode switched mid-way: continue for the new mode
    if (failed && pool.size < MIN_POOL) setStatus(`埋め込みに失敗しました（失敗 ${failed}）。時間をおいて再度「プール取得」を試してください。`);
    else setStatus(`候補 ${videos.size} 冊 / 埋め込み済み ${pool.size} 冊（${MODE_LABEL[mode]}）${failed ? `・失敗 ${failed}` : ''}`, 1);
  })();
}


// ---------- rounds ----------
function nextRound() {
  if (pool.size < 4) return;
  const t0 = performance.now();
  lastRound = computeRound(roundArgs());
  console.debug(`[gppl] round computed in ${(performance.now() - t0).toFixed(0)} ms, kernel=${kernel}, pairs=${session.pairs.length}, ell=${lastRound.model?.ell?.toFixed(3)}, logMarginal=${lastRound.model?.logMarginal?.toFixed(2)}`);
  session.current = lastRound.selection;
  save();
  showRound(session.current);
  updateHeader();
}

function showRound(ids) {
  order = [];
  skipped = new Set();
  ui.empty.hidden = true;
  ui.grid.hidden = false;
  ui.actions.hidden = false;
  ui.grid.replaceChildren(...ids.map((id, i) => makeCell(id, i)));
  syncRanks();
}

function makeCell(id, index) {
  const v = videos.get(id);
  const cell = document.createElement('div');
  cell.className = 'cell';
  cell.dataset.id = id;
  const keepBest = index === 0 && session.round > 0 && session.pairs.length > 0;
  cell.innerHTML = `
    ${keepBest ? '<span class="tag">暫定1位</span>' : ''}
    <img class="page-view" alt="">
    <div class="rank" hidden></div>
    <div class="page-bar"><button class="pg prev" type="button" title="前のページ (Z / ←)">‹</button><span class="page-num"></span><button class="pg next" type="button" title="次のページ (X / →)">›</button></div>
    <div class="label"><span class="key">${index + 1}</span><span class="title"></span>${v?.pop ? '<span class="pop"></span>' : ''}
      <button class="read" type="button" title="全画面で2ページずつ読む">読書</button><button class="exclude" type="button" title="この漫画は評価しない (Q)">評価しない</button><a target="_blank" rel="noopener">Open ↗</a></div>
    <div class="excluded-mark">評価しない<small>クリック / Q で戻す</small></div>`;
  cell.querySelector('.title').textContent = v?.title ?? id;
  if (v?.pop) { const b = cell.querySelector('.pop'); b.textContent = `🔥${POP_LABELS[v.pop.period] || v.pop.period} ${v.pop.rank}位`; b.title = `nhentai の人気ランキング（${POP_LABELS[v.pop.period] || v.pop.period}）で ${v.pop.rank} 位`; }
  const link = cell.querySelector('a');
  link.href = v?.pageUrl ?? '#';
  link.addEventListener('click', e => e.stopPropagation());
  for (const [cls, delta] of [['prev', -1], ['next', 1]]) {
    cell.querySelector(`.pg.${cls}`).addEventListener('click', e => { e.stopPropagation(); turnPage(id, delta); });
  }
  cell.querySelector('.page-bar').addEventListener('click', e => e.stopPropagation());
  cell.querySelector('.read').addEventListener('click', e => { e.stopPropagation(); openReader(id); });
  cell.querySelector('.exclude').addEventListener('click', e => { e.stopPropagation(); toggleExclude(id); });
  cell.addEventListener('click', () => (skipped.has(id) ? toggleExclude(id) : toggleRank(id)));
  cell.addEventListener('pointerdown', () => setActive(index));
  cell.classList.toggle('active', index === activeIndex);
  loadPage(cell, v, index);
  return cell;
}

/** Show the gallery's current page; fetch the detail lazily on first view. */
async function loadPage(cell, v, index) {
  const img = cell.querySelector('.page-view');
  const num = cell.querySelector('.page-num');
  const showError = () => {
    if (!cell.isConnected || cell.querySelector('.err')) return;
    const err = document.createElement('div');
    err.className = 'err';
    err.innerHTML = '<span>ページを読み込めませんでした</span><span class="err-actions"><button type="button" class="replace">差し替え</button><button type="button" class="skip">評価しない</button></span>';
    err.querySelector('.replace').addEventListener('click', e => { e.stopPropagation(); replaceSlot(index); });
    err.querySelector('.skip').addEventListener('click', e => { e.stopPropagation(); toggleExclude(v.id); });
    cell.append(err);
  };
  if (!v) { showError(); return; }
  try {
    const gallery = await galleryFor(v);
    if (!cell.isConnected) return;
    const pages = gallery?.pages || [];
    if (!pages.length) throw new Error('no pages');
    v.pages = pages;
    v.numPages = gallery.numPages ?? pages.length;
    db.put('videos', v).catch(() => {});
    renderPage(cell, v);
  } catch (error) {
    console.debug('[gppl] gallery detail failed', v.id, error?.message);
    // Fall back to the cover thumbnail so the cell is still useful.
    if (v.thumbnail) { img.src = v.thumbnail; num.textContent = ''; }
    img.onerror = showError;
  }
}

function renderPage(cell, v) {
  const pages = v.pages || [];
  if (!pages.length) return;
  const pos = Math.max(0, Math.min(pages.length - 1, pagePos.get(v.id) || 0));
  pagePos.set(v.id, pos);
  const p = pages[pos];
  cell.querySelector('.page-num').textContent = `${pos + 1} / ${pages.length}`;
  const img = cell.querySelector('.page-view');
  img.onerror = () => { /* keep the previous page rather than blanking the cell */ };
  img.src = imageUrl(p.path);
  // Warm the HTTP cache for neighbouring pages so turning feels instant.
  for (const d of [-1, 1, 2]) {
    const q = pages[pos + d];
    if (q) { const pre = new Image(); pre.src = imageUrl(q.path); }
  }
}

/** Turn one gallery's page (or all four with `all`). */
async function turnPage(id, delta, all = false) {
  const ids = all ? [...ui.grid.querySelectorAll('.cell')].map(c => c.dataset.id) : [id];
  for (const cid of ids) {
    const v = videos.get(cid);
    const cell = ui.grid.querySelector(`.cell[data-id="${cid}"]`);
    if (!v || !cell) continue;
    if (!v.pages?.length) {
      try {
        const gallery = await galleryFor(v);
        if (gallery?.pages?.length) { v.pages = gallery.pages; v.numPages = gallery.numPages ?? gallery.pages.length; db.put('videos', v).catch(() => {}); }
      } catch { continue; }
      if (!v.pages?.length) continue;
    }
    const pos = Math.max(0, Math.min(v.pages.length - 1, (pagePos.get(cid) || 0) + delta));
    pagePos.set(cid, pos);
    renderPage(cell, v);
  }
}

// ---------- fullscreen reader: 2 pages per spread (RTL manga: right = earlier page) ----------
const reader = { el: $('reader'), left: $('reader-left'), right: $('reader-right'), title: $('reader-title'), num: $('reader-num'), quality: $('reader-quality'), prev: $('reader-prev'), next: $('reader-next'), pagePrev: $('reader-page-prev'), pageNext: $('reader-page-next'), close: $('reader-close'), id: null };
let readerPos = 0;
const readerImg = p => reader.quality.value === 'full' || !p.thumbnail ? imageUrl(p.path) : thumbUrl(p.thumbnail);

async function openReader(id) {
  const v = videos.get(id);
  if (!v) return;
  if (!v.pages?.length) {
    try {
      const gallery = await galleryFor(v);
      if (gallery?.pages?.length) { v.pages = gallery.pages; v.numPages = gallery.numPages ?? gallery.pages.length; db.put('videos', v).catch(() => {}); }
    } catch { /* fall through to the error status */ }
  }
  if (!v.pages?.length) { setStatus('ページ情報を取得できませんでした'); return; }
  reader.id = id;
  readerPos = Math.max(0, Math.min(v.pages.length - 1, pagePos.get(id) || 0));
  reader.title.textContent = v.title ?? String(id);
  reader.el.hidden = false;
  renderReader();
}

function renderReader() {
  const v = videos.get(reader.id);
  if (!v?.pages?.length) return;
  const pages = v.pages, n = pages.length;
  readerPos = Math.max(0, Math.min(n - 1, readerPos));
  // Right page is the earlier one (manga reads right-to-left); the left page may not exist.
  const hasLeft = readerPos + 1 < n;
  reader.right.hidden = false;
  reader.right.src = readerImg(pages[readerPos]);
  if (hasLeft) { reader.left.hidden = false; reader.left.src = readerImg(pages[readerPos + 1]); }
  else reader.left.hidden = true;
  const last = hasLeft ? readerPos + 2 : readerPos + 1;
  reader.num.textContent = `${readerPos + 1}–${Math.min(last, n)} / ${n}`;
  reader.prev.disabled = readerPos === 0;
  reader.next.disabled = !hasLeft;
  reader.pagePrev.disabled = readerPos === 0;
  reader.pageNext.disabled = readerPos >= n - 1;
  // Preload the next two spreads and the previous spread (same quality as on screen).
  for (const d of [-2, -1, 2, 3, 4, 5]) {
    const q = pages[readerPos + d];
    if (q) { const pre = new Image(); pre.src = readerImg(q); }
  }
}

function turnReader(delta) {
  const v = videos.get(reader.id);
  if (!v?.pages?.length) return;
  const n = v.pages.length;
  const next = Math.max(0, Math.min(n - 1, readerPos + delta * 2));
  if (next === readerPos) return;
  readerPos = next;
  pagePos.set(reader.id, readerPos);
  renderReader();
  // Keep the grid cell in sync (it shows the right-hand page of the spread).
  const cell = ui.grid.querySelector(`.cell[data-id="${reader.id}"]`);
  if (cell) renderPage(cell, v);
}

function closeReader() {
  reader.el.hidden = true;
  reader.id = null;
}

/** Step exactly one page — realigns the spread when it is off by one. */
function turnSingle(delta) {
  const v = videos.get(reader.id);
  if (!v?.pages?.length) return;
  const n = v.pages.length;
  const next = Math.max(0, Math.min(n - 1, readerPos + delta));
  if (next === readerPos) return;
  readerPos = next;
  pagePos.set(reader.id, readerPos);
  renderReader();
  const cell = ui.grid.querySelector(`.cell[data-id="${reader.id}"]`);
  if (cell) renderPage(cell, v);
}

reader.prev.addEventListener('click', () => turnReader(-1));
reader.next.addEventListener('click', () => turnReader(1));
reader.pagePrev.addEventListener('click', () => turnSingle(-1));
reader.pageNext.addEventListener('click', () => turnSingle(1));
reader.quality.addEventListener('change', renderReader);
reader.close.addEventListener('click', closeReader);

/** Drop a broken gallery from the pool and fill its slot with the next-best candidate. */
async function replaceSlot(index) {
  const id = session.current[index];
  session.broken.push(id);
  pool.delete(id);
  const res = computeRound(roundArgs(new Set([...session.shown, ...session.current])));
  const replacement = res.selection.find(x => !session.current.includes(x));
  if (!replacement) return;
  session.current[index] = replacement;
  order = order.filter(x => x !== id);
  skipped.delete(id);
  await save();
  ui.grid.children[index].replaceWith(makeCell(replacement, index));
  syncRanks();
}

/** Galleries on screen that still need a rank. */
const rateable = () => session.current.filter(id => !skipped.has(id));

/** Once all but one are ranked, the last one is implied. */
function fillImplied() {
  const ids = rateable();
  if (ids.length >= 2 && order.length === ids.length - 1) order.push(ids.find(x => !order.includes(x)));
}

function toggleRank(id) {
  if (skipped.has(id)) return;
  const at = order.indexOf(id);
  if (at >= 0) order = order.slice(0, at);   // un-ranking also clears the ranks after it
  else if (order.length < rateable().length) order.push(id);
  fillImplied();
  syncRanks();
}

/** Leave one gallery out of this round's ranking. It will not be shown again. */
function toggleExclude(id) {
  if (!session.current.includes(id)) return;
  // If the ranking was complete, its last entry was implied, not clicked: drop it before re-evaluating.
  const prevNeed = rateable().length;
  if (prevNeed >= 2 && order.length === prevNeed) order = order.slice(0, -1);
  if (skipped.has(id)) skipped.delete(id); else skipped.add(id);
  order = order.filter(x => !skipped.has(x));
  fillImplied();
  syncRanks();
}

function syncRanks() {
  for (const cell of ui.grid.children) {
    const r = order.indexOf(cell.dataset.id);
    const badge = cell.querySelector('.rank');
    badge.hidden = r < 0;
    badge.textContent = r >= 0 ? String(r + 1) : '';
    cell.classList.toggle('ranked', r >= 0);
    cell.classList.toggle('excluded', skipped.has(cell.dataset.id));
  }
  const need = rateable().length;
  // With 0–1 galleries left to rate there is nothing to compare; submitting just moves on.
  ui.submit.disabled = need >= 2 && order.length !== need;
}

/**
 * While the next round is being computed: show it at once, and ignore further clicks / Enter
 * (a second submit would record the same ranking twice).
 */
let busy = false;
const nextFrame = () => new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)));
async function whileBusy(label, work) {
  if (busy) return;
  busy = true;
  const text = ui.submit.textContent;
  ui.submit.disabled = true; ui.skip.disabled = true; ui.undo.disabled = true;
  ui.submit.textContent = label;
  ui.grid.classList.add('busy');
  setStatus(`${label}（次の4冊を選んでいます）`);
  try {
    await nextFrame();                 // let the button and the dimmed grid paint before the heavy work
    await work();
  } finally {
    ui.submit.textContent = text;
    ui.skip.disabled = false; ui.undo.disabled = false;
    ui.grid.classList.remove('busy');
    busy = false;
    syncRanks();
  }
}
function submit() {
  if (ui.submit.disabled || busy) return;
  return whileBusy('計算中…', submitNow);
}
async function submitNow() {
  const wasBest = lastRound?.best ?? (session.pairs.length ? session.current[0] : null);
  if (order.length >= 2) session.pairs.push(...rankingToPairs(order));
  session.shown = [...new Set([...session.shown, ...session.current])];
  session.excluded = [...new Set([...session.excluded, ...skipped])];
  session.streak = wasBest && order[0] === wasBest ? session.streak + 1 : 0;
  session.round++;
  session.beta = nextBeta(session.beta);
  await save();
  nextRound();
  setStatus(`ラウンド ${session.round} · 比較 ${session.pairs.length} 件`);
  if (session.streak >= STREAK_TO_FINISH) showResults(true);
}
function skip() {
  if (busy) return;
  return whileBusy('入れ替え中…', skipNow);
}
async function skipNow() {
  session.shown = [...new Set([...session.shown, ...session.current])];
  session.excluded = [...new Set([...session.excluded, ...skipped])];
  session.round++;
  await save();
  nextRound();
}

function updateHeader() {
  ui.round.textContent = `ラウンド ${session.round}${session.streak ? ` · 連続1位 ${session.streak}` : ''}`;
  const best = lastRound?.best ? videos.get(lastRound.best) : null;
  ui.bestThumb.hidden = !best?.thumbnail;
  if (best?.thumbnail) { ui.bestThumb.src = best.thumbnail; ui.bestThumb.title = `暫定1位: ${best.title}`; }
}

function showResults(converged = false) {
  if (!lastRound?.mu) { setStatus('まだ結果がありません。1ラウンド以上回答してください。'); return; }
  ui.resultsTitle.textContent = converged ? `収束しました — あなたのお気に入り Top 10` : 'あなたのお気に入り Top 10（暫定）';
  const excluded = new Set(session.excluded);
  const ids = topSeen(lastRound.mu, new Set(session.shown.filter(id => !excluded.has(id))), 10);
  ui.resultsList.replaceChildren(...ids.map(id => {
    const v = videos.get(id);
    const li = document.createElement('li');
    li.innerHTML = '<img alt=""><span class="t"></span><span class="s"></span><a target="_blank" rel="noopener">Open ↗</a>';
    li.querySelector('img').src = v?.thumbnail ?? '';
    li.querySelector('.t').textContent = v?.title ?? id;
    li.querySelector('.s').textContent = `μ ${lastRound.mu.get(id).toFixed(2)} ± ${lastRound.sigma.get(id).toFixed(2)}${v?.pop ? ` · ${popLabel(v.pop)}` : ''}`;
    li.querySelector('a').href = v?.pageUrl ?? '#';
    return li;
  }));
  ui.results.hidden = false;
}

// ---------- controls ----------
ui.submit.addEventListener('click', submit);
ui.skip.addEventListener('click', skip);
ui.undo.addEventListener('click', () => {
  const need = rateable().length;
  order = need >= 2 && order.length === need ? order.slice(0, need - 2) : order.slice(0, -1);
  syncRanks();
});
ui.showResults.addEventListener('click', () => showResults(false));
ui.closeResults.addEventListener('click', () => { ui.results.hidden = true; });
ui.reset.addEventListener('click', async () => {
  if (!confirm('学習した好み（比較履歴）をリセットしますか？\n候補プールと埋め込みは残ります。')) return;
  session = { ...newSession(), query: session.query };
  lastRound = null;
  await save();
  nextRound();
  updateHeader();
});

// Page-turn keys: Z/X, W/S or ←/→ on the focused cell, Shift for all four.
const PAGE_KEYS = { z: -1, w: -1, arrowleft: -1, x: 1, s: 1, arrowright: 1 };

document.addEventListener('keydown', e => {
  if (e.altKey || e.ctrlKey || e.metaKey) return;
  const t = e.target;
  if ((t instanceof HTMLInputElement && t.type !== 'range') || t instanceof HTMLSelectElement || t instanceof HTMLTextAreaElement) return;
  if (!ui.help.hidden) { if (e.key === 'Escape' || e.key === '?') ui.help.hidden = true; e.preventDefault(); return; }
  if (!ui.results.hidden) { if (e.key === 'Escape') ui.results.hidden = true; return; }
  if (!reader.el.hidden) {
    // RTL manga: "next" moves leftward, so ArrowLeft advances.
    if (e.key === 'Escape') closeReader();
    else if (e.key === 'ArrowLeft') turnReader(1);
    else if (e.key === 'ArrowRight') turnReader(-1);
    else if (e.key === '.') turnSingle(1);
    else if (e.key === ',') turnSingle(-1);
    else return;
    e.preventDefault();
    return;
  }
  if (e.key === '?') { ui.help.hidden = false; e.preventDefault(); return; }
  if (ui.grid.hidden) return;
  // Keep keys from also "clicking" whichever button has focus.
  if (document.activeElement instanceof HTMLButtonElement || t instanceof HTMLInputElement) document.activeElement.blur();
  const key = e.key.toLowerCase();
  if (e.key === 'Tab') { moveFocus('tab', e.shiftKey); e.preventDefault(); return; }
  const pageDelta = PAGE_KEYS[key];
  if (pageDelta !== undefined) {
    const id = session.current[activeIndex];
    if (id) turnPage(id, pageDelta, e.shiftKey);
    e.preventDefault();
    return;
  }
  const digit = /^Digit([1-4])$/.exec(e.code)?.[1];
  if (digit && session.current[digit - 1]) { toggleRank(session.current[digit - 1]); e.preventDefault(); return; }
  if (['a', 'd'].includes(key)) { moveFocus(key); e.preventDefault(); return; }
  if (key === 'q') { const id = session.current[activeIndex]; if (id) toggleExclude(id); e.preventDefault(); return; }
  if (e.key === 'Enter') { submit(); e.preventDefault(); return; }
  if (e.key === 'Backspace') { ui.undo.click(); e.preventDefault(); return; }
});

/** Move focus in the 1×4 grid: A/D by direction, Tab / Shift+Tab cyclically. */
function moveFocus(key, reverse = false) {
  const n = ui.grid.children.length, cols = 4;
  const col = activeIndex % cols;
  let next = activeIndex;
  if (key === 'tab') next = (activeIndex + (reverse ? -1 : 1) + n) % n;
  else if (key === 'a' && col > 0) next -= 1;
  else if (key === 'd' && col < cols - 1 && activeIndex + 1 < n) next += 1;
  setActive(next);
}

function setActive(index) {
  activeIndex = index;
  [...ui.grid.children].forEach((c, i) => c.classList.toggle('active', i === index));
}

ui.helpButton.addEventListener('click', () => { ui.help.hidden = false; });
ui.help.addEventListener('click', e => { if (e.target === ui.help || e.target.closest('.close')) ui.help.hidden = true; });

boot().catch(error => setStatus(`起動エラー: ${error.message}`));
