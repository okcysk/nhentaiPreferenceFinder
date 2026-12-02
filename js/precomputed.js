// Embeddings precomputed by GitHub Actions (tools/nhentai-batch/embed.mjs), published on the
// orphan branch `nhentai-data`. One JSON file:
//   items: { [id]: [addedAt, cover?[s,b64], pages?[s,b64], all?[s,b64]] }
//          cover = CLIP of the cover thumbnail, pages = mean of up to 8 page thumbnails,
//          all = mean of every page thumbnail (int8 + scale, L2-normalised → 512-D)
//   meta:  { [id]: {title, pageUrl, thumbnail, numPages, numFavorites} }
//   ranking: { fetchedAt, "today": [ids], "week": [...], "month": [...], "all": [...] }
//   clipText: { [caption]: [scale, b64] }   default tag captions, so the map need not load the text model
//   layout: { [mode]: { ids, tsne, pca, pop, perplexity, iters, at } }   per-mode 2-D coords + popularity
// The vectors are CLIP q8 (transformers.js 3.5.1), matching the browser's WASM backend; the WebGPU
// (fp32) backend computes its own vectors.
export const NHENTAI_DATA_URL = new URLSearchParams(location.search).get('nhentaiData')   // ?nhentaiData=… for testing
  || 'https://raw.githubusercontent.com/okcysk/nhentaiPreferenceFinder/nhentai-data/nhentai.json';

let pending = null;
/** The file (or null when unavailable), fetched once per page. Prefers nhentai.json.gz
 *  (DecompressionStream('gzip')); falls back to the plain JSON. */
export const loadPrecomputed = () => pending ??= (async () => {
  try {
    const r = await fetch(NHENTAI_DATA_URL.replace(/\.json$/, '.json.gz'), { cache: 'no-cache' });
    if (r.ok && r.body) {
      const text = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).text();
      return JSON.parse(text);
    }
  } catch { /* no .gz or no DecompressionStream — try the plain file */ }
  const r = await fetch(NHENTAI_DATA_URL, { cache: 'no-cache' });
  return r.ok ? r.json() : null;
})().catch(() => null);

/** int8 + scale → L2-normalised Float32Array */
export function dequantize(scale, b64) {
  const q = new Int8Array(Uint8Array.from(atob(b64), c => c.charCodeAt(0)).buffer);
  const vec = Float32Array.from(q, x => x * scale);
  let n = 0; for (const x of vec) n += x * x; n = Math.sqrt(n) || 1;
  for (let i = 0; i < vec.length; i++) vec[i] /= n;
  return vec;
}
