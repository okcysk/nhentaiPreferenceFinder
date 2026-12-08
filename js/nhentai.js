// nhentai.net helpers shared by the page and the batch script.
// Image paths from the API are relative ("galleries/{media_id}/1t.webp"); the generic
// hosts t.nhentai.net (thumbnails) and i.nhentai.net (full pages) serve them.

export const BASE_QUERY = 'language:japanese -tag:yaoi -tag:"males only" -tag:"sole male" -tag:torture -tag:omorashi';

/** The fixed filter plus an optional user query (ANDed by nhentai's search syntax). */
export function buildSearchQuery(q = '') {
  const extra = String(q || '').trim();
  return extra ? `${BASE_QUERY} ${extra}` : BASE_QUERY;
}

const abs = (base, path) => /^https?:/.test(path || '') ? path : `${base}/${(path || '').replace(/^\/+/, '')}`;

export const thumbUrl = path => abs('https://t.nhentai.net', path);
export const imageUrl = path => abs('https://i.nhentai.net', path);
export const galleryPageUrl = id => `https://nhentai.net/g/${id}/`;

/**
 * Indices (0-based into a pages array) of `count` thumbnails spread evenly over `numPages`.
 * Fewer pages than `count` → every page. Centres of equal segments, like the old frame sampler.
 */
export function sampleIndices(numPages, count = 8) {
  const n = Math.max(0, Math.floor(numPages) || 0);
  const k = Math.min(count, n);
  const out = new Set();
  for (let i = 0; i < k; i++) out.add(Math.min(n - 1, Math.floor(n * (i + 0.5) / k)));
  return [...out].sort((a, b) => a - b);
}

/** Average L2-normalised vectors and re-normalise. */
export function meanEmbedding(vectors) {
  const out = new Float32Array(vectors[0].length);
  for (const v of vectors) for (let i = 0; i < out.length; i++) out[i] += v[i];
  let n = 0; for (const x of out) n += x * x;
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < out.length; i++) out[i] /= n;
  return out;
}
