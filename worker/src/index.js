// Cloudflare Worker fronting the nhentai.net API v2 for nhentaiGPPLWeb.
// A web page cannot call nhentai.net directly (no CORS headers), so all JSON goes through here,
// and image files (*.nhentai.net) are proxied with CORS so the browser can feed them to CLIP.
//
//   GET /search?q=&page=&sort=    → { items, page, sort, numPages, total, auth }
//   GET /gallery/{id}             → { gallery, auth }
//   GET /favorites                → { items, auth }   (requires NHENTAI_API_KEY; the key owner's favorites)
//   GET /image?src=               → proxied image (Access-Control-Allow-Origin: *)
//
// Optional secret: NHENTAI_API_KEY (wrangler secret put NHENTAI_API_KEY) raises the API rate limits
// (search 10→20/min, gallery 20→45/min per IP) and is sent as `Authorization: Key ...`.

const API = 'https://nhentai.net/api/v2';
// Always applied: only Japanese galleries, excluding the male-only categories the user asked to skip.
const BASE_QUERY = 'language:japanese -tag:yaoi -tag:"males only" -tag:"sole male" -tag:torture -tag:omorashi';
const SORTS = new Set(['date', 'popular', 'popular-today', 'popular-week', 'popular-month']);
const UA = 'nhentaiGPPLWeb/1.0';

const CORS = { 'access-control-allow-origin': '*', 'access-control-allow-methods': 'GET, OPTIONS', 'access-control-allow-headers': '*' };

const json = (data, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { 'content-type': 'application/json; charset=utf-8', ...CORS } });

function upstreamHeaders(env) {
  const h = { 'user-agent': UA, accept: 'application/json' };
  if (env.NHENTAI_API_KEY) h.authorization = `Key ${env.NHENTAI_API_KEY}`;
  return h;
}

async function upstream(path, env) {
  const res = await fetch(`${API}${path}`, { headers: upstreamHeaders(env), cf: { cacheTtl: 0 } });
  const text = await res.text();
  let data = null;
  try { data = JSON.parse(text); } catch { /* not JSON */ }
  if (!res.ok || data?.error) {
    const err = new Error(data?.error || `nhentai HTTP ${res.status}`);
    err.status = res.status === 404 ? 404 : 502;
    throw err;
  }
  return data;
}

const pickTitle = g => g.japanese_title || g.english_title || g.title?.pretty || `#${g.id}`;

function normalizeSearchItem(g) {
  return {
    id: g.id,
    mediaId: g.media_id,
    title: pickTitle(g),
    pageUrl: `https://nhentai.net/g/${g.id}/`,
    thumbnail: g.thumbnail,               // path like galleries/{media_id}/thumb.webp
    numPages: g.num_pages,
    numFavorites: g.num_favorites,
    tagIds: g.tag_ids || [],
    blacklisted: !!g.blacklisted,
  };
}

function normalizeGallery(g) {
  return {
    id: g.id,
    mediaId: g.media_id,
    title: g.title?.english || g.title?.pretty || '',
    prettyTitle: g.title?.pretty || '',
    pageUrl: `https://nhentai.net/g/${g.id}/`,
    thumbnail: g.thumbnail?.path,
    cover: g.cover?.path,
    scanlator: g.scanlator || '',
    uploadDate: g.upload_date,
    numPages: g.num_pages,
    numFavorites: g.num_favorites,
    tags: (g.tags || []).map(t => ({ id: t.id, type: t.type, name: t.name, slug: t.slug })),
    pages: (g.pages || []).map(p => ({
      number: p.number, path: p.path, width: p.width, height: p.height,
      thumbnail: p.thumbnail, thumbnailWidth: p.thumbnail_width, thumbnailHeight: p.thumbnail_height,
    })),
  };
}

async function handleSearch(url, env) {
  const q = (url.searchParams.get('q') || '').trim();
  const page = Math.max(1, Math.min(100, Number(url.searchParams.get('page')) || 1));
  const sort = SORTS.has(url.searchParams.get('sort')) ? url.searchParams.get('sort') : 'date';
  const query = q ? `${BASE_QUERY} ${q}` : BASE_QUERY;
  const data = await upstream(`/search?query=${encodeURIComponent(query)}&sort=${encodeURIComponent(sort)}&page=${page}`, env);
  const items = (data.result || []).filter(g => !g.blacklisted).map(normalizeSearchItem);
  return json({
    query, page, sort,
    numPages: data.num_pages, total: data.total, perPage: data.per_page,
    items, auth: env.NHENTAI_API_KEY ? 'key' : 'anon',
  });
}

async function handleGallery(id, env) {
  if (!/^\d+$/.test(id)) return json({ error: 'bad id' }, 400);
  const data = await upstream(`/galleries/${id}`, env);
  return json({ gallery: normalizeGallery(data), auth: env.NHENTAI_API_KEY ? 'key' : 'anon' });
}

// The API key is user-scoped, so /favorites returns that account's favorites (needs the key).
async function handleFavorites(env) {
  if (!env.NHENTAI_API_KEY) return json({ error: 'favorites require an API key' }, 401);
  const items = [];
  for (let page = 1; page <= 10; page++) {
    const data = await upstream(`/favorites?per_page=100&page=${page}`, env);
    for (const g of data.result || []) {
      if (g.blacklisted || !g.thumbnail) continue;
      items.push({
        id: g.id,
        title: g.japanese_title || g.english_title || `#${g.id}`,
        pageUrl: `https://nhentai.net/g/${g.id}/`,
        thumbnail: g.thumbnail,
        numPages: g.num_pages,
        numFavorites: g.num_favorites,
      });
    }
    if (page >= (data.num_pages || 1)) break;
    await new Promise(r => setTimeout(r, 1500));
  }
  return json({ items, auth: 'key' });
}

// Only nhentai image CDNs may be proxied (prevents the Worker becoming an open proxy).
const IMAGE_HOST = /^(t|i)(\d)?\.nhentai\.net$/;

async function handleImage(url) {
  let src;
  try { src = new URL(url.searchParams.get('src') || ''); } catch { return json({ error: 'bad src' }, 400); }
  if (src.protocol !== 'https:' || !IMAGE_HOST.test(src.hostname)) return json({ error: 'host not allowed' }, 400);
  const res = await fetch(src.toString(), {
    headers: { 'user-agent': UA, accept: 'image/*' },
    cf: { cacheEverything: true, cacheTtl: 86400 },
  });
  if (!res.ok || !res.body) return json({ error: `image HTTP ${res.status}` }, res.status === 404 ? 404 : 502);
  const type = res.headers.get('content-type') || 'application/octet-stream';
  return new Response(res.body, {
    headers: {
      'content-type': type,
      'content-length': res.headers.get('content-length') || '',
      'cache-control': 'public, max-age=86400',
      ...CORS,
    },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === 'OPTIONS') return new Response(null, { headers: CORS });
    try {
      if (url.pathname === '/search') return await handleSearch(url, env);
      const m = url.pathname.match(/^\/gallery\/(\d+)\/?$/);
      if (m) return await handleGallery(m[1], env);
      if (url.pathname === '/favorites') return await handleFavorites(env);
      if (url.pathname === '/image') return await handleImage(url);
      return json({ error: 'not found' }, 404);
    } catch (error) {
      return json({ error: String(error?.message || error) }, error?.status || 502);
    }
  },
};
