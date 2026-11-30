// Cloudflare Worker that reads nhentai.net for this site (worker/ in this folder).
// Local development: index.html?api=http://localhost:8787 (after `wrangler dev` in worker/)
window.GPPL_API_BASE = new URLSearchParams(location.search).get('api')
  || "https://nhentai-gppl.spankbangquadplayer.workers.dev";
