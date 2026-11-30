// Cloudflare Worker that reads nhentai.net for this site (worker/ in this folder).
// Local development: index.html?api=http://localhost:8787 (after `wrangler dev` in worker/)
window.GPPL_API_BASE = new URLSearchParams(location.search).get('api')
  || "https://nhentai-gppl.spankbangquadplayer.workers.dev";
// Release version, shown in the header. Bump on every update — each part stays a single digit:
// patch 0-9 rolls into minor, minor 0-9 rolls into major (0.0.9 → 0.1.0 → … → 0.9.9 → 1.0.0).
window.GPPL_VERSION = '0.0.7';
