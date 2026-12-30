// Duas funções: põe os cabeçalhos COOP/COEP que os threads do WebAssembly exigem (um host estático não manda
// cabeçalhos) e guarda o app no aparelho para abrir offline depois do primeiro uso.
const VERSION = "v1";
const SHELL = ["./", "index.html", "app.js", "worker.js", "helper.js", "manifest.webmanifest",
  "icon-192.png", "icon-512.png", "icon-512-maskable.png"];

function coi(res) {
  if (res.status === 0) return res;  // opaca: como veio
  const h = new Headers(res.headers);
  h.set("Cross-Origin-Opener-Policy", "same-origin");
  h.set("Cross-Origin-Embedder-Policy", "require-corp");
  h.set("Cross-Origin-Resource-Policy", "cross-origin");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

self.addEventListener("install", ev => ev.waitUntil((async () => {
  const c = await caches.open(VERSION);
  await Promise.all(SHELL.map(async u => {
    try { const r = await fetch(new Request(u, { cache: "reload" })); if (r.ok) await c.put(u, coi(r.clone())); } catch (e) {}
  }));
  await self.skipWaiting();
})()));

self.addEventListener("activate", ev => ev.waitUntil((async () => {
  for (const k of await caches.keys()) if (k !== VERSION) await caches.delete(k);
  await self.clients.claim();
})()));

self.addEventListener("fetch", ev => {
  const r = ev.request;
  if (r.method !== "GET") return;
  if (r.cache === "only-if-cached" && r.mode !== "same-origin") return;
  ev.respondWith((async () => {
    const cache = await caches.open(VERSION);
    const hit = await cache.match(r, { ignoreSearch: r.mode === "navigate" });
    if (hit) return hit;
    let res;
    try { res = await fetch(r); }
    catch (err) {
      if (r.mode === "navigate") { const home = await cache.match("index.html"); if (home) return home; }
      throw err;
    }
    if (res.ok && (res.type === "basic" || res.type === "cors")) cache.put(r, coi(res.clone())).catch(() => {});
    return coi(res);
  })());
});
