/* Keeps the whole app on the tablet, so it opens with no internet. */
importScripts('files.js');
const CACHE = 'shell-' + VERSION;
self.addEventListener('install', e => e.waitUntil((async () => {
  await (await caches.open(CACHE)).addAll(SHELL.map(u => new Request(u, {cache:'reload'})));
  await self.skipWaiting();
})()));
self.addEventListener('activate', e => e.waitUntil((async () => {
  const keep = new Set(BIG.map(f => new URL(f[0], self.registration.scope).href)), big = await caches.open(BIG_CACHE);
  for(const k of await caches.keys()) if(k.startsWith('shell-') && k !== CACHE) await caches.delete(k);
  for(const r of await big.keys()) if(!keep.has(r.url)) await big.delete(r);
  await self.clients.claim();
})()));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if(e.request.method !== 'GET' || !u.href.startsWith(self.registration.scope)) return;
  e.respondWith((async () => {
    const home = e.request.mode === 'navigate' && (u.href.split(/[?#]/)[0] === self.registration.scope || u.pathname.endsWith('/index.html'));
    const r = await caches.match(home ? self.registration.scope : e.request, {ignoreSearch:true}) || await fetch(e.request);
    const h = new Headers(r.headers);            // these three let the browser use several processor cores
    h.set('Cross-Origin-Opener-Policy', 'same-origin'); h.set('Cross-Origin-Embedder-Policy', 'require-corp'); h.set('Cross-Origin-Resource-Policy', 'same-origin');
    return new Response(r.body, {status:r.status, statusText:r.statusText, headers:h});
  })());
});
