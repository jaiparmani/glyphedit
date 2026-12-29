// Lets text recognition use several processor cores. Browsers allow that only to pages sent with
// two headers, which GitHub Pages can not set, so they are added here. Registered by
// frontend/src/threads.ts, and only on computers without a usable graphics card.
const HEADERS = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' }
const home = new URL(self.registration.scope).pathname
const ours = new Set(['', 'index.html', 'worker.js', 'reader.js'].map((name) => home + name))

self.addEventListener('install', () => self.skipWaiting())
self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()))
self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url)
  if (url.origin !== self.location.origin || !ours.has(url.pathname)) return
  event.respondWith(fetch(event.request).then((response) => {
    if (!response.ok) return response
    const headers = new Headers(response.headers)
    for (const [name, value] of Object.entries(HEADERS)) headers.set(name, value)
    return new Response(response.body, { status: response.status, statusText: response.statusText, headers })
  }))
})
