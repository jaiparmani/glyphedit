/** Download with progress. Large files are kept in the browser's own cache between visits. */
async function download(url, onShare) {
  const store = await caches.open('glyphedit').catch(() => null)
  const saved = await store?.match(url).catch(() => null)
  if (saved) return new Uint8Array(await saved.arrayBuffer())
  const response = await fetch(url)
  if (!response.ok) throw Error(`Could not download ${url} (${response.status}).`)
  const total = Number(response.headers.get('Content-Length')) || 0
  const encoded = response.headers.get('Content-Encoding')
  const parts = []
  let size = 0
  for (const reader = response.body.getReader(); ;) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value)
    size += value.length
    if (total && !encoded) onShare?.(size / total)
  }
  const data = new Uint8Array(size)
  for (let at = 0; parts.length;) {
    const part = parts.shift()
    data.set(part, at)
    at += part.length
  }
  if (store) {
    // Forget the same file from older builds.
    const plain = new URL(url).pathname
    for (const old of await store.keys()) if (new URL(old.url).pathname === plain) await store.delete(old)
    await store.put(url, new Response(data)).catch(() => {})
  }
  return data
}
