import { inBrowser, isSmall } from './backend'

const TRIED = 'glyphedit-threads'

/** Whether the browser offers a real graphics card, not one simulated by the processor. */
async function hasGraphics(): Promise<boolean> {
  type Adapter = { isFallbackAdapter?: boolean; info?: { isFallbackAdapter?: boolean } }
  const gpu = (navigator as { gpu?: { requestAdapter(): Promise<Adapter | null> } }).gpu
  const adapter = await gpu?.requestAdapter().catch(() => null)
  return !!adapter && !(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter)
}

/**
 * Without a graphics card, reading a page takes four times as long on one core as on four.
 * Using several needs a service worker and one reload, which happens only while `idle`.
 */
export async function startThreads(idle: () => boolean) {
  if (!inBrowser || isSmall || window.crossOriginIsolated || !navigator.serviceWorker) return
  try {
    if (sessionStorage.getItem(TRIED) || (await hasGraphics())) return
    await navigator.serviceWorker.register('isolate.js')
    await navigator.serviceWorker.ready
    if (!idle()) return // The next visit will have it
    sessionStorage.setItem(TRIED, '1')
    location.reload()
  } catch {
    /* Private windows may not allow this. Everything works without it, only slower. */
  }
}
