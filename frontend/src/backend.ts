/** Sends API requests to the local server or, on the static site, to an engine in this browser. */
const meta = typeof document === 'undefined' ? null : document.querySelector<HTMLMetaElement>('meta[name="engine"]')
export const inBrowser = meta?.content === 'browser'

/** Phones and tablets close a page that uses much memory, so the engine takes less there. */
export const isSmall = typeof matchMedia !== 'undefined' && matchMedia('(pointer: coarse)').matches

export interface EngineState {
  progress: { text: string; share: number | null } | null
  /** False when documents are lost with the tab. Null until known. */
  persistent: boolean | null
  warning: string | null
}

let state: EngineState = { progress: null, persistent: null, warning: null }
const listeners = new Set<() => void>()
export const engine = {
  get: () => state,
  subscribe(listener: () => void) {
    listeners.add(listener)
    return () => void listeners.delete(listener)
  },
}
const update = (change: Partial<EngineState>) => {
  state = { ...state, ...change }
  listeners.forEach((listener) => listener())
}

interface Reply {
  id?: number
  status: number
  headers: [string, string][]
  body: ArrayBuffer
  error?: string
  progress?: { text: string | null; share: number | null }
  persistent?: boolean
  warning?: string
}

const waiting = new Map<number, { resolve: (r: Response) => void; reject: (e: Error) => void }>()
let worker: Worker | null = null
let last = 0

function connect(): Worker {
  if (worker) return worker
  worker = new Worker(new URL(`worker.js?v=${meta?.dataset.version ?? ''}${isSmall ? '&small=1' : ''}`, document.baseURI))
  worker.onmessage = ({ data }: MessageEvent<Reply>) => {
    if (data.progress) {
      const { text, share } = data.progress
      update({ progress: text === null ? null : { text, share } })
    }
    if (data.persistent !== undefined) update({ persistent: data.persistent })
    if (data.warning) update({ warning: data.warning })
    const request = data.id === undefined ? undefined : waiting.get(data.id)
    if (!request) return
    waiting.delete(data.id!)
    if (data.error) request.reject(new Error(data.error))
    else request.resolve(new Response(data.status === 204 ? null : data.body, { status: data.status, headers: data.headers }))
  }
  worker.onerror = () => {
    // Usually out of memory. A new engine starts with the next request.
    worker?.terminate()
    worker = null
    update({ progress: null })
    for (const request of waiting.values()) request.reject(new Error('The editor engine stopped. Try again.'))
    waiting.clear()
  }
  return worker
}

export async function request(path: string, init: RequestInit = {}): Promise<Response> {
  if (!inBrowser) return fetch(path, init)
  const { signal, ...rest } = init
  signal?.throwIfAborted()
  const packed = new Request(new URL(path, document.baseURI), rest)
  const body = await packed.arrayBuffer()
  signal?.throwIfAborted()
  const id = ++last
  return new Promise((resolve, reject) => {
    waiting.set(id, { resolve, reject })
    signal?.addEventListener('abort', () => {
      if (!waiting.delete(id)) return
      worker?.postMessage({ cancel: id })
      reject(signal.reason)
    }, { once: true })
    connect().postMessage({ id, method: packed.method, path, headers: [...packed.headers], body }, [body])
  })
}

/** An address the page can load a response from. Release it when it is no longer needed. */
export async function address(path: string): Promise<{ url: string; release: () => void }> {
  if (!inBrowser) return { url: path, release: () => undefined }
  const response = await request(path)
  if (!response.ok) throw new Error('The file could not be read.')
  const url = URL.createObjectURL(await response.blob())
  return { url, release: () => URL.revokeObjectURL(url) }
}
