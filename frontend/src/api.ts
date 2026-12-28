import { inBrowser, request } from './backend'
import type { Asset, Doc, ExportFormat, FontInfo, ObjectChange, ObjectResult, PageObject, Point, Quad, RecentDoc, Region, Sample, Style, Typography } from './types'

export class ApiError extends Error {
  /** Set when the PDF lacks letters and this full font could be used instead. */
  font?: { family: string; style: string; same: boolean }
  constructor(message: string, readonly status: number) {
    super(message)
  }
}

export const isAbort = (error: unknown) => (error as { name?: string } | null)?.name === 'AbortError'

async function send(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers)
  if (init.method && init.method !== 'GET') headers.set('X-GlyphEdit', '1')
  const reading = !init.method || init.method === 'GET'
  for (let attempt = 0; ; attempt++) {
    const limit = timeLimit(init.signal, inBrowser ? 0 : LIMIT)
    try {
      const response = await request(path, { ...init, headers, signal: limit.signal })
      // Reading twice is harmless, so short interruptions go unnoticed. Changes are never resent.
      if (reading && RESTARTING.has(response.status) && attempt < RETRIES) {
        await pause(attempt, init.signal)
        continue
      }
      if (!response.ok) {
        const copy = response.clone()
        const failed = new ApiError(await detail(response), response.status)
        failed.font = (await copy.json().catch(() => null))?.font
        throw failed
      }
      return response
    } catch (error) {
      if (error instanceof ApiError) throw error
      if (limit.expired()) throw new ApiError('This is taking too long. Your saved edits are safe. Try again.', 0)
      if (isAbort(error)) throw error
      if (inBrowser) throw new ApiError((error as Error).message, 0)
      if (reading && attempt < RETRIES) {
        await pause(attempt, init.signal)
        continue
      }
      throw new ApiError(
        navigator.onLine === false
          ? 'You are offline. Your saved edits are safe. Reconnect, then try again.'
          : 'Cannot reach GlyphEdit. Your saved edits are safe. Check that it is running, then try again.', 0)
    } finally {
      limit.clear()
    }
  }
}

const LIMIT = 240_000
const RETRIES = 2
/** A proxy's answers while the server starts again. */
const RESTARTING = new Set([502, 504])

function timeLimit(outer: AbortSignal | null | undefined, ms: number) {
  if (!ms) return { signal: outer ?? undefined, expired: () => false, clear: () => undefined }
  const controller = new AbortController()
  let late = false
  const stop = () => controller.abort(outer?.reason)
  if (outer?.aborted) stop()
  outer?.addEventListener('abort', stop)
  const timer = setTimeout(() => {
    late = true
    controller.abort()
  }, ms)
  return {
    signal: controller.signal,
    expired: () => late,
    clear() {
      clearTimeout(timer)
      outer?.removeEventListener('abort', stop)
    },
  }
}

async function pause(attempt: number, signal?: AbortSignal | null) {
  await new Promise((resolve) => setTimeout(resolve, 400 * 3 ** attempt))
  signal?.throwIfAborted()
}

async function detail(response: Response): Promise<string> {
  if (response.status === 401 && !response.headers.get('Content-Type')?.includes('json'))
    return 'You have been signed out. Reload the page to sign in. Your saved edits are safe.'
  const fallback = response.status >= 500
    ? 'GlyphEdit is restarting or overloaded. Your saved edits are safe. Try again in a moment.'
    : `Request failed (${response.status}).`
  try {
    const text = await response.text()
    try {
      const value = JSON.parse(text).detail
      if (typeof value === 'string') return value
      if (Array.isArray(value)) return value.map((v) => v?.msg ?? String(v)).join(' ')
    } catch {
      if (text && !text.startsWith('<') && response.status < 500) return text.slice(0, 300)
    }
  } catch {
    /* body unreadable */
  }
  return fallback
}

const json = async <T>(path: string, init?: RequestInit) => (await send(path, init)).json() as Promise<T>
const post = (body: unknown, signal?: AbortSignal): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
  signal,
})

const doc = (id: string) => `/api/documents/${encodeURIComponent(id)}`
const page = (id: string, n: number) => `${doc(id)}/pages/${n}`
const region = (id: string, n: number, rid: string) => `${page(id, n)}/regions/${encodeURIComponent(rid)}`

/** The static site has every font face as a file of its own. */
export const fontUrl = (fontId: string) =>
  inBrowser ? `engine/faces/${encodeURIComponent(fontId)}.woff2` : `/api/fonts/${encodeURIComponent(fontId)}/file`
export const provenanceUrl = (id: string) => `${doc(id)}/provenance`
export const imageUrl = (id: string, n: number, version: string, original = false) =>
  `${page(id, n)}/image?v=${encodeURIComponent(version)}${original ? '&original=1' : ''}`

/** A small picture of a page. */
export const thumbUrl = (id: string, n: number, version: string) => `${imageUrl(id, n, version)}&width=160`

/** The page as an export shows it, with the visible label if wanted. */
export const previewUrl = (id: string, n: number, version: string, label: boolean) =>
  `${imageUrl(id, n, version)}${label ? '&label=1' : ''}`

const object = (id: string, n: number, oid: string) => `${page(id, n)}/objects/${encodeURIComponent(oid)}`
/** The page with one picture left out, to show while it is being moved. */
export const withoutUrl = (id: string, n: number, version: string, oid: string) =>
  `${imageUrl(id, n, version)}&without=${encodeURIComponent(oid)}`
/** The whole source picture. `key` changes with the picture, so browsers may cache it. */
export const sourceUrl = (id: string, o: Pick<PageObject, 'id' | 'page' | 'asset' | 'digest'>, size: number) =>
  o.asset
    ? assetUrl(id, o.asset, size)
    : `${object(id, o.page, o.id)}/source?size=${size}&v=${o.digest ?? 'scan'}`
export const assetUrl = (id: string, asset: string, size: number) => `${doc(id)}/assets/${asset}?size=${size}`
export const extractUrl = (id: string, n: number, oid: string) => `${object(id, n, oid)}/extract`
export const zipUrl = (id: string) => `${doc(id)}/images.zip`

export type NewObject =
  | { kind: 'image'; quad: Quad; asset: string; fit?: 'contain' | 'cover' | 'stretch' }
  | { kind: 'copy'; copy_of: [number, string]; quad?: Quad }
  | { kind: 'drawing'; points: Point[]; color: string; width: number; opacity: number }
  | { kind: 'region'; quad: Quad }

export interface PreviewResult {
  blob: Blob
  box: { x: number; y: number; w: number; h: number }
  overflow: boolean
  reused: number
}

export interface EditBody {
  region_id: string
  text: string
  quad?: Quad
  style?: Style
  stand_in?: boolean
}

/** Reads the file name from a Content-Disposition header, preferring the UTF-8 form. */
export function dispositionName(header: string | null, fallback: string): string {
  if (!header) return fallback
  const extended = /filename\*\s*=\s*(?:UTF-8'')?([^;]+)/i.exec(header)
  if (extended) {
    try {
      return decodeURIComponent(extended[1].trim().replace(/^"|"$/g, ''))
    } catch {
      /* fall through to the plain form */
    }
  }
  const plain = /filename\s*=\s*(?:"([^"]*)"|([^;]+))/i.exec(header)
  return (plain?.[1] ?? plain?.[2])?.trim() || fallback
}

export function saveFile(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}

/** Whether the phone or computer can pass this file on, for example to Files or Mail. */
export function shareable(file: File): boolean {
  try {
    return typeof navigator.canShare === 'function' && navigator.canShare({ files: [file] })
  } catch {
    return false
  }
}

export const api = {
  health: () => json<{ ok: boolean; hosted?: boolean }>('/api/health'),
  samples: () => json<Sample[]>('/api/samples'),
  openSample: (id: string) => json<Doc>(`/api/samples/${encodeURIComponent(id)}`, { method: 'POST' }),
  documents: () => json<RecentDoc[]>('/api/documents'),
  upload(file: File, password?: string) {
    const body = new FormData()
    body.append('file', file)
    if (password !== undefined) body.append('password', password)
    return json<Doc>('/api/documents', { method: 'POST', body })
  },
  document: (id: string) => json<Doc>(doc(id)),
  remove: (id: string) => json<{ ok: boolean }>(doc(id), { method: 'DELETE' }),
  detect: (id: string, n: number, signal?: AbortSignal) =>
    json<{ regions: Region[]; doc: Doc }>(`${page(id, n)}/detect`, { method: 'POST', signal }),
  typography: (id: string, n: number, rid: string, signal?: AbortSignal) =>
    json<Typography>(`${region(id, n, rid)}/typography`, { signal }),
  fonts: () => json<FontInfo[]>('/api/fonts'),
  async preview(id: string, n: number, body: Required<Omit<EditBody, 'stand_in'>>, signal?: AbortSignal): Promise<PreviewResult> {
    const response = await send(`${page(id, n)}/preview`, post(body, signal))
    const [x, y, w, h] = (response.headers.get('X-Patch-Box') ?? '').split(',').map(Number)
    if (![x, y, w, h].every(Number.isFinite)) throw new ApiError('The preview came back without a position.', 500)
    return {
      blob: await response.blob(),
      box: { x, y, w, h },
      overflow: response.headers.get('X-Overflow') === '1',
      reused: Number(response.headers.get('X-Reused') ?? 0) || 0,
    }
  },
  edit: (id: string, n: number, body: EditBody) => json<Doc>(`${page(id, n)}/edits`, post(body)),
  restore: (id: string, n: number, rid: string) =>
    json<Doc>(`${page(id, n)}/edits/${encodeURIComponent(rid)}`, { method: 'DELETE' }),
  editMany: (id: string, edits: (EditBody & { page: number })[], label: string) =>
    json<Doc>(`${doc(id)}/batch`, post({ edits, label })),
  reset: (id: string, n?: number) => json<Doc>(`${doc(id)}/reset${n === undefined ? '' : `?page=${n}`}`, { method: 'POST' }),
  correct: (id: string, n: number, rid: string, text: string) =>
    json<{ regions: Region[]; doc: Doc }>(`${region(id, n, rid)}/text`, { ...post({ text }), method: 'PUT' }),
  annotate: (id: string, n: number, rid: string, text: string) =>
    json<Doc>(`${region(id, n, rid)}/note`, { ...post({ text }), method: 'PUT' }),
  undo: (id: string) => json<Doc>(`${doc(id)}/undo`, { method: 'POST' }),
  redo: (id: string) => json<Doc>(`${doc(id)}/redo`, { method: 'POST' }),
  objects: (id: string, n: number, signal?: AbortSignal) => json<PageObject[]>(`${page(id, n)}/objects`, { signal }),
  addObject: (id: string, n: number, body: NewObject) => json<ObjectResult>(`${page(id, n)}/objects`, post(body)),
  changeObject: (id: string, n: number, oid: string, body: ObjectChange) =>
    json<ObjectResult>(object(id, n, oid), { ...post(body), method: 'PUT' }),
  resetObject: (id: string, n: number, oid: string) => json<ObjectResult>(object(id, n, oid), { method: 'DELETE' }),
  images: (id: string, signal?: AbortSignal) =>
    json<{ images: PageObject[]; pending: number[] }>(`${doc(id)}/images`, { signal }),
  addAsset(id: string, file: Blob, name: string) {
    const body = new FormData()
    body.append('file', file, name)
    return json<Asset>(`${doc(id)}/assets`, { method: 'POST', body })
  },
  /** Fetch a file and hand it to the browser as a download. */
  async download(url: string, fallback: string) {
    const response = await send(url)
    saveFile(await response.blob(), dispositionName(response.headers.get('Content-Disposition'), fallback))
  },
  async export(id: string, body: { format: ExportFormat; page: number; quality: number; label: boolean; searchable: boolean }) {
    const response = await send(`${doc(id)}/export`, post(body))
    const fallback = `glyphedit.${body.format === 'jpeg' ? 'jpg' : body.format}`
    return {
      blob: await response.blob(),
      filename: dispositionName(response.headers.get('Content-Disposition'), fallback),
    }
  },
}
