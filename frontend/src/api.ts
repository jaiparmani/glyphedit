import { inBrowser, request } from './backend'
import type { Doc, ExportFormat, FontInfo, Quad, RecentDoc, Region, Sample, Style, Typography } from './types'

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message)
  }
}

export const isAbort = (error: unknown) => (error as { name?: string } | null)?.name === 'AbortError'

async function send(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers)
  if (init.method && init.method !== 'GET') headers.set('X-GlyphEdit', '1')
  let response: Response
  try {
    response = await request(path, { ...init, headers })
  } catch (error) {
    if (isAbort(error)) throw error
    if (inBrowser) throw new ApiError((error as Error).message, 0)
    throw new ApiError('Cannot reach GlyphEdit. Check that it is still running.', 0)
  }
  if (!response.ok) throw new ApiError(await detail(response), response.status)
  return response
}

async function detail(response: Response): Promise<string> {
  const fallback = `Request failed (${response.status}).`
  try {
    const text = await response.text()
    try {
      const value = JSON.parse(text).detail
      if (typeof value === 'string') return value
      if (Array.isArray(value)) return value.map((v) => v?.msg ?? String(v)).join(' ')
    } catch {
      if (text && !text.startsWith('<')) return text.slice(0, 300)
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

export const api = {
  samples: () => json<Sample[]>('/api/samples'),
  openSample: (id: string) => json<Doc>(`/api/samples/${encodeURIComponent(id)}`, { method: 'POST' }),
  documents: () => json<RecentDoc[]>('/api/documents'),
  upload(file: File) {
    const body = new FormData()
    body.append('file', file)
    return json<Doc>('/api/documents', { method: 'POST', body })
  },
  document: (id: string) => json<Doc>(doc(id)),
  remove: (id: string) => json<{ ok: boolean }>(doc(id), { method: 'DELETE' }),
  detect: (id: string, n: number, signal?: AbortSignal) =>
    json<{ regions: Region[]; doc: Doc }>(`${page(id, n)}/detect`, { method: 'POST', signal }),
  typography: (id: string, n: number, rid: string, signal?: AbortSignal) =>
    json<Typography>(`${region(id, n, rid)}/typography`, { signal }),
  fonts: () => json<FontInfo[]>('/api/fonts'),
  async preview(id: string, n: number, body: Required<EditBody>, signal?: AbortSignal): Promise<PreviewResult> {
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
  undo: (id: string) => json<Doc>(`${doc(id)}/undo`, { method: 'POST' }),
  redo: (id: string) => json<Doc>(`${doc(id)}/redo`, { method: 'POST' }),
  async export(id: string, body: { format: ExportFormat; page: number; quality: number; label: boolean }) {
    const response = await send(`${doc(id)}/export`, post(body))
    const fallback = `glyphedit.${body.format === 'jpeg' ? 'jpg' : body.format}`
    return {
      blob: await response.blob(),
      filename: dispositionName(response.headers.get('Content-Disposition'), fallback),
    }
  },
}
