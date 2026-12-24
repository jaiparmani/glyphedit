import { useSyncExternalStore } from 'react'
import { api, imageUrl, isAbort, type PreviewResult } from '../api'
import type { View } from '../geometry'
import type { Doc, FontInfo, Level, Point, Quad, Region, Style, Typography } from '../types'
import { loadImage } from './images'
import { Latest } from './latest'
import { resolveTarget } from './regions'
import { isDirty, startSession, type Session } from './session'

export interface Patch {
  image: ImageBitmap
  box: PreviewResult['box']
  overflow: boolean
  reused: number
}

export interface State {
  doc: Doc | null
  page: number
  regions: Region[]
  detecting: boolean
  detectFailed: boolean
  /** What is being waited for, if anything. */
  busy: string | null
  error: string | null
  level: Level
  outlines: boolean
  session: Session | null
  typography: Typography | null
  measuring: boolean
  patch: Patch | null
  previewing: boolean
  fonts: FontInfo[]
  adjust: boolean
  perspective: boolean
  compare: boolean
  view: View
  /** Asks the canvas to bring a region into view. */
  reveal: { quad: Quad; n: number } | null
}

const initial: State = {
  doc: null, page: 0, regions: [], detecting: false, detectFailed: false, busy: null, error: null,
  level: 'line', outlines: true, session: null, typography: null, measuring: false, patch: null,
  previewing: false, fonts: [], adjust: false, perspective: false, compare: false,
  view: { scale: 1, x: 0, y: 0 }, reveal: null,
}

const message = (error: unknown) => (error instanceof Error ? error.message : String(error))
const hashFor = (id: string) => `#doc=${encodeURIComponent(id)}`
export const hashDocument = (hash: string) => {
  const found = /^#doc=([^&]+)/.exec(hash)
  return found ? decodeURIComponent(found[1]) : null
}

export function createStore() {
  let state = initial
  const listeners = new Set<() => void>()
  const get = () => state
  const set = (change: Partial<State>) => {
    state = { ...state, ...change }
    listeners.forEach((l) => l())
  }

  const preview = new Latest<{ result: PreviewResult; image: ImageBitmap }>(80)
  const typographyCache = new Map<string, Typography>()
  let detectAbort: AbortController | undefined
  let typographyAbort: AbortController | undefined
  /** Bumped by every document change, so late responses cannot undo newer ones. */
  let epoch = 0
  /** Writes run one at a time. */
  let queue: Promise<unknown> = Promise.resolve()
  let fontsRequested = false
  let opening = 0
  let saving: Promise<boolean> | null = null

  const fail = (error: unknown) => {
    if (!isAbort(error)) set({ error: message(error) })
  }

  function closeSession() {
    preview.cancel()
    typographyAbort?.abort()
    set({ session: null, typography: null, measuring: false, patch: null, previewing: false, adjust: false, perspective: false })
  }

  function loadFonts() {
    if (fontsRequested) return
    fontsRequested = true
    api.fonts().then(
      (fonts) => set({ fonts }),
      (error) => {
        fontsRequested = false
        fail(error)
      },
    )
  }

  async function detect() {
    const { doc, page } = get()
    if (!doc) return
    detectAbort?.abort()
    const controller = (detectAbort = new AbortController())
    const started = epoch
    set({ detecting: true, detectFailed: false })
    try {
      const result = await api.detect(doc.id, page, controller.signal)
      if (controller.signal.aborted) return
      set({ regions: result.regions, detecting: false, ...(epoch === started ? { doc: result.doc } : {}) })
    } catch (error) {
      if (controller.signal.aborted) return
      set({ detecting: false, detectFailed: true })
      fail(error)
    }
  }

  /** Show a changed document once its page image is ready, so nothing flashes. */
  async function adopt(next: Doc) {
    epoch++
    const before = get()
    const page = Math.min(before.page, next.pages.length - 1)
    const target = next.pages[page]
    await loadImage(imageUrl(next.id, page, target.version)).catch(fail)
    if (get().doc?.id !== next.id || get().page !== before.page) {
      if (get().doc?.id === next.id) set({ doc: next })
      return
    }
    const stale = before.doc?.pages[page]?.version !== target.version
    set({ doc: next, page })
    // Exact PDF text gets new region ids whenever the page changes.
    if (stale && target.mode === 'exact') {
      set({ regions: [] })
      void detect()
    }
  }

  function write(label: string, action: (doc: Doc) => Promise<Doc>): Promise<boolean> {
    const run = async () => {
      const doc = get().doc
      if (!doc) return false
      set({ busy: label, error: null })
      try {
        const next = await action(doc)
        if (get().doc?.id !== doc.id) return false
        await adopt(next)
        return true
      } catch (error) {
        fail(error)
        return false
      } finally {
        set({ busy: null })
      }
    }
    const result = queue.then(run)
    queue = result
    return result
  }

  function schedulePreview() {
    const { doc, page, session, patch } = get()
    if (!doc || !session || !session.style || session.region.mode === 'exact' || !isDirty(session)) {
      preview.cancel()
      if (patch || get().previewing) set({ patch: null, previewing: false })
      return
    }
    const body = { region_id: session.region.id, text: session.text, quad: session.quad, style: session.style }
    set({ previewing: true })
    preview.schedule(
      async (signal) => {
        const result = await api.preview(doc.id, page, body, signal)
        return { result, image: await createImageBitmap(result.blob) }
      },
      ({ result, image }) =>
        set({
          patch: { image, box: result.box, overflow: result.overflow, reused: result.reused },
          previewing: false,
          error: null,
        }),
      (error) => {
        set({ previewing: false })
        fail(error)
      },
    )
  }

  async function measure(session: Session) {
    const { doc, page } = get()
    if (!doc || session.region.mode !== 'image') return
    loadFonts()
    typographyAbort?.abort()
    const controller = (typographyAbort = new AbortController())
    const key = `${doc.id}/${page}/${session.region.id}`
    set({ measuring: true, typography: null })
    try {
      const typography = typographyCache.get(key) ?? (await api.typography(doc.id, page, session.region.id, controller.signal))
      typographyCache.set(key, typography)
      const current = get().session
      if (controller.signal.aborted || current?.region.id !== session.region.id) return
      const next = current.style
        ? current
        : { ...current, style: typography.style, base: { ...current.base, style: typography.style } }
      set({ typography, measuring: false, session: next })
      schedulePreview()
    } catch (error) {
      if (controller.signal.aborted) return
      set({ measuring: false })
      fail(error)
    }
  }

  /** Save the open edit if it changed. Resolves false if it could not be saved. */
  function commit(): Promise<boolean> {
    // A second request while saving must not write the same change twice.
    saving ??= save().finally(() => {
      saving = null
    })
    return saving
  }

  async function save(): Promise<boolean> {
    const session = get().session
    if (!session) {
      await queue
      return true
    }
    if (!isDirty(session) || get().doc?.blocked) {
      closeSession()
      await queue
      return true
    }
    preview.cancel()
    set({ previewing: false })
    const page = get().page
    const exact = session.region.mode === 'exact'
    const saved = await write('Saving your change…', async (doc) => {
      const next = await api.edit(doc.id, page, {
        region_id: session.region.id,
        text: session.text,
        ...(exact ? {} : { quad: session.quad, ...(session.style ? { style: session.style } : {}) }),
      })
      // Keep the preview on screen until the saved page has loaded.
      const target = next.pages[page]
      await loadImage(imageUrl(next.id, page, target.version)).catch(() => undefined)
      if (get().session?.region.id === session.region.id) closeSession()
      return next
    })
    // The preview may be behind what was typed, so bring it up to date again.
    if (!saved) schedulePreview()
    return saved
  }

  async function select(regionId: string, at?: Point, reveal = false): Promise<void> {
    const { regions, doc, page, session, busy } = get()
    if (!doc || doc.blocked || busy) return
    const byId = new Map(regions.map((r) => [r.id, r]))
    const clicked = byId.get(regionId)
    if (!clicked) return
    const edits = doc.edits.filter((e) => e.page === page)
    const id = resolveTarget(clicked, byId, edits, at)
    if (session?.region.id === id) return
    if (!(await commit())) return
    const now = get()
    if (now.doc?.id !== doc.id || now.page !== page || now.session) return
    const region = now.regions.find((r) => r.id === id) ?? now.regions.find((r) => r.id === regionId)
    if (!region) return
    const next = startSession(region, now.doc.edits.find((e) => e.page === page && e.region_id === region.id))
    set({
      session: next,
      typography: null,
      patch: null,
      error: null,
      ...(reveal ? { reveal: { quad: next.quad, n: (now.reveal?.n ?? 0) + 1 } } : {}),
    })
    void measure(next)
  }

  function change(values: { text?: string; quad?: Quad; style?: Style }) {
    const session = get().session
    if (!session || get().busy) return
    set({ session: { ...session, ...values } })
    schedulePreview()
  }

  function show(doc: Doc) {
    epoch++
    closeSession()
    detectAbort?.abort()
    typographyCache.clear()
    set({ doc, page: 0, regions: [], error: null, compare: false, reveal: null })
    history.replaceState(null, '', hashFor(doc.id))
    void detect()
  }

  async function open(label: string, load: () => Promise<Doc>) {
    if (!(await commit())) return
    const ticket = ++opening
    set({ busy: label, error: null })
    try {
      const doc = await load()
      if (ticket === opening) show(doc)
    } catch (error) {
      if (ticket === opening) fail(error)
    } finally {
      if (ticket === opening) set({ busy: null })
    }
  }

  return {
    get,
    set,
    subscribe(listener: () => void) {
      listeners.add(listener)
      return () => void listeners.delete(listener)
    },
    detect,
    commit,
    select,
    change,
    fail,
    cancel: closeSession,
    openFile: (file: File) => open('Opening your file…', () => api.upload(file)),
    openSample: (id: string) => open('Opening the sample…', () => api.openSample(id)),
    openId: (id: string) => open('Opening…', () => api.document(id)),
    async close() {
      if (!(await commit())) return
      opening++
      epoch++
      detectAbort?.abort()
      set({ doc: null, page: 0, regions: [], detecting: false, busy: null, error: null })
      history.replaceState(null, '', location.pathname + location.search)
    },
    async setPage(page: number) {
      const doc = get().doc
      if (!doc || page < 0 || page >= doc.pages.length || page === get().page) return
      if (!(await commit()) || get().doc?.id !== doc.id) return
      closeSession()
      set({ page, regions: [], reveal: null })
      void detect()
    },
    async setLevel(level: Level) {
      if (!(await commit())) return
      set({ level })
    },
    async undo() {
      if (!(await commit())) return
      if (get().doc?.can_undo) await write('Undoing…', (doc) => api.undo(doc.id))
    },
    async redo() {
      if (!(await commit())) return
      if (get().doc?.can_redo) await write('Redoing…', (doc) => api.redo(doc.id))
    },
    async restore(regionId: string) {
      const page = get().page
      closeSession()
      await write('Restoring the original…', (doc) => api.restore(doc.id, page, regionId))
    },
  }
}

export type Store = ReturnType<typeof createStore>
export const store = createStore()

export function useStore<T>(select: (state: State) => T): T {
  return useSyncExternalStore(store.subscribe, () => select(store.get()))
}
