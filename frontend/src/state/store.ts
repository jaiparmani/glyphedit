import { useSyncExternalStore } from 'react'
import { ApiError, api, imageUrl, isAbort, type NewObject, type PreviewResult } from '../api'
import { bounds, moveQuad, toPage, type View } from '../geometry'
import type { Doc, Fit, FontInfo, Level, ObjectResult, PageObject, Point, Quad, Region, Style, Typography } from '../types'
import { inBrowser, isSmall } from '../backend'
import { countPixels, isShowable } from './files'
import { loadImage } from './images'
import { Latest } from './latest'
import { center, placeNew, type Draft, type Guide } from './objects'
import { resolveTarget } from './regions'
import type { Hit } from './replace'
import { isDirty, startSession, type Session } from './session'

export interface Patch {
  image: ImageBitmap
  box: PreviewResult['box']
  overflow: boolean
  reused: number
}

export type EditMode = 'select' | 'text' | 'image' | 'add' | 'draw' | 'pan'

export interface State {
  doc: Doc | null
  page: number
  regions: Region[]
  detecting: boolean
  detectFailed: boolean
  /** What is being waited for, if anything. */
  busy: string | null
  /** The chosen picture, shown until the editor has its own copy ready. */
  peek: { url: string | null; name: string } | null
  error: string | null
  /** Does again what just failed, when that makes sense. */
  retry: (() => void) | null
  /** What the retry button says, when it does something other than try again. */
  retryLabel: string | null
  level: Level
  outlines: boolean
  session: Session | null
  /** The selected text is being typed in, not only selected. */
  editing: boolean
  typography: Typography | null
  measuring: boolean
  patch: Patch | null
  previewing: boolean
  fonts: FontInfo[]
  /** Runs on a server elsewhere, so files leave this device. */
  hosted: boolean
  adjust: boolean
  perspective: boolean
  compare: boolean
  view: View
  /** Asks the canvas to bring a region into view. */
  reveal: { quad: Quad; n: number } | null

  mode: EditMode
  /** Pictures and drawings on this page. */
  objects: PageObject[]
  findingObjects: boolean
  selected: string | null
  draft: Draft | null
  cropping: boolean
  /** Dragging out an area that detection missed. */
  marking: boolean
  /** Keep proportions when dragging corners. */
  aspect: boolean
  snap: boolean
  guides: Guide[]
  pen: { color: string; width: number; opacity: number }
  tab: 'edit' | 'images'
  /** Pictures in the whole document, for the Images panel. */
  images: PageObject[]
  /** Scanned pages not searched for pictures yet. */
  pendingPages: number[]
  scanning: { done: number; total: number } | null
  /** A PDF waiting for its password. */
  locked: { file: File; wrong: boolean } | null
}

const initial: State = {
  doc: null, page: 0, regions: [], detecting: false, detectFailed: false, busy: null, peek: null, error: null, retry: null, retryLabel: null,
  level: 'line', outlines: true, session: null, editing: false, typography: null, measuring: false, patch: null,
  previewing: false, fonts: [], hosted: false, adjust: false, perspective: false, compare: false,
  view: { scale: 1, x: 0, y: 0 }, reveal: null,
  mode: 'select', objects: [], findingObjects: false, selected: null, draft: null, cropping: false, marking: false,
  aspect: true, snap: true, guides: [], pen: { color: '#d22f27', width: 3, opacity: 1 },
  tab: 'edit', images: [], pendingPages: [], scanning: null, locked: null,
}
const NOTHING_SELECTED = { selected: null, draft: null, cropping: false, guides: [] } satisfies Partial<State>

const message = (error: unknown) => (error instanceof Error ? error.message : String(error))
const hashFor = (id: string, page = 0) => `#doc=${encodeURIComponent(id)}${page ? `&page=${page + 1}` : ''}`
export const hashPage = (hash: string) => Math.max(0, Number(/&page=(\d+)/.exec(hash)?.[1] ?? 1) - 1)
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
  let objectsAbort: AbortController | undefined
  let imagesAbort: AbortController | undefined

  const fail = (error: unknown, retry: (() => void) | null = null) => {
    if (!isAbort(error)) set({ error: message(error), retry, retryLabel: null })
  }

  function closeSession() {
    preview.cancel()
    typographyAbort?.abort()
    set({ session: null, editing: false, typography: null, measuring: false, patch: null, previewing: false, adjust: false, perspective: false })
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
      // Asked for again from the page itself, where the button is.
      set({ detecting: false, detectFailed: true })
      fail(error)
    }
  }

  async function loadObjects() {
    const { doc, page } = get()
    if (!doc) return
    objectsAbort?.abort()
    const controller = (objectsAbort = new AbortController())
    set({ findingObjects: true })
    try {
      const objects = await api.objects(doc.id, page, controller.signal)
      if (controller.signal.aborted) return
      const { selected } = get()
      set({
        objects, findingObjects: false,
        ...(selected && !objects.some((o) => o.id === selected && o.visible) ? NOTHING_SELECTED : {}),
      })
    } catch (error) {
      if (controller.signal.aborted) return
      set({ findingObjects: false })
      fail(error)
    }
  }

  /** Refresh the document-wide list. It covers scanned pages only once they were searched. */
  async function loadImages() {
    const doc = get().doc
    if (!doc) return
    try {
      const { images, pending } = await api.images(doc.id)
      if (get().doc?.id === doc.id) set({ images, pendingPages: pending })
    } catch (error) {
      fail(error)
    }
  }

  /** Show a changed document once its page image is ready, so nothing flashes. */
  async function adopt(next: Doc, objects?: PageObject[]) {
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
    set({ doc: next, page, ...(objects ? { objects } : {}) })
    if (get().tab === 'images') void loadImages()
    if (objects) return
    if (stale) void loadObjects()
    // Exact PDF text gets new region ids whenever the page changes.
    if (stale && target.mode === 'exact') {
      set({ regions: [] })
      void detect()
    }
  }

  function write(label: string, action: (doc: Doc) => Promise<Doc | ObjectResult>): Promise<boolean> {
    const run = async () => {
      const doc = get().doc
      if (!doc) return false
      set({ busy: label, error: null, retry: null })
      try {
        const next = await action(doc)
        if (get().doc?.id !== doc.id) return false
        await ('doc' in next ? adopt(next.doc, next.objects) : adopt(next))
        return true
      } catch (error) {
        // An open edit stays open, so saving it again is always possible.
        fail(error, get().session ? () => void commit() : null)
        const font = error instanceof ApiError ? error.font : undefined
        if (font && get().session)
          set({ retry: () => void commit(true), retryLabel: `Use ${font.family} ${font.style}` })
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
          error: null, retry: null,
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
      fail(error, () => {
        const now = get().session
        if (now?.region.id === session.region.id) void measure(now)
      })
    }
  }

  /** Save the open edit if it changed. Resolves false if it could not be saved. */
  function commit(standIn = false): Promise<boolean> {
    // A second request while saving must not write the same change twice.
    saving ??= save(standIn).finally(() => {
      saving = null
    })
    return saving
  }

  async function save(standIn: boolean): Promise<boolean> {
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
        ...(standIn ? { stand_in: true } : {}),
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

  async function select(regionId: string, at?: Point, reveal = false, edit = false): Promise<void> {
    const { regions, doc, page, session, busy } = get()
    if (!doc || busy) return
    const byId = new Map(regions.map((r) => [r.id, r]))
    const clicked = byId.get(regionId)
    if (!clicked) return
    const edits = doc.edits.filter((e) => e.page === page)
    const id = resolveTarget(clicked, byId, edits, at)
    if (session?.region.id === id) {
      if (edit && !doc.blocked) set({ editing: true })
      return
    }
    if (!(await settle())) return
    if (!(await commit())) return
    const now = get()
    if (now.doc?.id !== doc.id || now.page !== page) return
    if (now.session) {
      if (edit && now.session.region.id === id && !doc.blocked) set({ editing: true })
      return
    }
    const region = now.regions.find((r) => r.id === id) ?? now.regions.find((r) => r.id === regionId)
    if (!region) return
    const next = startSession(region, now.doc.edits.find((e) => e.page === page && e.region_id === region.id))
    set({
      session: next,
      editing: edit && !doc.blocked,
      typography: null,
      patch: null,
      error: null, retry: null,
      ...(reveal ? { reveal: { quad: next.quad, n: (now.reveal?.n ?? 0) + 1 } } : {}),
    })
    if (!doc.blocked) void measure(next)
  }

  function change(values: { text?: string; quad?: Quad; style?: Style }) {
    const session = get().session
    if (!session || get().busy) return
    set({ session: { ...session, ...values } })
    schedulePreview()
  }

  // ---- pictures and drawings ----

  const find = (id: string | null) => get().objects.find((o) => o.id === id)

  function dropSelection() {
    objectsAbort?.abort()
    imagesAbort?.abort()
    set({ ...NOTHING_SELECTED, marking: false, objects: [], findingObjects: false })
  }

  /** Write what was dragged. Replacements being tried out wait for Apply. */
  function saveDraft(): Promise<boolean> {
    const draft = get().draft
    if (!draft || draft.pending) return Promise.resolve(true)
    return sendDraft('Saving your change…')
  }

  function sendDraft(label: string, scope: 'one' | 'all' = 'one'): Promise<boolean> {
    let sent: Draft | null = null
    const page = get().page
    return write(label, async (doc) => {
      sent = get().draft
      if (!sent) return doc
      const result = await api.changeObject(doc.id, page, sent.id, { ...sent.change, scope })
      const target = result.doc.pages[page]
      await loadImage(imageUrl(doc.id, page, target.version)).catch(() => undefined)
      return result
    }).then((saved) => {
      // A drag made while saving stays on screen and is saved by its own release.
      if (sent && get().draft === sent && (saved || !sent.pending)) set({ draft: null, cropping: false })
      return saved
    })
  }

  /** Finish open picture work before something else starts. A replacement is not kept unasked. */
  async function settle(): Promise<boolean> {
    if (get().draft?.pending) set({ draft: null, cropping: false })
    const saved = await saveDraft()
    if (get().selected || get().marking) set({ ...NOTHING_SELECTED, marking: false })
    return saved
  }

  async function selectObject(id: string | null, reveal = false): Promise<void> {
    const now = get()
    if (!now.doc || now.doc.blocked || now.doc.restricted) return
    if (id === now.selected) return
    if (!(await commit()) || !(await settle())) return
    const o = find(id)
    if (!o || !o.visible) return
    set({
      selected: o.id, tab: reveal ? get().tab : 'edit', error: null, retry: null,
      ...(reveal ? { reveal: { quad: o.quad, n: (get().reveal?.n ?? 0) + 1 } } : {}),
    })
  }

  /** Change the selected object on screen only. */
  function draftObject(change: Draft['change'], guides: Guide[] = []) {
    const { selected, draft } = get()
    const o = find(selected)
    if (!o || o.locked) return
    const base = draft?.id === o.id ? draft : { id: o.id, change: {} }
    set({ draft: { ...base, change: { ...base.change, ...change } }, guides })
  }

  /** Change the selected object and save, unless a replacement is still being tried out. */
  async function changeObject(change: Draft['change']): Promise<boolean> {
    draftObject(change)
    return saveDraft()
  }

  function addObject(label: string, body: NewObject): Promise<boolean> {
    const page = get().page
    let made: string | null = null
    return write(label, async (doc) => {
      const result = await api.addObject(doc.id, page, body)
      made = result.id
      return result
    }).then((saved) => {
      if (saved && body.kind !== 'drawing') set({ ...NOTHING_SELECTED, selected: made, tab: 'edit' })
      return saved
    })
  }

  /** Upload a picture without using it yet. */
  async function upload(file: Blob & { name?: string }) {
    const doc = get().doc
    if (!doc) return null
    set({ busy: 'Reading the image…', error: null, retry: null })
    try {
      return await api.addAsset(doc.id, file, file.name ?? 'pasted.png')
    } catch (error) {
      fail(error)
      return null
    } finally {
      set({ busy: null })
    }
  }

  /** Try a picture in place of the selected one. Position, size and rotation stay. */
  async function tryReplacement(file: Blob & { name?: string }) {
    const { doc, selected } = get()
    const o = find(selected)
    if (!o || o.locked || o.type !== 'image') return
    if (!(await saveDraft())) return
    const asset = await upload(file)
    if (!asset || get().selected !== selected || get().doc?.id !== doc?.id) return
    const same = Math.abs((o.source.width ?? 1) / (o.source.height ?? 1) / (asset.width / asset.height) - 1) < 0.01
    set({
      cropping: false,
      draft: {
        id: o.id,
        // The same proportions keep the old crop; anything else fills the frame undistorted.
        change: { asset: asset.id, fit: same ? 'custom' : 'cover', ...(same ? { crop: o.crop } : {}) },
        pending: { width: asset.width, height: asset.height, dpi: asset.dpi, name: asset.name },
      },
    })
  }

  function show(doc: Doc, page = 0) {
    epoch++
    closeSession()
    detectAbort?.abort()
    typographyCache.clear()
    dropSelection()
    page = page < doc.pages.length ? page : 0
    set({
      doc, page, regions: [], error: null, compare: false, reveal: null, mode: 'select', tab: 'edit', images: [],
      pendingPages: [], scanning: null, locked: null,
    })
    history.replaceState(null, '', hashFor(doc.id, page))
    // The engine answers one request at a time: first what is seen, then what takes long.
    void loadImage(imageUrl(doc.id, page, doc.pages[page].version)).catch(() => undefined)
    void detect().then(loadObjects)
  }

  /** Show a chosen picture at once. Getting the engine ready can take a while. */
  function peek(file: File | null) {
    const old = get().peek
    if (old?.url) URL.revokeObjectURL(old.url)
    if (!old && !file) return
    const now = file && { url: null, name: file.name }
    set({ peek: now })
    if (!file) return
    // Showing a very large photo takes more memory than a phone has to spare.
    void (isSmall ? countPixels(file) : Promise.resolve(0)).catch(() => null).then((pixels) => {
      if (get().peek === now && pixels !== null && pixels < 16e6) set({ peek: { url: URL.createObjectURL(file), name: file.name } })
    })
  }

  async function open(label: string, load: () => Promise<Doc>, page = 0) {
    if (!(await commit()) || !(await settle())) return
    const ticket = ++opening
    set({ busy: label, error: null, retry: null })
    try {
      const doc = await load()
      if (ticket === opening) show(doc, page)
    } catch (error) {
      if (ticket === opening) fail(error, () => void open(label, load, page))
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
    peeked: () => peek(null),
    openFile: (file: File, password?: string) =>
      open('Opening your file…', async () => {
        if (inBrowser) peek(!get().doc && isShowable(file) ? file : null)
        try {
          return await api.upload(file, password)
        } catch (error) {
          peek(null)
          if (!(error instanceof ApiError) || error.status !== 401 || !error.message.includes('password')) throw error
          set({ locked: { file, wrong: password !== undefined } })
          throw new DOMException('Waiting for the password', 'AbortError')
        }
      }),
    openSample: (id: string) => open('Opening the sample…', () => api.openSample(id)),
    openId: (id: string, page = 0) => open('Opening…', () => api.document(id), page),
    async close() {
      if (!(await commit()) || !(await settle())) return
      dropSelection()
      peek(null)
      opening++
      epoch++
      detectAbort?.abort()
      set({ doc: null, page: 0, regions: [], detecting: false, busy: null, error: null, retry: null })
      history.replaceState(null, '', location.pathname + location.search)
    },
    async setPage(page: number) {
      const doc = get().doc
      if (!doc || page < 0 || page >= doc.pages.length || page === get().page) return
      if (!(await commit()) || !(await settle()) || get().doc?.id !== doc.id) return
      closeSession()
      dropSelection()
      set({ page, regions: [], reveal: null })
      history.replaceState(null, '', hashFor(doc.id, page))
      await detect()
      if (get().page === page && get().doc?.id === doc.id) await loadObjects()
    },
    async setLevel(level: Level) {
      if (!(await commit())) return
      set({ level })
    },
    /** Start typing in the selected text. */
    type() {
      const { session, doc } = get()
      if (session && !doc?.blocked) set({ editing: true, adjust: false })
    },
    /** Change many lines at once, as one step that can be undone. */
    async replaceAll(hits: Hit[], label: string) {
      if (!hits.length || !(await commit()) || !(await settle())) return false
      return write('Replacing…', (doc) =>
        api.editMany(doc.id, hits.map((h) => ({ page: h.page, region_id: h.regionId, text: h.after })), label))
    },
    /** Take back all changes, on this page or everywhere. Undo brings them back. */
    async reset(page?: number) {
      closeSession()
      set({ draft: null, cropping: false })
      return write('Restoring the original…', (doc) => api.reset(doc.id, page))
    },
    /** Put right what was read. The page keeps its looks. */
    async correct(regionId: string, text: string) {
      const page = get().page
      closeSession()
      const done = await write('Saving the correction…', async (doc) => {
        const result = await api.correct(doc.id, page, regionId, text)
        typographyCache.clear()
        if (get().page === page) set({ regions: result.regions })
        return result.doc
      })
      if (done) await select(regionId)
    },
    async annotate(regionId: string, text: string) {
      const page = get().page
      if (await write('Saving your note…', (doc) => api.annotate(doc.id, page, regionId, text))) closeSession()
    },
    async undo() {
      if (get().draft?.pending) return set({ draft: null, cropping: false })
      if (!(await commit())) return
      if (get().doc?.can_undo) await write('Undoing…', (doc) => api.undo(doc.id))
    },
    async redo() {
      if (!(await commit())) return
      if (get().doc?.can_redo) await write('Redoing…', (doc) => api.redo(doc.id))
    },
    selectObject,
    /** Save everything that is open. */
    finish: async () => (await commit()) && (await settle()),
    draftObject,
    saveDraft,
    changeObject,
    tryReplacement,
    loadImages,
    async setMode(mode: EditMode) {
      if (mode === get().mode) return
      if (!(await commit()) || !(await settle())) return
      set({ mode, marking: false, ...(mode === 'image' || mode === 'text' ? { tab: 'edit' as const } : {}) })
    },
    setTab(tab: State['tab']) {
      set({ tab })
      if (tab === 'images') void loadImages()
    },
    /** Keep a replacement, here or wherever the same picture is used. */
    applyReplacement: (scope: 'one' | 'all') => sendDraft('Replacing the image…', scope),
    cancelDraft: () => set({ draft: null, cropping: false, guides: [] }),
    setFit(fit: Fit) {
      const o = find(get().selected)
      const pending = get().draft?.pending
      if (!o) return
      if (fit !== 'original') return void changeObject(fit === 'custom' ? { fit } : { fit, crop: undefined })
      // One picture pixel at the picture's own resolution, like the server does it.
      const { width, height, dpi } = pending ?? o.source
      const doc = get().doc!
      const quad = get().draft?.change.quad ?? o.quad
      const [cx, cy] = center(quad)
      const k = 72 / (dpi || 96) / doc.pages[get().page].scale
      const turn = Math.atan2(quad[1][1] - quad[0][1], quad[1][0] - quad[0][0])
      const [u, v] = [((width ?? 1) * k) / 2, ((height ?? 1) * k) / 2]
      const at = (x: number, y: number): Point => [
        cx + x * Math.cos(turn) - y * Math.sin(turn), cy + x * Math.sin(turn) + y * Math.cos(turn),
      ]
      void changeObject({ fit, crop: undefined, quad: [at(-u, -v), at(u, -v), at(u, v), at(-u, v)] })
    },
    /** Add a picture around a point of the page, or in the middle of what is on screen. */
    async addImage(file: Blob & { name?: string }, at?: Point) {
      const { doc, page, view } = get()
      if (!doc || !(await commit()) || !(await settle())) return
      const asset = await upload(file)
      if (!asset || get().doc?.id !== doc.id || get().page !== page) return
      const stage = document.querySelector('.canvas')
      const middle = at ?? toPage(view, [(stage?.clientWidth ?? 0) / 2, (stage?.clientHeight ?? 0) / 2])
      const done = await addObject('Adding the image…', {
        kind: 'image', asset: asset.id, quad: placeNew(middle, asset, doc.pages[page]),
      })
      if (done) set({ mode: 'image' })
    },
    addDrawing(points: Point[]) {
      const { pen, doc, page } = get()
      if (!doc) return Promise.resolve(false)
      return addObject('Saving your drawing…', {
        kind: 'drawing', points, color: pen.color, opacity: pen.opacity,
        width: Math.min(500, Math.max(0.2, pen.width / doc.pages[page].scale)),
      })
    },
    async markRegion(quad: Quad) {
      set({ marking: false })
      if (!(await commit()) || !(await settle())) return
      await addObject('Marking the area…', { kind: 'region', quad })
    },
    /** Copy an object of this or another page onto this page. */
    async duplicate(source?: { page: number; id: string; quad: Quad }) {
      const { page, selected, doc } = get()
      const o = source ?? find(selected)
      if (!o || !doc || !(await saveDraft())) return
      const step = 0.03 * Math.min(doc.pages[page].width, doc.pages[page].height)
      const quad = o.page === page ? moveQuad(o.quad, step, step) : o.quad
      const b = bounds(quad)
      const inside = b.x < doc.pages[page].width && b.y < doc.pages[page].height
      await addObject('Copying…', { kind: 'copy', copy_of: [o.page, o.id], quad: inside ? quad : o.quad })
    },
    async removeObject() {
      const o = find(get().selected)
      if (!o || o.locked) return
      set({ draft: null, cropping: false })
      const page = get().page
      const done = await write('Deleting…', (doc) =>
        o.origin === 'added' ? api.resetObject(doc.id, page, o.id) : api.changeObject(doc.id, page, o.id, { hidden: true }))
      if (done) set(NOTHING_SELECTED)
    },
    /** Take back every change to an object on any page. */
    async resetObject(o: PageObject) {
      const here = o.page === get().page
      if (here) set({ draft: null, cropping: false })
      await write('Restoring the original…', async (doc) => {
        const result = await api.resetObject(doc.id, o.page, o.id)
        return here ? result : result.doc
      })
      if (here && !find(get().selected)) set(NOTHING_SELECTED)
    },
    /** Swap a picture wherever the document uses it. */
    async replaceEverywhere(o: PageObject, file: File) {
      if (!(await commit()) || !(await settle())) return
      const asset = await upload(file)
      if (!asset) return
      await write('Replacing every use…', async (doc) => {
        const result = await api.changeObject(doc.id, o.page, o.id, {
          asset: asset.id, fit: 'cover', scope: o.repeats > 1 ? 'all' : 'one',
        })
        return result.doc
      })
      await loadObjects()
    },
    /** Go to a picture from the Images panel and select it. */
    async goTo(o: PageObject) {
      if (o.page !== get().page) await store.setPage(o.page)
      if (get().page !== o.page) return
      if (!find(o.id)) await loadObjects()
      if (get().mode !== 'image') set({ mode: 'image' })
      await selectObject(o.id, true)
    },
    /** Search the remaining scanned pages one at a time. */
    async scanPages() {
      const { doc, pendingPages } = get()
      if (!doc || get().scanning) return
      const controller = (imagesAbort = new AbortController())
      try {
        for (const [i, n] of pendingPages.entries()) {
          set({ scanning: { done: i, total: pendingPages.length } })
          await api.objects(doc.id, n, controller.signal)
          if (get().doc?.id !== doc.id) return
          await loadImages()
        }
      } catch (error) {
        fail(error)
      } finally {
        if (imagesAbort === controller) set({ scanning: null })
      }
    },
    stopScan() {
      imagesAbort?.abort()
      set({ scanning: null })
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
