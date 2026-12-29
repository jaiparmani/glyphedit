import { useCallback, useEffect, useRef, useState } from 'react'
import { Canvas } from './components/Canvas'
import { ExportDialog } from './components/ExportDialog'
import { ModeBar, TypingBar } from './components/ModeBar'
import { PasswordDialog } from './components/PasswordDialog'
import { ThemeButton } from './components/ThemeButton'
import { Inspector } from './components/Inspector'
import { PreviewDialog } from './components/PreviewDialog'
import { Toolbar } from './components/Toolbar'
import { Thumbnails } from './components/Thumbnails'
import { Welcome } from './components/Welcome'
import { toPage } from './geometry'
import { isPicture } from './state/files'
import { handleKey, handlePaste, inField } from './state/keys'
import { isDirty } from './state/session'
import { pickAt } from './state/objects'
import { hashDocument, hashPage, store, useStore } from './state/store'

const megapixels = ([w, h]: [number, number]) => Math.round((w * h) / 1e6)

export function App() {
  const doc = useStore((s) => s.doc)
  const error = useStore((s) => s.error)
  const retry = useStore((s) => s.retry)
  const retryLabel = useStore((s) => s.retryLabel)
  const busy = useStore((s) => s.busy)
  const peek = useStore((s) => s.peek)
  const unsaved = useStore((s) => !!s.draft || (!!s.session && isDirty(s.session)))
  const input = useRef<HTMLInputElement>(null)
  const [viewport, setViewport] = useState({ w: 0, h: 0 })
  const [small, setSmall] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [previewing, setPreviewing] = useState(false)
  const [dragging, setDragging] = useState(false)
  const choose = useCallback(() => input.current?.click(), [])

  // Restore the document named in the address, now and when it changes.
  useEffect(() => {
    const restore = () => {
      const id = hashDocument(location.hash)
      if (id && store.get().doc?.id !== id) void store.openId(id, hashPage(location.hash))
    }
    restore()
    window.addEventListener('hashchange', restore)
    return () => window.removeEventListener('hashchange', restore)
  }, [])

  useEffect(() => {
    const files = (e: DragEvent) => e.dataTransfer?.types.includes('Files')
    const over = (e: DragEvent) => {
      if (!files(e)) return
      e.preventDefault()
      setDragging(true)
    }
    const leave = (e: DragEvent) => !e.relatedTarget && setDragging(false)
    const drop = (e: DragEvent) => {
      if (!files(e)) return
      e.preventDefault()
      setDragging(false)
      const file = e.dataTransfer?.files[0]
      if (!file) return
      const { doc, view, draft, objects } = store.get()
      const stage = document.querySelector('.canvas')
      // A picture dropped on the page is used there; anything else is opened.
      if (!doc || doc.blocked || doc.restricted || !isPicture(file) || !(e.target instanceof Node && stage?.contains(e.target)))
        return void store.openFile(file)
      const box = stage.getBoundingClientRect()
      const at = toPage(view, [e.clientX - box.left, e.clientY - box.top])
      const id = pickAt(objects.filter((o) => o.type === 'image' && !o.locked), at, null)
      if (!id) return void store.addImage(file, at)
      if (draft?.pending) store.cancelDraft()
      void store.selectObject(id).then(() => store.tryReplacement(file))
    }
    window.addEventListener('dragover', over)
    window.addEventListener('dragleave', leave)
    window.addEventListener('drop', drop)
    return () => {
      window.removeEventListener('dragover', over)
      window.removeEventListener('dragleave', leave)
      window.removeEventListener('drop', drop)
    }
  }, [])

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      // Text fields keep their own undo and Escape.
      if (e.isComposing || inField(e.target)) return
      if (handleKey(e)) e.preventDefault()
    }
    const paste = (e: ClipboardEvent) => {
      if (!inField(e.target) && handlePaste(e)) e.preventDefault()
    }
    window.addEventListener('paste', paste)
    window.addEventListener('keydown', key)
    return () => {
      window.removeEventListener('keydown', key)
      window.removeEventListener('paste', paste)
    }
  }, [])

  // The iPhone keyboard covers the page instead of shrinking it, so the app shrinks itself.
  useEffect(() => {
    const view = window.visualViewport
    if (!view) return
    const fit = () => {
      if (view.scale > 1.01) return
      document.documentElement.style.setProperty('--app-height', `${Math.round(view.height)}px`)
      if (view.offsetTop || window.scrollY) window.scrollTo(0, 0)
    }
    fit()
    view.addEventListener('resize', fit)
    view.addEventListener('scroll', fit)
    return () => {
      view.removeEventListener('resize', fit)
      view.removeEventListener('scroll', fit)
    }
  }, [])

  // Leaving with unsaved typing asks first; everything saved is kept anyway.
  useEffect(() => {
    if (!unsaved) return
    const warn = (e: BeforeUnloadEvent) => e.preventDefault()
    // Phones may drop a page in the background without asking, so save before that.
    const hide = () => document.visibilityState === 'hidden' && void store.commit()
    window.addEventListener('beforeunload', warn)
    document.addEventListener('visibilitychange', hide)
    return () => {
      window.removeEventListener('beforeunload', warn)
      document.removeEventListener('visibilitychange', hide)
    }
  }, [unsaved])

  return (
    <div className={dragging ? 'app dragging' : 'app'}>
      <header>
        <button className="brand" onClick={() => void store.close()} title="Back to the start">
          <i aria-hidden="true">G</i> GlyphEdit
        </button>
        <span className="name">{doc?.name ?? peek?.name ?? 'No document'}</span>
        {doc && <small className="saved" role="status" data-testid="saved">{busy ? 'Working…' : unsaved ? 'Not saved yet' : 'All changes saved'}</small>}
        <ThemeButton />
        <input
          ref={input}
          data-testid="file-input"
          type="file"
          hidden
          accept="image/png,image/jpeg,image/webp,application/pdf,.png,.jpg,.jpeg,.webp,.pdf"
          onChange={(e) => {
            const file = e.target.files?.[0]
            e.target.value = ''
            if (file) void store.openFile(file)
          }}
        />
        <button onClick={choose} disabled={!!busy}>Open<span className="roomy"> file</span></button>
        <button
          data-testid="preview-open"
          disabled={!doc || !!busy}
          title="See the finished pages"
          onClick={() => void store.finish().then((saved) => saved && setPreviewing(true))}
        >
          Preview
        </button>
        <button
          className="primary"
          data-testid="export-open"
          disabled={!doc || !!busy}
          onClick={() => void store.finish().then((saved) => saved && setExporting(true))}
        >
          Export<span className="roomy"> ↓</span>
        </button>
      </header>

      <div className="messages" aria-live="assertive">
        {error && (
          <div className="message">
            <span>{error}</span>
            {retry && <button className="again" data-testid="retry" onClick={() => { store.set({ error: null, retry: null }); retry() }}>{retryLabel ?? 'Try again'}</button>}
            <button onClick={() => store.set({ error: null, retry: null })} aria-label="Dismiss message">×</button>
          </div>
        )}
      </div>
      {doc?.restricted && <div className="blocked" role="status"><b>View only.</b> The owner of this PDF does not allow changes. Open it with the owner password to edit.</div>}
      {doc?.reduced && !small && <div className="blocked" role="status"><b>Opened at a smaller size.</b> This photo is {megapixels(doc.reduced)} megapixels, more than a phone can edit. Exports will be {megapixels([doc.pages[0].width, doc.pages[0].height])}. For full size, open it on a computer. <button onClick={() => setSmall(true)}>OK</button></div>}
      {doc?.blocked && <div className="blocked" role="alert"><b>This page stays as it is.</b> {doc.blocked} You can still tap any text to attach a visible correction note.</div>}

      {doc ? (
        <main>
          <div className="workspace">
            <ModeBar />
            <TypingBar />
            <Toolbar viewport={viewport} />
            <Canvas onViewport={setViewport} />
            <Thumbnails />
          </div>
          <Inspector />
        </main>
      ) : peek ? (
        <div className="opening" data-testid="opening">
          {peek.url ? <img src={peek.url} alt={`Your picture, ${peek.name}`} /> : <span />}
          <p role="status"><span className="spinner" aria-hidden="true" />Getting the editor ready…</p>
        </div>
      ) : (
        <Welcome choose={choose} />
      )}
      {doc && exporting && <ExportDialog onClose={() => setExporting(false)} />}
      {doc && previewing && (
        <PreviewDialog
          onClose={() => setPreviewing(false)}
          onExport={() => {
            setPreviewing(false)
            setExporting(true)
          }}
        />
      )}
      <PasswordDialog />
      {dragging && <div className="drop-hint" aria-hidden="true">{doc ? 'Drop an image to use it here, or a PDF to open it' : 'Drop to open'}</div>}
    </div>
  )
}
