import { useCallback, useEffect, useRef, useState } from 'react'
import { Canvas } from './components/Canvas'
import { ExportDialog } from './components/ExportDialog'
import { ModeBar } from './components/ModeBar'
import { PasswordDialog } from './components/PasswordDialog'
import { ThemeButton } from './components/ThemeButton'
import { Inspector } from './components/Inspector'
import { PreviewDialog } from './components/PreviewDialog'
import { Toolbar } from './components/Toolbar'
import { Welcome } from './components/Welcome'
import { toPage } from './geometry'
import { isPicture } from './state/files'
import { handleKey, handlePaste, inField } from './state/keys'
import { isDirty } from './state/session'
import { pickAt } from './state/objects'
import { hashDocument, hashPage, store, useStore } from './state/store'

export function App() {
  const doc = useStore((s) => s.doc)
  const error = useStore((s) => s.error)
  const busy = useStore((s) => s.busy)
  const unsaved = useStore((s) => !!s.draft || (!!s.session && isDirty(s.session)))
  const input = useRef<HTMLInputElement>(null)
  const [viewport, setViewport] = useState({ w: 0, h: 0 })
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

  return (
    <div className={dragging ? 'app dragging' : 'app'}>
      <header>
        <button className="brand" onClick={() => void store.close()} title="Back to the start">
          <i aria-hidden="true">G</i> GlyphEdit
        </button>
        <span className="name">{doc?.name ?? 'No document'}</span>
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
            <button onClick={() => store.set({ error: null })} aria-label="Dismiss message">×</button>
          </div>
        )}
      </div>
      {doc?.restricted && <div className="blocked" role="status"><b>View only.</b> The owner of this PDF does not allow changes. Open it with the owner password to edit.</div>}
      {doc?.blocked && <div className="blocked" role="alert"><b>Editing is turned off for this document.</b> {doc.blocked}</div>}

      {doc ? (
        <main>
          <div className="workspace">
            <ModeBar />
            <Toolbar viewport={viewport} />
            <Canvas onViewport={setViewport} />
          </div>
          <Inspector />
        </main>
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
