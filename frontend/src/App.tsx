import { useCallback, useEffect, useRef, useState } from 'react'
import { Canvas } from './components/Canvas'
import { ExportDialog } from './components/ExportDialog'
import { Inspector } from './components/Inspector'
import { Toolbar } from './components/Toolbar'
import { Welcome } from './components/Welcome'
import { hashDocument, store, useStore } from './state/store'

export function App() {
  const doc = useStore((s) => s.doc)
  const error = useStore((s) => s.error)
  const busy = useStore((s) => s.busy)
  const input = useRef<HTMLInputElement>(null)
  const [viewport, setViewport] = useState({ w: 0, h: 0 })
  const [exporting, setExporting] = useState(false)
  const [dragging, setDragging] = useState(false)
  const choose = useCallback(() => input.current?.click(), [])

  // Restore the document named in the address, now and when it changes.
  useEffect(() => {
    const restore = () => {
      const id = hashDocument(location.hash)
      if (id && store.get().doc?.id !== id) void store.openId(id)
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
      if (file) void store.openFile(file)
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
      const target = e.target as HTMLElement
      // Text fields keep their own undo and Escape.
      if (e.isComposing || target.closest('textarea, input[type="text"], input[type="search"], input[type="number"], dialog'))
        return
      if (e.key === 'Escape' && store.get().session) return store.cancel()
      if (!(e.metaKey || e.ctrlKey)) return
      const letter = e.key.toLowerCase()
      if (letter === 'z') {
        e.preventDefault()
        void (e.shiftKey ? store.redo() : store.undo())
      } else if (letter === 'y' && e.ctrlKey) {
        e.preventDefault()
        void store.redo()
      }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [])

  return (
    <div className={dragging ? 'app dragging' : 'app'}>
      <header>
        <button className="brand" onClick={() => void store.close()} title="Back to the start">
          <i aria-hidden="true">G</i> GlyphEdit
        </button>
        <span className="name">{doc?.name ?? 'No document'}</span>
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
        <button onClick={choose} disabled={!!busy}>Open file</button>
        <button
          className="primary"
          data-testid="export-open"
          disabled={!doc || !!busy}
          onClick={() => void store.commit().then((saved) => saved && setExporting(true))}
        >
          Export ↓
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
      {doc?.blocked && <div className="blocked" role="alert"><b>Editing is turned off for this document.</b> {doc.blocked}</div>}

      {doc ? (
        <main>
          <div className="workspace">
            <Toolbar viewport={viewport} />
            <Canvas onViewport={setViewport} />
          </div>
          <Inspector />
        </main>
      ) : (
        <Welcome choose={choose} />
      )}
      {doc && exporting && <ExportDialog onClose={() => setExporting(false)} />}
      {dragging && <div className="drop-hint" aria-hidden="true">Drop to open</div>}
    </div>
  )
}
