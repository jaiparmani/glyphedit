import { useEffect, useRef, useState } from 'react'
import { fitView, zoomAt } from '../geometry'
import { store, useStore } from '../state/store'
import type { Level } from '../types'

const LEVELS: [Level, string][] = [['word', 'Words'], ['line', 'Lines'], ['paragraph', 'Paragraphs']]

export function Toolbar({ viewport }: { viewport: { w: number; h: number } }) {
  const doc = useStore((s) => s.doc)!
  const page = useStore((s) => s.page)
  const level = useStore((s) => s.level)
  const outlines = useStore((s) => s.outlines)
  const scale = useStore((s) => s.view.scale)
  const busy = useStore((s) => s.busy)
  const mode = useStore((s) => s.mode)
  const dirtyAllowed = !doc.blocked && !busy
  const size = doc.pages[page]

  const zoom = (factor: number) =>
    store.set({ view: zoomAt(store.get().view, [viewport.w / 2, viewport.h / 2], factor) })

  return (
    <nav className="toolbar" aria-label="Editing tools">
      <div className="group">
        <button data-testid="undo" onClick={() => void store.undo()} disabled={!dirtyAllowed || !doc.can_undo} title="Undo (Ctrl/⌘ Z)">↶ Undo</button>
        <button data-testid="redo" onClick={() => void store.redo()} disabled={!dirtyAllowed || !doc.can_redo} title="Redo (Shift Ctrl/⌘ Z)">↷ Redo</button>
        <CompareButton />
      </div>
      {(mode === 'select' || mode === 'text') && <div className="group segmented" role="group" aria-label="Select text by">
        {LEVELS.map(([value, label]) => (
          <button key={value} data-testid={`level-${value}`} aria-pressed={level === value} onClick={() => void store.setLevel(value)}>
            {label}
          </button>
        ))}
      </div>}
      <label className="check">
        <input type="checkbox" checked={outlines} onChange={(e) => store.set({ outlines: e.target.checked })} />
        Outlines
      </label>
      {doc.pages.length > 1 && (
        <div className="group">
          <button aria-label="Previous page" onClick={() => void store.setPage(page - 1)} disabled={page === 0}>‹</button>
          <span aria-live="polite">{page + 1} / {doc.pages.length}</span>
          <button aria-label="Next page" onClick={() => void store.setPage(page + 1)} disabled={page === doc.pages.length - 1}>›</button>
        </div>
      )}
      <div className="group">
        <button aria-label="Zoom out" onClick={() => zoom(1 / 1.25)}>−</button>
        <output aria-label="Zoom level">{Math.round(scale * 100)}%</output>
        <button aria-label="Zoom in" onClick={() => zoom(1.25)}>+</button>
        <button onClick={() => store.set({ view: fitView(size.width, size.height, viewport.w, viewport.h) })}>Fit</button>
        <button onClick={() => zoom(1 / store.get().view.scale)}>100%</button>
      </div>
    </nav>
  )
}

/** Shows the untouched page while held, or until the next tap after a short one. */
function CompareButton() {
  const [held, setHeld] = useState(false)
  const pressed = useRef({ at: 0, was: false })
  const release = () => {
    if (Date.now() - pressed.current.at > 350 || pressed.current.was) setHeld(false)
  }
  useEffect(() => {
    store.set({ compare: held })
    return () => store.set({ compare: false })
  }, [held])
  return (
    <button
      aria-pressed={held}
      data-testid="compare"
      title="Hold, or tap, to see the original page"
      onPointerDown={() => {
        pressed.current = { at: Date.now(), was: held }
        setHeld(true)
      }}
      onPointerUp={release}
      onPointerCancel={() => setHeld(false)}
      onKeyDown={(e) => {
        if (e.key === ' ' || e.key === 'Enter') {
          e.preventDefault()
          if (!e.repeat) setHeld((now) => !now)
        }
      }}
    >
      {held ? 'Showing original' : 'Compare'}
    </button>
  )
}
