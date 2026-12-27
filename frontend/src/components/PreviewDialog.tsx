import { useEffect, useRef, useState } from 'react'
import { imageUrl, previewUrl } from '../api'
import '../preview.css'
import { loadImage } from '../state/images'
import { useStore } from '../state/store'

/** The finished pages, without outlines or handles, as an export shows them. */
export function PreviewDialog({ onClose, onExport }: { onClose: () => void; onExport: () => void }) {
  const doc = useStore((s) => s.doc)!
  const [page, setPage] = useState(useStore((s) => s.page))
  const [before, setBefore] = useState(false)
  const [label, setLabel] = useState(true)
  const [full, setFull] = useState(false)
  const [shown, setShown] = useState<{ url: string; image: HTMLImageElement } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const dialog = useRef<HTMLDialogElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)

  const last = doc.pages.length - 1
  const { version } = doc.pages[page]
  const url = before ? imageUrl(doc.id, page, version, true) : previewUrl(doc.id, page, version, label)
  const loading = shown?.url !== url && !error

  useEffect(() => {
    if (!dialog.current!.open) dialog.current!.showModal()
  }, [])

  useEffect(() => {
    let live = true
    setError(null)
    loadImage(url).then(
      (image) => live && setShown({ url, image }),
      (e) => live && setError(e instanceof Error ? e.message : String(e)),
    )
    return () => {
      live = false
    }
  }, [url])

  useEffect(() => {
    if (!shown) return
    const target = canvas.current!
    target.width = shown.image.naturalWidth
    target.height = shown.image.naturalHeight
    target.getContext('2d')!.drawImage(shown.image, 0, 0)
  }, [shown])

  const turn = (by: number) => setPage((n) => Math.min(last, Math.max(0, n + by)))

  return (
    <dialog
      ref={dialog}
      className="preview"
      data-testid="preview"
      aria-labelledby="preview-title"
      onClose={onClose}
      onKeyDown={(e) => {
        const by = { ArrowLeft: -1, PageUp: -1, ArrowRight: 1, PageDown: 1 }[e.key]
        if (!by || full) return
        e.preventDefault()
        turn(by)
      }}
    >
      <div className="preview-bar">
        <h2 id="preview-title">Preview</h2>
        {last > 0 && (
          <div className="group">
            <button aria-label="Previous page" onClick={() => turn(-1)} disabled={page === 0}>‹</button>
            <span aria-live="polite" data-testid="preview-page">{page + 1} / {last + 1}</span>
            <button aria-label="Next page" onClick={() => turn(1)} disabled={page === last}>›</button>
          </div>
        )}
        <div className="group segmented" role="group" aria-label="Version">
          <button aria-pressed={before} onClick={() => setBefore(true)}>Before</button>
          <button aria-pressed={!before} onClick={() => setBefore(false)}>After</button>
        </div>
        <button aria-pressed={full} onClick={() => setFull(!full)}>{full ? 'Fit page' : 'Full size'}</button>
        <label className="check">
          <input type="checkbox" checked={label} disabled={before} onChange={(e) => setLabel(e.target.checked)} />
          “Edited” label
        </label>
        <div className="preview-end">
          <button onClick={onClose}>Close</button>
          <button className="primary" onClick={onExport}>Export ↓</button>
        </div>
      </div>
      <div className={full ? 'preview-page full' : 'preview-page'} aria-busy={loading} tabIndex={0} role="region" aria-label={`Page ${page + 1}`}>
        {error ? <p className="warning" role="alert">{error}</p> : (
          <canvas ref={canvas} role="img" aria-label={`Page ${page + 1}, ${before ? 'before' : 'after'} editing`} hidden={!shown} />
        )}
        {loading && <p className="preview-wait" role="status">Preparing the page…</p>}
      </div>
    </dialog>
  )
}
