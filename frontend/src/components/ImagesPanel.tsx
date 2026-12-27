import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, extractUrl, sourceUrl, zipUrl } from '../api'
import { address, inBrowser } from '../backend'
import '../images-panel.css'
import { filterImages, imagePages, numberByPage, pendingNote, sizeInMm } from '../state/imageList'
import { store, useStore } from '../state/store'
import type { PageObject } from '../types'

const PICTURES = 'image/png,image/jpeg,image/webp,image/heic,image/heif,.heic,.heif'

export function ImagesPanel() {
  const doc = useStore((s) => s.doc)!
  const page = useStore((s) => s.page)
  const images = useStore((s) => s.images)
  const pending = useStore((s) => s.pendingPages)
  const scanning = useStore((s) => s.scanning)
  const selected = useStore((s) => s.selected)
  const busy = useStore((s) => !!s.busy)
  const [onPage, setOnPage] = useState<number | null>(null)
  const [changedOnly, setChangedOnly] = useState(false)
  const [zipping, setZipping] = useState(false)
  const picker = useRef<HTMLInputElement>(null)
  const replacing = useRef<PageObject | null>(null)

  const pages = useMemo(() => imagePages(images), [images])
  const shown = useMemo(() => filterImages(images, { page: onPage, changedOnly }), [images, onPage, changedOnly])
  const numbers = useMemo(() => numberByPage(filterImages(images, { page: null, changedOnly: false })), [images])
  const editable = !doc.blocked && !doc.restricted

  const pickReplacement = useCallback((o: PageObject) => {
    replacing.current = o
    picker.current?.click()
  }, [])

  async function downloadAll() {
    setZipping(true)
    try {
      await api.download(zipUrl(doc.id), 'images.zip')
    } catch (e) {
      store.fail(e)
    } finally {
      setZipping(false)
    }
  }

  return (
    <section className="panel images-panel" aria-labelledby="images-title">
      <h2 id="images-title">Images ({images.length})</h2>
      <button className="wide" data-testid="images-zip" disabled={zipping || images.length === 0} aria-busy={zipping} onClick={() => void downloadAll()}>
        {zipping ? 'Preparing…' : 'Export all (ZIP)'}
      </button>

      {scanning ? (
        <div className="scan">
          <progress aria-label="Searching scanned pages" max={scanning.total} value={scanning.done} />
          <span role="status">Searching page {scanning.done + 1} of {scanning.total}</span>
          <button onClick={() => store.stopScan()}>Cancel</button>
        </div>
      ) : (
        pending.length > 0 && (
          <div className="scan">
            <span>{pendingNote(pending.length)}</span>
            <button onClick={() => void store.scanPages()}>Search them</button>
          </div>
        )
      )}

      {images.length > 0 && (
        <div className="image-filters">
          <select
            aria-label="Show images from page"
            value={onPage !== null && pages.includes(onPage) ? onPage : ''}
            onChange={(e) => setOnPage(e.target.value === '' ? null : Number(e.target.value))}
          >
            <option value="">All pages</option>
            {pages.map((n) => (
              <option key={n} value={n}>Page {n + 1}</option>
            ))}
          </select>
          <label className="check">
            <input type="checkbox" checked={changedOnly} onChange={(e) => setChangedOnly(e.target.checked)} />
            Changed only
          </label>
        </div>
      )}

      {shown.length === 0 && !scanning && (
        <p className="hint">{images.length ? 'No images match these filters.' : 'No images found.'}</p>
      )}
      <ul className="image-list">
        {shown.map((o) => (
          <ImageRow
            key={`${o.page}/${o.id}`}
            docId={doc.id}
            o={o}
            number={numbers.get(o) ?? 1}
            scale={doc.pages[o.page]?.scale ?? 1}
            current={o.id === selected && o.page === page}
            editable={editable}
            busy={busy}
            onReplace={pickReplacement}
          />
        ))}
      </ul>
      <input
        ref={picker}
        type="file"
        hidden
        aria-label="Replacement image"
        accept={PICTURES}
        onChange={(e) => {
          const file = e.target.files?.[0]
          e.target.value = ''
          if (file && replacing.current) void store.replaceEverywhere(replacing.current, file)
          replacing.current = null
        }}
      />
    </section>
  )
}

interface RowProps {
  docId: string
  o: PageObject
  number: number
  scale: number
  current: boolean
  editable: boolean
  busy: boolean
  onReplace: (o: PageObject) => void
}

const ImageRow = memo(function ImageRow({ docId, o, number, scale, current, editable, busy, onReplace }: RowProps) {
  const { width, height, format } = o.source
  const which = `image ${number} on page ${o.page + 1}`
  const url = sourceUrl(docId, o, 160)

  return (
    <li className="image-row" data-testid="image-row" aria-current={current || undefined}>
      <button className="image-main" disabled={!o.visible || !!o.locked} onClick={() => void store.goTo(o)}>
        <Thumbnail key={url} url={url} />
        <span className="image-facts">
          <b>Page {o.page + 1}</b>
          {width && height ? <span>{width} × {height} px</span> : null}
          <span>{sizeInMm(o.quad, scale)} on the page</span>
          {format && <span>{format === 'Scan' ? 'Found on a scan' : format}</span>}
          {o.confidence !== null && <span>{Math.round(o.confidence * 100)}% sure</span>}
          {o.repeats > 1 && <span>Used {o.repeats} times</span>}
          {(o.modified || !o.visible || o.origin === 'added') && (
            <span className="image-tags">
              {o.modified && <small className="tag">Changed</small>}
              {!o.visible && <small className="tag low">Deleted</small>}
              {o.origin === 'added' && <small className="tag">Added</small>}
            </span>
          )}
          {o.locked && <span className="image-locked">{o.locked}</span>}
        </span>
      </button>
      <div className="image-actions">
        <button aria-label={`Extract ${which}`} onClick={() => api.download(extractUrl(docId, o.page, o.id), 'image.png').catch(store.fail)}>
          Extract
        </button>
        {editable && o.modified && (
          <button aria-label={`${resetLabel(o)} ${which}`} disabled={busy} onClick={() => void store.resetObject(o)}>
            {resetLabel(o)}
          </button>
        )}
        {editable && o.repeats > 1 && !o.locked && (
          <button aria-label={`Replace all ${o.repeats} uses of ${which}`} disabled={busy} onClick={() => onReplace(o)}>
            Replace all {o.repeats}
          </button>
        )}
      </div>
    </li>
  )
})

const resetLabel = (o: PageObject) => (o.origin === 'added' ? 'Remove' : o.visible ? 'Reset' : 'Restore')

function Thumbnail({ url }: { url: string }) {
  const [failed, setFailed] = useState(false)
  const [src, setSrc] = useState(inBrowser ? null : url)
  const box = useRef<HTMLSpanElement>(null)
  // The engine in the browser has no addresses, so ask it once the row comes into view.
  useEffect(() => {
    if (!inBrowser) return
    let live = true
    let drop = () => {}
    const seen = new IntersectionObserver((entries) => {
      if (!entries.some((e) => e.isIntersecting)) return
      seen.disconnect()
      address(url).then(({ url: local, release }) => {
        if (!live) return release()
        drop = release
        setSrc(local)
      }, () => live && setFailed(true))
    }, { rootMargin: '200px' })
    seen.observe(box.current!)
    return () => {
      live = false
      seen.disconnect()
      drop()
    }
  }, [url])
  return (
    <span ref={box} className={failed ? 'thumb failed' : 'thumb'}>
      {!failed && src && <img alt="" loading="lazy" decoding="async" src={src} onError={() => setFailed(true)} />}
    </span>
  )
}
