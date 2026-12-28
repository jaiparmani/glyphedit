import { useEffect, useRef, useState, type MouseEvent } from 'react'
import { api, provenanceUrl, saveFile, shareable } from '../api'
import { address, inBrowser } from '../backend'
import { useStore } from '../state/store'
import type { ExportFormat } from '../types'

export function ExportDialog({ onClose }: { onClose: () => void }) {
  const doc = useStore((s) => s.doc)!
  const page = useStore((s) => s.page)
  const ref = useRef<HTMLDialogElement>(null)
  const [format, setFormat] = useState<ExportFormat>(doc.kind === 'pdf' ? 'pdf' : 'png')
  const [quality, setQuality] = useState(95)
  const [label, setLabel] = useState(true)
  const [searchable, setSearchable] = useState(true)
  const [ready, setReady] = useState<File | null>(null)
  const [working, setWorking] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const dialog = ref.current!
    if (!dialog.open) dialog.showModal()
  }, [])

  // Another choice needs another file.
  useEffect(() => setReady(null), [format, quality, label, searchable])

  /** Sharing must start from a tap, and preparing the file takes too long to count as one. */
  async function share(file: File) {
    try {
      await navigator.share({ files: [file] })
      onClose()
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setError('This file could not be shared. Save it instead.')
    }
  }

  async function download() {
    setWorking(true)
    setError(null)
    try {
      const file = await api.export(doc.id, { format, page, quality, label, searchable })
      const made = new File([file.blob], file.filename, { type: file.blob.type })
      if (matchMedia('(pointer: coarse)').matches && shareable(made)) {
        setReady(made)
        setWorking(false)
        return
      }
      saveFile(file.blob, file.filename)
      onClose()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setWorking(false)
    }
  }

  /** The browser engine has no address to link to, so its record is fetched first. */
  function record(event: MouseEvent) {
    if (!inBrowser) return
    event.preventDefault()
    address(provenanceUrl(doc.id)).then(({ url, release }) => {
      const link = document.createElement('a')
      link.href = url
      link.download = 'provenance.json'
      link.click()
      setTimeout(release, 10_000)
    }, (e) => setError(String(e)))
  }

  return (
    <dialog ref={ref} onClose={onClose} aria-labelledby="export-title">
      <h2 id="export-title">Export</h2>
      <fieldset>
        <legend>File type</legend>
        {(['png', 'jpeg', 'pdf'] as const).map((value) => (
          <label key={value} className="check">
            <input type="radio" name="format" checked={format === value} onChange={() => setFormat(value)} />
            {value.toUpperCase()}
          </label>
        ))}
      </fieldset>
      {doc.pages.length > 1 && (
        <p className="hint">{format === 'pdf' ? 'All pages are included.' : `Only page ${page + 1} is exported.`}</p>
      )}
      {format === 'jpeg' && (
        <label className="block">
          JPEG quality: {quality}
          <input type="range" min={50} max={100} value={quality} onChange={(e) => setQuality(Number(e.target.value))} />
        </label>
      )}
      <label className="check">
        <input type="checkbox" checked={label} onChange={(e) => setLabel(e.target.checked)} />
        <span>
          Add a small “edited” label to changed pages
          <small>A record of what changed is always embedded in the file either way.</small>
        </span>
      </label>
      {format === 'pdf' && doc.pages.some((p) => p.mode === 'image') && (
        <label className="check">
          <input type="checkbox" checked={searchable} onChange={(e) => setSearchable(e.target.checked)} />
          <span>Make scanned text searchable<small>Adds the text that was read as an invisible layer you can select and copy.</small></span>
        </label>
      )}
      <p><a href={provenanceUrl(doc.id)} download="provenance.json" onClick={record}>Download the provenance record</a></p>
      {ready && <p className="hint" role="status">{ready.name} is ready.</p>}
      {error && <p className="warning" role="alert">{error}</p>}
      <div className="row-buttons end">
        <button onClick={onClose}>Close</button>
        {ready ? (
          <>
            <button data-testid="export-save" onClick={() => { saveFile(ready, ready.name); onClose() }}>Download</button>
            <button className="primary" data-testid="export-share" onClick={() => void share(ready)}>Share or save</button>
          </>
        ) : (
          <button className="primary" data-testid="export-download" onClick={() => void download()} disabled={working}>
            {working ? 'Preparing…' : 'Export'}
          </button>
        )}
      </div>
    </dialog>
  )
}
