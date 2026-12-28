import { useEffect, useRef, useState } from 'react'
import { api, isAbort } from '../api'
import { findHits, type Hit } from '../state/replace'
import { store, useStore } from '../state/store'

/** Finds text on every page, shows what would change and changes only what is ticked. */
export function ReplacePanel() {
  const doc = useStore((s) => s.doc)!
  const busy = useStore((s) => s.busy)
  const [find, setFind] = useState('')
  const [replacement, setReplacement] = useState('')
  const [matchCase, setMatchCase] = useState(false)
  const [wholeWord, setWholeWord] = useState(false)
  const [hits, setHits] = useState<Hit[] | null>(null)
  const [off, setOff] = useState<Set<number>>(new Set())
  const [progress, setProgress] = useState<string | null>(null)
  const search = useRef<AbortController | null>(null)

  useEffect(() => () => search.current?.abort(), [])
  // A changed question or document makes the old answer wrong.
  useEffect(() => {
    search.current?.abort()
    setHits(null)
    setProgress(null)
  }, [find, replacement, matchCase, wholeWord, doc.id, doc.cursor])

  async function look() {
    if (!(await store.finish())) return
    const controller = (search.current = new AbortController())
    const found: Hit[] = []
    try {
      for (const page of doc.pages) {
        setProgress(doc.pages.length > 1 ? `Reading page ${page.index + 1} of ${doc.pages.length}…` : 'Reading the page…')
        const { regions } = await api.detect(doc.id, page.index, controller.signal)
        found.push(...findHits(page.index, regions, store.get().doc?.edits ?? [], find, replacement, { matchCase, wholeWord }))
      }
      setOff(new Set())
      setHits(found)
    } catch (error) {
      if (!isAbort(error)) store.fail(error, () => void look())
    }
    if (search.current === controller) setProgress(null)
  }

  const chosen = hits?.filter((_, i) => !off.has(i)) ?? []
  return (
    <details className="replace">
      <summary>Find and replace</summary>
      <form onSubmit={(e) => { e.preventDefault(); void look() }}>
        <label className="block">Find<input type="text" data-testid="find" value={find} onChange={(e) => setFind(e.target.value)} /></label>
        <label className="block">Replace with<input type="text" data-testid="replace-with" value={replacement} onChange={(e) => setReplacement(e.target.value)} /></label>
        <label className="check"><input type="checkbox" checked={matchCase} onChange={(e) => setMatchCase(e.target.checked)} />Match capitals</label>
        <label className="check"><input type="checkbox" checked={wholeWord} onChange={(e) => setWholeWord(e.target.checked)} />Whole words only</label>
        <div className="row-buttons">
          <button data-testid="find-all" disabled={!find.trim() || !!progress || !!busy}>Find all</button>
          {progress && <button type="button" onClick={() => { search.current?.abort(); setProgress(null) }}>Stop</button>}
        </div>
      </form>
      {progress && <p className="hint" role="status">{progress}</p>}
      {hits?.length === 0 && <p className="hint" role="status">Nothing found.</p>}
      {!!hits?.length && (
        <>
          <p className="hint" role="status">{hits.length} {hits.length === 1 ? 'line' : 'lines'} would change. Untick any to keep.</p>
          <ul className="hits">
            {hits.map((hit, i) => (
              <li key={`${hit.page}-${hit.regionId}`}>
                <label className="check">
                  <input type="checkbox" checked={!off.has(i)} onChange={() => setOff((now) => {
                    const next = new Set(now)
                    if (!next.delete(i)) next.add(i)
                    return next
                  })} />
                  <span>
                    <del>{hit.before}</del> <ins>{hit.after || '(removed)'}</ins>
                    <small>
                      {doc.pages.length > 1 && `Page ${hit.page + 1}`}
                      {hit.confidence < 0.8 && ' Check this one: the print was hard to read.'}
                    </small>
                  </span>
                </label>
              </li>
            ))}
          </ul>
          <button className="primary wide" data-testid="replace-all" disabled={!chosen.length || !!busy}
            onClick={() => void store.replaceAll(chosen, `Replaced “${find.trim().slice(0, 24)}”`)}>
            Replace {chosen.length} {chosen.length === 1 ? 'line' : 'lines'}
          </button>
        </>
      )}
    </details>
  )
}
