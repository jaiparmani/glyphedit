import { useMemo, useState } from 'react'
import { shownRegions } from '../state/regions'
import { store, useStore } from '../state/store'

export function RegionList() {
  const doc = useStore((s) => s.doc)!
  const page = useStore((s) => s.page)
  const regions = useStore((s) => s.regions)
  const level = useStore((s) => s.level)
  const detecting = useStore((s) => s.detecting)
  const [query, setQuery] = useState('')
  const [unsure, setUnsure] = useState(false)

  const items = useMemo(
    () =>
      shownRegions(regions, doc.edits.filter((e) => e.page === page), level).filter((i) => !i.blocked),
    [regions, doc.edits, page, level],
  )
  const needle = query.trim().toLowerCase()
  const doubtful = items.filter((i) => !i.edited && !i.region.corrected && i.region.confidence < 0.8)
  const found = (unsure && doubtful.length ? doubtful : items).filter((i) => !needle || i.text.toLowerCase().includes(needle))

  return (
    <section className="panel" aria-labelledby="text-title">
      <h2 id="text-title">Text on this page</h2>
      <p className="hint">Select text on the page or in this list. Select it again to type.</p>
      <input type="search" aria-label="Search text on this page" placeholder="Search this page" value={query} onChange={(e) => setQuery(e.target.value)} />
      {doubtful.length > 0 && (
        <label className="check">
          <input type="checkbox" data-testid="only-unsure" checked={unsure} onChange={(e) => setUnsure(e.target.checked)} />
          Only show text that was hard to read ({doubtful.length})
        </label>
      )}
      {!detecting && found.length === 0 && <p className="hint">{needle ? 'No matching text.' : 'No text found on this page.'}</p>}
      <ul className="region-list">
        {found.map((item) => (
          <li key={item.region.id}>
            <button data-testid="region-item" onClick={() => void store.select(item.region.id, undefined, true)}>
              <span>{item.text || <em>(removed)</em>}</span>
              {item.edited && <small className="tag">Edited</small>}
              {!item.edited && !item.region.corrected && item.region.confidence < 0.8 && <small className="tag low">Unsure</small>}
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
