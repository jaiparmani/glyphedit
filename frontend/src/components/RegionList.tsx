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

  const items = useMemo(
    () =>
      shownRegions(regions, doc.edits.filter((e) => e.page === page), level).filter((i) => !i.blocked),
    [regions, doc.edits, page, level],
  )
  const needle = query.trim().toLowerCase()
  const found = needle ? items.filter((i) => i.text.toLowerCase().includes(needle)) : items

  return (
    <section className="panel" aria-labelledby="text-title">
      <h2 id="text-title">Text on this page</h2>
      <p className="hint">Click text or an image on the page, or pick text from this list.</p>
      <input type="search" aria-label="Search text on this page" placeholder="Search this page" value={query} onChange={(e) => setQuery(e.target.value)} />
      {!detecting && found.length === 0 && <p className="hint">{needle ? 'No matching text.' : 'No text found on this page.'}</p>}
      <ul className="region-list">
        {found.map((item) => (
          <li key={item.region.id}>
            <button data-testid="region-item" disabled={!!doc.blocked} onClick={() => void store.select(item.region.id, undefined, true)}>
              <span>{item.text || <em>(removed)</em>}</span>
              {item.edited && <small className="tag">Edited</small>}
              {!item.edited && item.region.confidence < 0.8 && <small className="tag low">Unsure</small>}
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
