import { useEffect, useRef, useState } from 'react'
import { thumbUrl } from '../api'
import { address } from '../backend'
import { store, useStore } from '../state/store'
import type { Page } from '../types'

/** A small picture of a page, fetched only when it scrolls into view. */
function Thumb({ doc, page, current }: { doc: string; page: Page; current: boolean }) {
  const ref = useRef<HTMLButtonElement>(null)
  const [seen, setSeen] = useState(false)
  const [url, setUrl] = useState<string | null>(null)
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => entry.isIntersecting && setSeen(true), { rootMargin: '200px' })
    observer.observe(ref.current!)
    return () => observer.disconnect()
  }, [])
  useEffect(() => {
    if (current) ref.current?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [current])
  useEffect(() => {
    if (!seen) return
    let live = true
    let release = () => {}
    address(thumbUrl(doc, page.index, page.version)).then((got) => {
      if (!live) return got.release()
      release = got.release
      setUrl(got.url)
    }, () => undefined)
    return () => {
      live = false
      release()
    }
  }, [seen, doc, page.index, page.version])
  return (
    <button ref={ref} data-testid={`thumb-${page.index}`} aria-label={`Page ${page.index + 1}`} aria-current={current ? 'page' : undefined}
      onClick={() => void store.setPage(page.index)}>
      <span className="paper" style={{ aspectRatio: `${page.width} / ${page.height}` }}>{url && <img src={url} alt="" draggable={false} />}</span>
      {page.index + 1}
    </button>
  )
}

export function Thumbnails() {
  const doc = useStore((s) => s.doc)!
  const page = useStore((s) => s.page)
  if (doc.pages.length < 2) return null
  return (
    <nav className="thumbs" aria-label="Pages">
      {doc.pages.map((p) => <Thumb key={p.index} doc={doc.id} page={p} current={p.index === page} />)}
    </nav>
  )
}
