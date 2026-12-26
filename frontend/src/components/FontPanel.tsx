import { useEffect, useMemo, useState } from 'react'
import { loadFont } from '../state/fonts'
import { applyMatch, type Session } from '../state/session'
import { store, useStore } from '../state/store'
import type { FontInfo } from '../types'

const ROW = 46
const VISIBLE = 6

/** Text set in a font, loading the file only when this is on screen. */
function Specimen({ fontId, text }: { fontId: string; text: string }) {
  const [state, setState] = useState<{ id: string; family: string | null } | null>(null)
  useEffect(() => {
    let live = true
    loadFont(fontId).then(
      (family) => live && setState({ id: fontId, family }),
      () => live && setState({ id: fontId, family: null }),
    )
    return () => {
      live = false
    }
  }, [fontId])
  const ready = state?.id === fontId
  return (
    <span className="specimen" style={ready && state.family ? { fontFamily: `"${state.family}"` } : { opacity: 0.4 }}>
      {ready && !state.family ? 'Sample unavailable' : text}
    </span>
  )
}

export function Matches({ session }: { session: Session }) {
  const typography = useStore((s) => s.typography)
  const measuring = useStore((s) => s.measuring)
  const sample = session.text.split('\n')[0].slice(0, 40) || session.region.text.slice(0, 40) || 'AaBbCc 123'
  return (
    <section aria-labelledby="match-title">
      <h3 id="match-title">Closest fonts</h3>
      {measuring && <p className="hint" role="status">Matching the font…</p>}
      {typography && typography.matches.length === 0 && <p className="hint">No close match. Pick a font below.</p>}
      {typography && typography.matches.length > 0 && !typography.sure && (
        <p className="warning" role="status" data-testid="font-unsure">
          The original font is not available here. These are the nearest; compare before saving.
        </p>
      )}
      {typography?.mixed && (
        <p className="hint" data-testid="font-mixed">
          This line mixes styles. Each word keeps its own: {[...new Set(typography.words.map((w) => w.font.style))].join(', ')}.
        </p>
      )}
      <ol className="matches">
        {typography?.matches.map((match) => (
          <li key={match.font.id}>
            <button
              data-testid="font-match"
              aria-pressed={session.style?.font_id === match.font.id}
              onClick={() => session.style && store.change({ style: applyMatch(session.style, match) })}
            >
              <span className="meta">
                <b>{match.font.family}</b> {match.font.style}
                {match.like && <small className="like">same shapes as {match.like}</small>}
                <small>{Math.round(match.score <= 1 ? match.score * 100 : match.score)}%</small>
              </span>
              <Specimen fontId={match.font.id} text={sample} />
            </button>
          </li>
        ))}
      </ol>
    </section>
  )
}

export function FontPicker({ session }: { session: Session }) {
  const fonts = useStore((s) => s.fonts)
  const [query, setQuery] = useState('')
  const [scroll, setScroll] = useState(0)

  const found = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return fonts.filter((f) => `${f.family} ${f.style}`.toLowerCase().includes(needle))
  }, [fonts, query])

  const first = Math.max(0, Math.min(Math.floor(scroll / ROW) - 2, found.length - VISIBLE))
  const rows = found.slice(first, first + VISIBLE + 4)
  const current = fonts.find((f) => f.id === session.style?.font_id)
  const choose = (font: FontInfo) => session.style && store.change({ style: { ...session.style, font_id: font.id } })

  return (
    <details className="picker">
      <summary>All fonts{current && <small>{current.family} {current.style}</small>}</summary>
      <input
        type="search"
        aria-label="Search all fonts"
        placeholder={`Search ${fonts.length} fonts`}
        value={query}
        onChange={(e) => {
          setQuery(e.target.value)
          setScroll(0)
          e.currentTarget.nextElementSibling?.scrollTo(0, 0)
        }}
      />
      <div className="font-rows" style={{ height: ROW * VISIBLE }} onScroll={(e) => setScroll(e.currentTarget.scrollTop)}>
        <div style={{ height: found.length * ROW, position: 'relative' }}>
          {rows.map((font, i) => (
            <button
              key={font.id}
              aria-pressed={font.id === session.style?.font_id}
              style={{ position: 'absolute', top: (first + i) * ROW, height: ROW }}
              onClick={() => choose(font)}
            >
              <span className="meta">{font.family} {font.style}</span>
              <Specimen fontId={font.id} text={font.family} />
            </button>
          ))}
        </div>
      </div>
    </details>
  )
}
