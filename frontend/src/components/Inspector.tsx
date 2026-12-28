import { useEffect, useState } from 'react'
import { quadSize } from '../geometry'
import { isDirty, type Session } from '../state/session'
import { SHORTCUTS } from '../state/keys'
import { store, useStore } from '../state/store'
import { FontPicker, Matches } from './FontPanel'
import { ImagesPanel } from './ImagesPanel'
import { ModePanel, ObjectPanel } from './ObjectPanel'
import { NotePanel, Reading } from './Reading'
import { RegionList } from './RegionList'
import { ReplacePanel } from './ReplacePanel'
import { StylePanel } from './StylePanel'

const LEVEL = { word: 'Word', line: 'Line', paragraph: 'Paragraph' }

function Selected({ session }: { session: Session }) {
  const doc = useStore((s) => s.doc)!
  const page = useStore((s) => s.page)
  const patch = useStore((s) => s.patch)
  const previewing = useStore((s) => s.previewing)
  const adjust = useStore((s) => s.adjust)
  const perspective = useStore((s) => s.perspective)
  const busy = useStore((s) => s.busy)
  const editing = useStore((s) => s.editing)
  const { region, style } = session
  const exact = region.mode === 'exact'
  const edit = doc.edits.find((e) => e.page === page && e.region_id === region.id)
  const angle = Math.round(region.angle * 10) / 10
  const { w, h } = quadSize(session.quad)

  return (
    <div className="panel">
      <h2>Edit text</h2>
      <dl className="measured">
        <div><dt>Type</dt><dd>{LEVEL[region.level]}</dd></div>
        <div><dt>Confidence</dt><dd>{Math.round(region.confidence * 100)}%</dd></div>
        <div><dt>Angle</dt><dd>{angle}°</dd></div>
        <div><dt>Box</dt><dd>{Math.round(w)} × {Math.round(h)}</dd></div>
      </dl>
      {exact && (
        <>
          <p className="verified">✓ Original PDF font, verified</p>
          <label className="block">
            Replacement
            <textarea
              rows={4}
              value={session.text}
              onChange={(e) => store.change({ text: e.target.value })}
              onKeyDown={(e) => {
                if (e.nativeEvent.isComposing) return
                if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) void store.commit()
              }}
            />
          </label>
        </>
      )}
      <div className="row-buttons">
        <button className="primary" data-testid="commit" onClick={() => void store.commit()} disabled={!!busy}>
          {isDirty(session) ? 'Save change' : 'Done'}
        </button>
        <button data-testid="cancel" onClick={store.cancel} disabled={!!busy}>Cancel</button>
      </div>
      {!exact && !editing && !adjust && <button className="wide" data-testid="type" onClick={store.type} disabled={!!busy}>Type in this text</button>}
      {!exact && !edit && <Reading session={session} />}
      {edit && (
        <button className="wide" onClick={() => void store.restore(region.id)} disabled={!!busy}>Restore original</button>
      )}
      {!exact && (
        <>
          <p className="preview-state" role="status">
            {previewing ? 'Updating preview…' : patch ? `${Math.round(patch.reused * 100)}% original print` : ''}
          </p>
          {patch?.overflow && style && (
            <div className="warning" role="alert">
              The text does not fit its box.
              <button onClick={() => store.change({ style: { ...style, fit: 'shrink' } })}>Shrink to fit</button>
            </div>
          )}
          <div className="row-buttons">
            <button aria-pressed={adjust} onClick={() => store.set({ adjust: !adjust })}>Move / resize</button>
            {adjust && (
              <button aria-pressed={perspective} onClick={() => store.set({ perspective: !perspective })}>Perspective</button>
            )}
          </div>
          {adjust && <p className="hint">{perspective ? 'Drag each corner on its own.' : 'Drag the box, its handles, or the round knob to rotate.'}</p>}
          <Matches session={session} />
          {style && <FontPicker session={session} />}
          {style && <StylePanel session={session} style={style} />}
        </>
      )}
    </div>
  )
}

function History() {
  const doc = useStore((s) => s.doc)!
  const page = useStore((s) => s.page)
  const busy = useStore((s) => s.busy)
  const changes = [...doc.edits, ...doc.objects, ...doc.notes]
  // Text of a PDF is changed inside the file, so there the history tells.
  const changed = changes.length > 0 || (doc.cursor > 0 && doc.pages.some((p) => p.mode === 'exact'))
  return (
    <details className="history">
      <summary>History</summary>
      <ol>
        {doc.history.map((entry, i) => (
          <li key={`${i}-${entry.time}`} aria-current={i === doc.cursor ? 'step' : undefined} className={i > doc.cursor ? 'undone' : ''}>
            {entry.label}
            {doc.pages.length > 1 && i > 0 && <small> · page {entry.page + 1}</small>}
          </li>
        ))}
      </ol>
      {changed && (
        <div className="row-buttons">
          {doc.pages.length > 1 && changes.some((c) => c.page === page) && !(doc.pages[page].mode === 'exact') && (
            <button data-testid="reset-page" disabled={!!busy} onClick={() => void store.reset(page)}>Reset this page</button>
          )}
          <button data-testid="reset-all" disabled={!!busy} onClick={() => void store.reset()}>Reset all changes</button>
        </div>
      )}
    </details>
  )
}

export function Inspector() {
  const session = useStore((s) => s.session)
  const editing = useStore((s) => s.editing)
  const blocked = useStore((s) => !!s.doc?.blocked)
  const hosted = useStore((s) => s.hosted)
  const tab = useStore((s) => s.tab)
  const mode = useStore((s) => s.mode)
  const object = useStore((s) => s.objects.find((o) => o.id === s.selected && o.visible))
  // On phones the panel is a sheet that stays out of the way until wanted.
  const [open, setOpen] = useState(false)
  useEffect(() => {
    if (session) setOpen(true)
  }, [session?.region.id]) // eslint-disable-line react-hooks/exhaustive-deps
  // The keyboard needs the room.
  useEffect(() => {
    if (editing) setOpen(false)
  }, [editing])
  const show = (next: 'edit' | 'images') => {
    setOpen(tab !== next || !open)
    store.setTab(next)
  }
  return (
    <aside aria-label="Details" className={open ? 'open' : ''}>
      <div className="tabs segmented" role="group" aria-label="Panel">
        <button aria-pressed={tab === 'edit'} onClick={() => show('edit')}>Edit</button>
        <button aria-pressed={tab === 'images'} data-testid="tab-images" onClick={() => show('images')}>Images</button>
      </div>
      {tab === 'images' ? <ImagesPanel />
        : session && blocked ? <NotePanel key={session.region.id} session={session} />
        : session ? <Selected key={session.region.id} session={session} />
        : object ? <ObjectPanel key={object.id} object={object} />
        : mode === 'select' || mode === 'text' ? <><RegionList />{!blocked && <ReplacePanel />}</> : <ModePanel />}
      <History />
      <details>
        <summary>Keyboard shortcuts</summary>
        <dl className="shortcuts">
          {SHORTCUTS.map(([keys, what]) => <div key={keys}><dt>{keys}</dt><dd>{what}</dd></div>)}
        </dl>
      </details>
      <footer>
        {hosted ? '● Private server. Files are kept there until you delete them.' : '● Local processing. Files stay on this device.'}
        <a href="classic/">Classic PDF editor</a>
      </footer>
    </aside>
  )
}
