import { useState } from 'react'
import type { Session } from '../state/session'
import { store, useStore } from '../state/store'

/** What was read, kept apart from what it is changed to, with a way to put misreadings right. */
export function Reading({ session }: { session: Session }) {
  const { region } = session
  const busy = useStore((s) => s.busy)
  const [open, setOpen] = useState(false)
  const [text, setText] = useState(region.text)
  const unsure = region.confidence < 0.8
  return (
    <div className="reading">
      <p className={unsure ? 'hint low' : 'hint'}>
        {region.corrected ? 'Corrected by you' : unsure ? 'Hard to read. Please check' : 'Read as'}: <q data-testid="read-as">{region.text}</q>
      </p>
      {region.level !== 'paragraph' && !open && <button data-testid="misread" onClick={() => { setText(region.text); setOpen(true) }}>Misread? Correct it</button>}
      {open && (
        <form onSubmit={(e) => { e.preventDefault(); void store.correct(region.id, text) }}>
          <label className="block">
            Text as printed
            <input type="text" data-testid="correct-text" value={text} autoFocus onChange={(e) => setText(e.target.value)} />
          </label>
          <p className="hint">This does not change the page. It helps match the font and place your edit.</p>
          <div className="row-buttons">
            <button data-testid="correct-save" disabled={!!busy || !text.trim() || text === region.text}>Save correction</button>
            <button type="button" onClick={() => setOpen(false)}>Cancel</button>
          </div>
        </form>
      )}
    </div>
  )
}

/** For official records: the page stays as it is and the correction is shown beside it. */
export function NotePanel({ session }: { session: Session }) {
  const doc = useStore((s) => s.doc)!
  const page = useStore((s) => s.page)
  const busy = useStore((s) => s.busy)
  const note = doc.notes.find((n) => n.page === page && n.region_id === session.region.id)
  const [text, setText] = useState(note?.text ?? '')
  return (
    <form className="panel" onSubmit={(e) => { e.preventDefault(); void store.annotate(session.region.id, text) }}>
      <h2>Add a correction note</h2>
      <p className="hint">Printed: <q>{session.region.text}</q></p>
      <label className="block">
        Correction
        <textarea rows={3} maxLength={500} data-testid="note-text" value={text} onChange={(e) => setText(e.target.value)} />
      </label>
      <p className="hint">The document itself is not altered. The export shows this as a yellow note.</p>
      <div className="row-buttons">
        <button className="primary" data-testid="note-save" disabled={!!busy || text.trim() === (note?.text ?? '')}>{text.trim() || !note ? 'Save note' : 'Remove note'}</button>
        <button type="button" onClick={store.cancel}>Cancel</button>
      </div>
    </form>
  )
}
