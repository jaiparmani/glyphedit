import { useEffect, useState } from 'react'
import { bounds, center, moveQuad, quadSize } from '../geometry'
import { pickPicture } from '../state/files'
import { angleOf, frame, shapeOf } from '../state/objects'
import { store, useStore } from '../state/store'
import type { Fit, PageObject } from '../types'
import { describe } from './Canvas'
import { FITS, Opacity, extract, replace } from './ObjectToolbar'

const UNITS = { pt: 1, mm: 25.4 / 72, in: 1 / 72 } as const
type Unit = keyof typeof UNITS

/** A number that is applied on Enter or when leaving the field. */
function Field({ label, value, digits = 1, disabled, onSet }: {
  label: string
  value: number
  digits?: number
  disabled?: boolean
  onSet: (value: number) => void
}) {
  const shown = String(Number(value.toFixed(digits)))
  const [text, setText] = useState(shown)
  useEffect(() => setText(shown), [shown])
  const apply = () => {
    const next = Number(text.replace(',', '.'))
    if (text.trim() === '' || !Number.isFinite(next)) setText(shown)
    else if (text !== shown) onSet(next)
  }
  return (
    <label className="field">
      {label}
      <input
        type="text" inputMode="decimal" value={text} disabled={disabled} onChange={(e) => setText(e.target.value)} onBlur={apply}
        onKeyDown={(e) => {
          if (e.key === 'Enter') apply()
          if (e.key === 'Escape') setText(shown)
        }}
      />
    </label>
  )
}

export function ObjectPanel({ object }: { object: PageObject }) {
  const doc = useStore((s) => s.doc)!
  const draft = useStore((s) => s.draft)
  const aspect = useStore((s) => s.aspect)
  const busy = useStore((s) => !!s.busy)
  const [unit, setUnit] = useState<Unit>('mm')
  const look = shapeOf(object, draft)
  const info = doc.pages[object.page]
  const k = info.scale * UNITS[unit]
  const { w, h } = quadSize(look.quad)
  const box = bounds(look.quad)
  const angle = angleOf(look.quad)
  const middle = center(look.quad)
  const digits = unit === 'in' ? 3 : 1
  const off = busy || !!object.locked
  const pixels = draft?.pending ?? object.source
  // How finely the shown part of the picture is printed.
  const dpi = pixels.width ? Math.round((pixels.width * (look.crop[2] - look.crop[0])) / ((w * info.scale) / 72)) : 0

  const resize = (nw: number, nh: number) => {
    if (nw < 1 || nh < 1) return store.set({ error: 'Choose a larger size.' })
    const quad = frame(middle, nw, nh, angle)
    // The corner stays where it is, not the centre.
    void store.changeObject({ quad: moveQuad(quad, look.quad[0][0] - quad[0][0], look.quad[0][1] - quad[0][1]) })
  }
  const move = (dx: number, dy: number) => void store.changeObject({ quad: moveQuad(look.quad, dx, dy) })
  const align = (x: number | null, y: number | null) =>
    move(x === null ? 0 : (info.width - box.w) * x - box.x, y === null ? 0 : (info.height - box.h) * y - box.y)

  return (
    <div className="panel" data-testid="object-panel">
      <h2>{object.type === 'drawing' ? 'Drawing' : 'Edit image'}</h2>
      <p className="hint">{describe(object)}</p>
      {object.locked && <p className="warning">{object.locked}</p>}
      {draft?.pending && <p className="hint">New image: {draft.pending.name || 'pasted image'}, {draft.pending.width} × {draft.pending.height} px. Adjust it, then choose Replace.</p>}
      {object.type === 'image' && (
        <div className="row-buttons">
          <button onClick={replace} disabled={off}>Replace…</button>
          <button onClick={() => extract(doc.id, object)}>Extract</button>
        </div>
      )}
      <div className="with-unit">
        <h3>Position and size</h3>
        <select aria-label="Unit" value={unit} onChange={(e) => setUnit(e.target.value as Unit)}>
          {Object.keys(UNITS).map((u) => <option key={u}>{u}</option>)}
        </select>
      </div>
      <div className="fields">
        <Field label="Left" value={box.x * k} digits={digits} disabled={off} onSet={(v) => move(v / k - box.x, 0)} />
        <Field label="Top" value={box.y * k} digits={digits} disabled={off} onSet={(v) => move(0, v / k - box.y)} />
        <Field label="Width" value={w * k} digits={digits} disabled={off} onSet={(v) => resize(v / k, aspect ? (v / k / w) * h : h)} />
        <Field label="Height" value={h * k} digits={digits} disabled={off} onSet={(v) => resize(aspect ? (v / k / h) * w : w, v / k)} />
        <Field label="Rotation °" value={angle} disabled={off} onSet={(v) => void store.changeObject({ quad: frame(middle, w, h, v) })} />
        {object.type === 'image' && (
          <label className="field">
            Fit
            <select value={look.fit} disabled={off} onChange={(e) => store.setFit(e.target.value as Fit)}>
              {FITS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
          </label>
        )}
      </div>
      <label className="check">
        <input type="checkbox" checked={aspect} onChange={(e) => store.set({ aspect: e.target.checked })} />
        <span>Keep proportions<small>Hold Shift while dragging to switch.</small></span>
      </label>
      {object.type === 'image' && object.blends && (
        <label className="check">
          <input
            type="checkbox" data-testid="blend" checked={draft?.change.blend ?? object.blend} disabled={off}
            onChange={(e) => (draft?.pending ? store.draftObject : store.changeObject)({ blend: e.target.checked })}
          />
          <span>Match the page<small>Gives the image the light, colours and grain of the page.</small></span>
        </label>
      )}
      <h3>Align on page</h3>
      <div className="row-buttons align">
        {([['Left', 0, null], ['Centre', 0.5, null], ['Right', 1, null], ['Top', null, 0], ['Middle', null, 0.5], ['Bottom', null, 1]] as const).map(
          ([label, x, y]) => <button key={label} disabled={off} onClick={() => align(x, y)}>{label}</button>)}
      </div>
      <h3>Opacity</h3>
      {!object.locked && <Opacity value={look.opacity} />}
      {dpi > 0 && <p className={dpi < 100 ? 'hint low' : 'hint'}>Prints at {dpi} dpi{dpi < 100 ? '. It may look soft at this size.' : '.'}</p>}
    </div>
  )
}

/** What the side panel shows when nothing is selected. */
export function ModePanel() {
  const mode = useStore((s) => s.mode)
  const marking = useStore((s) => s.marking)
  const pen = useStore((s) => s.pen)
  const objects = useStore((s) => s.objects)
  const finding = useStore((s) => s.findingObjects)
  const snap = useStore((s) => s.snap)
  const doc = useStore((s) => s.doc)!
  const readOnly = !!doc.blocked || doc.restricted

  if (mode === 'draw')
    return (
      <section className="panel">
        <h2>Draw</h2>
        <p className="hint">Draw on the page. Each line can be moved, resized or deleted later in Edit image.</p>
        <div className="fields">
          <label className="field color">Colour<input type="color" value={pen.color} onChange={(e) => store.set({ pen: { ...pen, color: e.target.value } })} /></label>
          <label className="field">
            Width: {pen.width} pt
            <input type="range" min={0.5} max={40} step={0.5} value={pen.width} onChange={(e) => store.set({ pen: { ...pen, width: Number(e.target.value) } })} />
          </label>
          <label className="field">
            Opacity: {Math.round(pen.opacity * 100)}%
            <input type="range" min={5} max={100} value={pen.opacity * 100} onChange={(e) => store.set({ pen: { ...pen, opacity: Number(e.target.value) / 100 } })} />
          </label>
        </div>
      </section>
    )
  if (mode === 'add')
    return (
      <section className="panel">
        <h2>Add image</h2>
        <p className="hint">Click the page where the image should go, or paste or drop one. PNG, JPEG, WebP and HEIC work.</p>
        <button className="primary wide" onClick={() => pickPicture((file) => void store.addImage(file))}>Choose image</button>
      </section>
    )
  if (mode === 'pan')
    return <section className="panel"><h2>Pan</h2><p className="hint">Drag to move around. Pinch, or hold Ctrl or ⌘ and scroll, to zoom.</p></section>
  const shown = objects.filter((o) => o.visible)
  return (
    <section className="panel">
      <h2>Edit image</h2>
      <p className="hint">
        {finding ? 'Looking for images…' : shown.length ? 'Click an image to change it. Click again to reach one underneath.' : 'No images found on this page.'}
      </p>
      {!readOnly && (
        <>
          <button className="wide" aria-pressed={marking} data-testid="mark" onClick={() => store.set({ marking: !marking })}>
            {marking ? 'Drag around the image on the page' : 'Mark a missed image'}
          </button>
          <p className="hint">Marking works on scanned pages, where images are part of the scan.</p>
        </>
      )}
      <label className="check">
        <input type="checkbox" checked={snap} onChange={(e) => store.set({ snap: e.target.checked })} />
        <span>Snap to page and images<small>Hold Alt while dragging to ignore.</small></span>
      </label>
      <ul className="region-list">
        {shown.map((o) => (
          <li key={o.id}>
            <button data-testid="object-item" disabled={!!o.locked || readOnly} onClick={() => void store.selectObject(o.id, true)}>
              <span>{describe(o)}</span>
              {o.modified && <small className="tag">Changed</small>}
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
