import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { api, extractUrl } from '../api'
import { bounds, rotateQuad, toScreen, type View } from '../geometry'
import { pickPicture } from '../state/files'
import { angleOf, shapeOf } from '../state/objects'
import { store, useStore } from '../state/store'
import type { Fit, PageObject } from '../types'

export const FITS: [Fit, string][] = [
  ['cover', 'Fill frame'], ['contain', 'Fit inside'], ['stretch', 'Stretch'], ['original', 'Original size'], ['custom', 'Custom crop'],
]

export const replace = () => pickPicture((file) => void store.tryReplacement(file))
export const extract = (doc: string, o: PageObject) =>
  void api.download(extractUrl(doc, o.page, o.id), 'image.png').catch(store.fail)

export function turnBy(object: PageObject, degrees: number) {
  const { quad } = shapeOf(object, store.get().draft)
  void store.changeObject({ quad: rotateQuad(quad, (degrees * Math.PI) / 180) })
}

export async function finishCrop() {
  if (store.get().draft?.pending) return store.set({ cropping: false })
  if (!store.get().draft) return store.set({ cropping: false })
  await store.saveDraft()
}

/** Buttons beside the selected object. On phones they sit in a row at the bottom. */
export function ObjectToolbar({ object, view, size }: { object: PageObject; view: View; size: { w: number; h: number } }) {
  const doc = useStore((s) => s.doc)!
  const draft = useStore((s) => s.draft)
  const cropping = useStore((s) => s.cropping)
  const busy = useStore((s) => s.busy)
  const bar = useRef<HTMLDivElement>(null)
  const [own, setOwn] = useState({ w: 0, h: 0 })
  const [fading, setFading] = useState(false)
  const look = shapeOf(object, draft)
  const pending = draft?.id === object.id && draft.pending

  useLayoutEffect(() => {
    const element = bar.current!
    const measure = () => setOwn({ w: element.offsetWidth, h: element.offsetHeight })
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  useEffect(() => setFading(false), [object.id])

  const box = bounds(look.quad)
  const [x, y] = toScreen(view, [box.x, box.y])
  const [right, bottom] = toScreen(view, [box.x + box.w, box.y + box.h])
  const clamp = (v: number, high: number) => Math.max(8, Math.min(v, Math.max(8, high)))
  const over = y - own.h - 48
  const under = bottom + 48
  const top = clamp(over >= 8 ? over : under + own.h < size.h ? under : y + 8, size.h - own.h - 8)
  const left = clamp((x + right) / 2 - own.w / 2, size.w - own.w - 8)
  const docked = size.w < 640

  const off = !!busy
  const picture = object.type === 'image'

  return (
    <div
      ref={bar}
      className={docked ? 'object-bar docked' : 'object-bar'}
      role="toolbar"
      aria-label="Selected object"
      data-testid="object-bar"
      style={docked ? undefined : { left, top }}
    >
      {object.locked ? (
        <span className="why">{object.locked}</span>
      ) : cropping ? (
        <>
          <span className="why">Drag the edges, or slide the picture</span>
          <button className="primary" data-testid="crop-done" onClick={() => void finishCrop()} disabled={off}>Done</button>
          <button onClick={() => (pending ? store.set({ cropping: false }) : store.cancelDraft())}>Cancel</button>
        </>
      ) : pending ? (
        <>
          <select aria-label="How the new image fits" data-testid="fit" value={look.fit} onChange={(e) => store.setFit(e.target.value as Fit)}>
            {FITS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
          <button onClick={() => store.set({ cropping: true })}>Crop</button>
          <button className="primary" data-testid="apply" onClick={() => void store.applyReplacement('one')} disabled={off}>
            {object.repeats > 1 ? 'Replace this one' : 'Replace'}
          </button>
          {object.repeats > 1 && (
            <button data-testid="apply-all" onClick={() => void store.applyReplacement('all')} disabled={off}>Replace all {object.repeats}</button>
          )}
          <button onClick={store.cancelDraft}>Cancel</button>
        </>
      ) : (
        <>
          {picture && <button className="primary" data-testid="replace" onClick={replace} disabled={off}>Replace</button>}
          {picture && <button onClick={() => extract(doc.id, object)}>Extract</button>}
          {picture && <button data-testid="crop" onClick={() => store.set({ cropping: true })} disabled={off}>Crop</button>}
          <button aria-label="Rotate a quarter turn" title="Rotate 90°" data-testid="turn" onClick={() => turnBy(object, 90)} disabled={off}><span className="icon">↻</span></button>
          <button aria-label="Flip left to right" title="Flip left to right" aria-pressed={look.flip_h} data-testid="flip-h" onClick={() => void store.changeObject({ flip_h: !look.flip_h })} disabled={off}><span className="icon">⇄</span></button>
          <button aria-label="Flip top to bottom" title="Flip top to bottom" aria-pressed={look.flip_v} onClick={() => void store.changeObject({ flip_v: !look.flip_v })} disabled={off}><span className="icon">⇅</span></button>
          <button aria-expanded={fading} onClick={() => setFading(!fading)}>Opacity</button>
          <button onClick={() => void store.duplicate()} disabled={off}>Duplicate</button>
          <button data-testid="delete" onClick={() => void store.removeObject()} disabled={off}>Delete</button>
          {object.modified && object.origin !== 'added' && (
            <button data-testid="reset" onClick={() => void store.resetObject(object)} disabled={off}>Reset</button>
          )}
          {fading && <Opacity value={look.opacity} />}
        </>
      )}
      <output className="numbers">
        {Math.round(Math.hypot(look.quad[1][0] - look.quad[0][0], look.quad[1][1] - look.quad[0][1]) * doc.pages[object.page].scale)}
        {' × '}
        {Math.round(Math.hypot(look.quad[3][0] - look.quad[0][0], look.quad[3][1] - look.quad[0][1]) * doc.pages[object.page].scale)} pt
        {Math.abs(angleOf(look.quad)) > 0.05 && ` · ${angleOf(look.quad).toFixed(1)}°`}
      </output>
    </div>
  )
}

/** Shown while sliding, saved on release. */
export function Opacity({ value }: { value: number }) {
  return (
    <label className="opacity">
      <span>{Math.round(value * 100)}%</span>
      <input
        type="range" min={0} max={100} value={Math.round(value * 100)} aria-label="Opacity"
        onChange={(e) => store.draftObject({ opacity: Number(e.target.value) / 100 })}
        onPointerUp={() => void store.saveDraft()}
        onKeyUp={() => void store.saveDraft()}
        onBlur={() => void store.saveDraft()}
      />
    </label>
  )
}
