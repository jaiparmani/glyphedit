import { useEffect, useState } from 'react'
import { sibling } from '../state/fonts'
import type { Session } from '../state/session'
import { store, useStore } from '../state/store'
import type { Align, Style } from '../types'

const ALIGN: [Align, string][] = [['left', 'Left'], ['center', 'Center'], ['right', 'Right'], ['justify', 'Justify']]

/** A number input that can be cleared and retyped without jumping. */
function NumberField(props: { label: string; value: number; step: number; min?: number; max?: number; onChange: (v: number) => void }) {
  const shown = String(Math.round(props.value * 100) / 100)
  const [draft, setDraft] = useState(shown)
  const [focused, setFocused] = useState(false)
  useEffect(() => {
    if (!focused) setDraft(shown)
  }, [shown, focused])
  return (
    <label className="field">
      <span>{props.label}</span>
      <input
        type="number"
        value={focused ? draft : shown}
        step={props.step}
        min={props.min}
        max={props.max}
        onFocus={() => {
          setDraft(shown)
          setFocused(true)
        }}
        onBlur={() => setFocused(false)}
        onChange={(e) => {
          setDraft(e.target.value)
          const value = e.target.valueAsNumber
          if (Number.isFinite(value) && (props.min === undefined || value >= props.min)) props.onChange(value)
        }}
      />
    </label>
  )
}

function ColorField({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const [draft, setDraft] = useState(value)
  useEffect(() => setDraft(value), [value])
  return (
    <div className="field color">
      <span>Colour</span>
      <div>
        <input type="color" aria-label="Text colour" value={value} onChange={(e) => onChange(e.target.value)} />
        <input
          type="text"
          aria-label="Text colour as hex"
          value={draft}
          maxLength={7}
          spellCheck={false}
          onChange={(e) => {
            setDraft(e.target.value)
            if (/^#[0-9a-f]{6}$/i.test(e.target.value)) onChange(e.target.value.toLowerCase())
          }}
          onBlur={() => setDraft(value)}
        />
      </div>
    </div>
  )
}

export function StylePanel({ session, style }: { session: Session; style: Style }) {
  const fonts = useStore((s) => s.fonts)
  const set = (change: Partial<Style>) => store.change({ style: { ...style, ...change } })
  const font = fonts.find((f) => f.id === style.font_id)
  const bold = sibling(fonts, style.font_id, 'bold')
  const italic = sibling(fonts, style.font_id, 'italic')

  const toggle = (label: string, checked: boolean, change: (v: boolean) => void, help?: string) => (
    <label className="check">
      <input type="checkbox" checked={checked} onChange={(e) => change(e.target.checked)} />
      <span>{label}{help && <small>{help}</small>}</span>
    </label>
  )

  return (
    <section aria-labelledby="style-title">
      <h3 id="style-title">Text style</h3>
      <div className="row-buttons">
        <button aria-pressed={!!font && font.weight >= 600} disabled={!bold} onClick={() => bold && set({ font_id: bold.id })}><b>Bold</b></button>
        <button aria-pressed={!!font?.italic} disabled={!italic} onClick={() => italic && set({ font_id: italic.id })}><i>Italic</i></button>
      </div>
      <div className="row-buttons" role="group" aria-label="Alignment">
        {ALIGN.map(([value, label]) => (
          <button key={value} aria-pressed={style.align === value} onClick={() => set({ align: value })}>{label}</button>
        ))}
      </div>
      <div className="fields">
        <NumberField label="Size (px)" value={style.size} step={0.5} min={1} onChange={(size) => set({ size })} />
        <ColorField value={style.color} onChange={(color) => set({ color })} />
        <NumberField label="Letter spacing" value={style.letter_spacing} step={0.1} onChange={(letter_spacing) => set({ letter_spacing })} />
        <NumberField label="Line spacing (px)" value={style.line_height} step={0.5} min={1} onChange={(line_height) => set({ line_height })} />
        <NumberField label="Baseline (px)" value={style.baseline} step={0.5} onChange={(baseline) => set({ baseline })} />
        <NumberField label="Width (%)" value={style.stretch * 100} step={1} min={10} max={400} onChange={(v) => set({ stretch: v / 100 })} />
      </div>
      {toggle('Wrap inside the box', style.wrap, (wrap) => set({ wrap }))}
      {toggle('Shrink to fit', style.fit === 'shrink', (on) => set({ fit: on ? 'shrink' : 'none' }))}
      {toggle('Match scan texture', style.texture, (texture) => set({ texture }))}
      {toggle('Reuse original letters', style.reuse, (reuse) => set({ reuse }), 'Builds words from letters already printed on this page when it can.')}
      {toggle('Keep bold and italic words', style.mixed, (mixed) => set({ mixed }), 'Turn off to set the whole text in one style.')}
      {session.region.level === 'paragraph' && <p className="hint">Enter adds a line. Ctrl/⌘ Enter saves.</p>}
    </section>
  )
}
