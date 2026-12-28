import { pickPicture } from '../state/files'
import { store, useStore, type EditMode } from '../state/store'

export const MODES: [EditMode, string, string][] = [
  ['select', 'Select', 'V'], ['text', 'Edit text', 'T'], ['image', 'Edit image', 'I'], ['add', 'Add image', 'A'],
  ['draw', 'Draw', 'D'], ['pan', 'Pan', 'H'],
]

export function chooseMode(mode: EditMode) {
  void store.setMode(mode)
  // Opened here, while the browser still counts this as the person's own click.
  if (mode === 'add') pickPicture((file) => void store.addImage(file))
}

/** Takes the place of the other bars on phones while the keyboard is up. */
export function TypingBar() {
  const typing = useStore((s) => !!s.session && s.editing)
  const busy = useStore((s) => !!s.busy)
  if (!typing) return null
  // Pressing a button must not close the keyboard before the button acts.
  const stay = { onPointerDown: (e: { preventDefault(): void }) => e.preventDefault(), disabled: busy }
  return (
    <div className="typing" role="group" aria-label="Typing">
      <button {...stay} data-testid="typing-cancel" onClick={store.cancel}>Cancel</button>
      <button {...stay} data-testid="typing-done" className="primary" onClick={() => void store.commit()}>Done</button>
    </div>
  )
}

export function ModeBar() {
  const mode = useStore((s) => s.mode)
  const doc = useStore((s) => s.doc)!
  const readOnly = !!doc.blocked || doc.restricted
  return (
    <div className="modes" role="group" aria-label="Mode">
      {MODES.map(([value, label, key]) => (
        <button
          key={value} data-testid={`mode-${value}`} aria-pressed={mode === value} title={`${label} (${key})`}
          disabled={readOnly && value !== 'select' && value !== 'pan'} onClick={() => chooseMode(value)}
        >
          {label}
        </button>
      ))}
    </div>
  )
}
