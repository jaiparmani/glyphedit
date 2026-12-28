import { moveQuad } from '../geometry'
import { isPicture, pickPicture } from './files'
import { shapeOf } from './objects'
import { store, type EditMode } from './store'

const FIELDS = 'textarea, select, input:not([type="checkbox"]):not([type="radio"]):not([type="range"]), dialog, [contenteditable]'
export const inField = (target: EventTarget | null) => target instanceof Element && !!target.closest(FIELDS)

const MODE_KEYS: Record<string, EditMode> = { v: 'select', t: 'text', i: 'image', a: 'add', d: 'draw', h: 'pan' }

export const SHORTCUTS: [string, string][] = [
  ['V T I A D H', 'Select, text, image, add, draw, pan'],
  ['Enter', 'Type in the selected text'],
  ['Arrows', 'Move by 1 pt, with Shift by 10 pt'],
  ['Delete', 'Delete the selected object'],
  ['Ctrl/⌘ D', 'Duplicate'],
  ['Ctrl/⌘ C, V', 'Copy and paste, also onto other pages'],
  ['Ctrl/⌘ Z', 'Undo; with Shift, redo'],
  ['Enter, Esc', 'Finish or cancel a crop or replacement'],
  ['Page Up, Down', 'Previous and next page'],
]

let copied: { doc: string; page: number; id: string; quad: ReturnType<typeof shapeOf>['quad'] } | null = null

function selectedObject() {
  const { objects, selected } = store.get()
  return objects.find((o) => o.id === selected)
}

let nudging = 0

/** Returns true when the key was used. */
export function handleKey(e: KeyboardEvent): boolean {
  const now = store.get()
  if (!now.doc) return false
  const o = selectedObject()
  const command = e.metaKey || e.ctrlKey
  const letter = e.key.toLowerCase()
  if (command) {
    if (letter === 'z') return void (e.shiftKey ? store.redo() : store.undo()), true
    if (letter === 'y' && e.ctrlKey) return void store.redo(), true
    if (letter === 'd' && o && !o.locked) return void store.duplicate(), true
    if (letter === 'c' && o && !o.locked && !window.getSelection()?.toString()) {
      copied = { doc: now.doc.id, page: o.page, id: o.id, quad: shapeOf(o, now.draft).quad }
      return true
    }
    return false
  }
  if (e.key === 'Escape') {
    if (now.session) return store.cancel(), true
    if (now.marking) return store.set({ marking: false }), true
    if (now.cropping && now.draft?.pending) return store.set({ cropping: false }), true
    if (now.cropping || now.draft?.pending) return store.cancelDraft(), true
    if (o) return void store.selectObject(null), true
    return false
  }
  if (e.key === 'PageDown' || e.key === 'PageUp') return void store.setPage(now.page + (e.key === 'PageDown' ? 1 : -1)), true
  if (now.session && !now.editing && !now.doc.blocked && now.session.region.mode === 'image') {
    const button = e.target instanceof Element && !!e.target.closest('button, a, summary, input')
    if (e.key === 'F2' || (e.key === 'Enter' && !button)) return store.type(), true
  }
  const onButton = e.target instanceof Element && !!e.target.closest('button, a, summary, input')
  if (o && !o.locked) {
    if (e.key === 'Enter' && !onButton) {
      if (now.cropping) return now.draft?.pending ? store.set({ cropping: false }) : now.draft ? void store.saveDraft() : store.set({ cropping: false }), true
      if (now.draft?.pending) return void store.applyReplacement('one'), true
    }
    if ((e.key === 'Delete' || e.key === 'Backspace') && !now.busy) return void store.removeObject(), true
    const step = (e.shiftKey ? 10 : 1) / now.doc.pages[now.page].scale
    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]
    if (move && !onButton && !now.cropping) {
      store.draftObject({ quad: moveQuad(shapeOf(o, now.draft).quad, move[0] * step, move[1] * step) })
      // A run of key presses becomes one step in the history.
      clearTimeout(nudging)
      nudging = window.setTimeout(() => void store.saveDraft(), 500)
      return true
    }
  }
  if (e.altKey || e.shiftKey || e.repeat) return false
  const mode = MODE_KEYS[letter]
  if (!mode || now.doc.blocked || now.doc.restricted) return false
  void store.setMode(mode)
  if (mode === 'add') pickPicture((file) => void store.addImage(file))
  return true
}

/** A picture from the clipboard replaces the selected image, or is added to the page. */
export function handlePaste(e: ClipboardEvent): boolean {
  const { doc } = store.get()
  if (!doc || doc.blocked || doc.restricted) return false
  const file = [...(e.clipboardData?.files ?? [])].find(isPicture)
  const o = selectedObject()
  if (file) return void (o?.type === 'image' && !o.locked ? store.tryReplacement(file) : store.addImage(file)), true
  if (copied?.doc === doc.id) return void store.duplicate(copied), true
  return false
}
