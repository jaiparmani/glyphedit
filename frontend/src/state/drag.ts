import type { KonvaEventObject } from 'konva/lib/Node'
import { toPage } from '../geometry'
import type { Point } from '../types'
import { store } from './store'

type Press = KonvaEventObject<MouseEvent | TouchEvent>

interface Drag {
  /** Both points are in page pixels. Called only once the pointer has really moved. */
  move: (from: Point, to: Point, event: PointerEvent) => void
  end?: (moved: boolean) => void
  /** A second finger turned the drag into a pinch. */
  cancel?: () => void
}

let justMoved = false
/** Whether the press that just ended was a drag, so it is not also a click. */
export const panned = () => justMoved
export const newPress = () => void (justMoved = false)

let stop: ((cancelled: boolean) => void) | null = null

/** Give up the drag in progress, if any. */
export const cancelDrag = () => stop?.(true)

const SLACK = 3

/** Follow the pointer across the whole window until it is released. */
export function follow(e: Press, drag: Drag) {
  const stage = e.target.getStage()
  if (!stage || ('button' in e.evt && e.evt.button !== 0)) return
  if ('touches' in e.evt && e.evt.touches.length > 1) return
  e.cancelBubble = true
  cancelDrag()
  const box = stage.container().getBoundingClientRect()
  const at = (event: { clientX: number; clientY: number }): Point =>
    toPage(store.get().view, [event.clientX - box.left, event.clientY - box.top])
  const first = 'touches' in e.evt ? e.evt.touches[0] : e.evt
  const from = at(first)
  let moved = false
  justMoved = false
  let latest: PointerEvent | null = null
  let frame = 0
  const flush = () => {
    frame = 0
    if (latest) drag.move(from, at(latest), latest)
    latest = null
  }
  const move = (event: PointerEvent) => {
    if (!moved && Math.hypot(event.clientX - first.clientX, event.clientY - first.clientY) < SLACK) return
    moved = justMoved = true
    latest = event
    // At most one update per frame, however fast the pointer reports.
    frame ||= requestAnimationFrame(flush)
  }
  const finish = (cancelled: boolean) => {
    window.removeEventListener('pointermove', move)
    window.removeEventListener('pointerup', up)
    window.removeEventListener('pointercancel', abort)
    cancelAnimationFrame(frame)
    stop = null
    if (cancelled) return drag.cancel?.()
    if (latest) flush()
    drag.end?.(moved)
  }
  const up = () => finish(false)
  const abort = () => finish(true)
  stop = finish
  window.addEventListener('pointermove', move)
  window.addEventListener('pointerup', up)
  window.addEventListener('pointercancel', abort)
}

/** Fingers need larger targets than a mouse. */
export const coarse = () => window.matchMedia('(pointer: coarse)').matches
