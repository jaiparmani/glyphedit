import { Circle, Line } from 'react-konva'
import type { KonvaEventObject } from 'konva/lib/Node'
import {
  center, dragCorner, midpoint, moveQuad, resizeQuad, rotateQuad, toPage, type ResizeHandle,
} from '../geometry'
import { store, useStore } from '../state/store'
import type { Point, Quad } from '../types'

type Drag = (start: Quad, from: Point, to: Point) => Quad

/** Follow the pointer across the whole window until it is released. */
function follow(e: KonvaEventObject<MouseEvent | TouchEvent>, drag: Drag) {
  e.cancelBubble = true
  const stage = e.target.getStage()
  const session = store.get().session
  if (!stage || !session) return
  const box = stage.container().getBoundingClientRect()
  const at = (event: MouseEvent | Touch): Point =>
    toPage(store.get().view, [event.clientX - box.left, event.clientY - box.top])
  const first = 'touches' in e.evt ? e.evt.touches[0] : e.evt
  const from = at(first)
  const start = session.quad
  const move = (event: PointerEvent) => store.change({ quad: drag(start, from, at(event)) })
  const end = () => {
    window.removeEventListener('pointermove', move)
    window.removeEventListener('pointerup', end)
    window.removeEventListener('pointercancel', end)
  }
  window.addEventListener('pointermove', move)
  window.addEventListener('pointerup', end)
  window.addEventListener('pointercancel', end)
}

export function Handles({ quad }: { quad: Quad }) {
  const scale = useStore((s) => s.view.scale)
  const perspective = useStore((s) => s.perspective)
  const radius = 6 / scale

  const top = midpoint(quad[0], quad[1])
  const bottom = midpoint(quad[3], quad[2])
  const up = Math.hypot(top[0] - bottom[0], top[1] - bottom[1]) || 1
  const knob: Point = [top[0] + ((top[0] - bottom[0]) / up) * (30 / scale), top[1] + ((top[1] - bottom[1]) / up) * (30 / scale)]

  const handles: [ResizeHandle, Point][] = [
    [0, quad[0]], [1, quad[1]], [2, quad[2]], [3, quad[3]],
    ...(perspective ? [] : ([
      ['top', top], ['right', midpoint(quad[1], quad[2])], ['bottom', bottom], ['left', midpoint(quad[3], quad[0])],
    ] as [ResizeHandle, Point][])),
  ]

  const cursor = (value: string) => (e: KonvaEventObject<MouseEvent>) => {
    const container = e.target.getStage()?.container()
    if (container) container.style.cursor = value
  }

  const dot = (key: string, [x, y]: Point, drag: Drag, hint: string, round = false) => (
    <Circle
      key={key}
      x={x}
      y={y}
      radius={radius}
      cornerRadius={round ? radius : 0}
      fill="#fff"
      stroke="#5145d9"
      strokeWidth={2}
      strokeScaleEnabled={false}
      onMouseDown={(e) => follow(e, drag)}
      onTouchStart={(e) => follow(e, drag)}
      onMouseEnter={cursor(hint)}
      onMouseLeave={cursor('default')}
    />
  )

  const rotate: Drag = (start, from, to) => {
    const middle = center(start)
    const angle = (p: Point) => Math.atan2(p[1] - middle[1], p[0] - middle[0])
    return rotateQuad(start, angle(to) - angle(from), middle)
  }

  return (
    <>
      <Line
        points={quad.flat()}
        closed
        stroke="#5145d9"
        strokeWidth={2}
        strokeScaleEnabled={false}
        fill="#00000000"
        onMouseDown={(e) => follow(e, (start, from, to) => moveQuad(start, to[0] - from[0], to[1] - from[1]))}
        onTouchStart={(e) => follow(e, (start, from, to) => moveQuad(start, to[0] - from[0], to[1] - from[1]))}
        onMouseEnter={cursor('move')}
        onMouseLeave={cursor('default')}
      />
      <Line points={[...top, ...knob]} stroke="#5145d9" strokeWidth={1} strokeScaleEnabled={false} listening={false} />
      {dot('rotate', knob, rotate, 'grab', true)}
      {handles.map(([handle, at]) =>
        dot(
          String(handle),
          at,
          perspective && typeof handle === 'number'
            ? (_s, _f, to) => dragCorner(_s, handle, to)
            : (start, _f, to) => resizeQuad(start, handle, to),
          'pointer',
        ),
      )}
    </>
  )
}
