import { memo } from 'react'
import { Circle, Group, Line, Rect, Shape } from 'react-konva'
import type { KonvaEventObject } from 'konva/lib/Node'
import { center, midpoint, moveQuad, quadSize, resizeQuad, rotateQuad, type ResizeHandle } from '../geometry'
import { coarse, follow } from '../state/drag'
import {
  FULL, angleOf, cropResize, cropSlide, pickAt, placement, resizeLocked, shapeOf, snapAngle, snapMove, snapPoint,
  snapTargets, type Shape as Look,
} from '../state/objects'
import { store, useStore } from '../state/store'
import type { PageObject, Point, Quad } from '../types'

const ACCENT = '#0b84d8'
type Press = KonvaEventObject<MouseEvent | TouchEvent>

/** A picture as it will look: cut to its frame, turned, flipped and faded. */
export function Picture({ image, look, ghost }: { image: HTMLImageElement; look: Look; ghost?: boolean }) {
  return (
    <Shape
      listening={false}
      perfectDrawEnabled={false}
      sceneFunc={(context) => {
        const ctx = context._context
        const draw = (alpha: number, clip: boolean) => {
          ctx.save()
          if (clip) {
            ctx.beginPath()
            look.quad.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)))
            ctx.closePath()
            ctx.clip()
          }
          ctx.globalAlpha = alpha
          ctx.transform(...placement(look))
          ctx.drawImage(image, 0, 0, 1, 1)
          ctx.restore()
        }
        if (ghost) draw(0.3, false)
        draw(look.opacity, true)
      }}
    />
  )
}

/** A drawing inside the frame it has been given. */
export function Stroke({ object, look }: { object: PageObject; look: Look }) {
  const s = object.stroke
  if (!s) return null
  const [x0, y0, x1, y1] = s.box
  const m = placement({ ...look, crop: FULL })
  const points = s.points.map(([x, y]): Point => [(x - x0) / (x1 - x0), (y - y0) / (y1 - y0)])
  const grown = Math.sqrt(Math.abs(m[0] * m[3] - m[1] * m[2]) / ((x1 - x0) * (y1 - y0)))
  return (
    <Line
      points={points.flatMap(([u, v]) => [m[0] * u + m[2] * v + m[4], m[1] * u + m[3] * v + m[5]])}
      stroke={s.color}
      strokeWidth={s.width * grown}
      opacity={look.opacity}
      lineCap="round"
      lineJoin="round"
      listening={false}
    />
  )
}

const cursor = (value: string) => (e: KonvaEventObject<MouseEvent>) => {
  const container = e.target.getStage()?.container()
  if (container) container.style.cursor = value
}

/** Outline of a picture that is not selected. */
export const ObjectShape = memo(function ObjectShape({ object, hovered, outlined, onHover, onPress }: {
  object: PageObject
  hovered: boolean
  outlined: boolean
  onHover: (id: string | null) => void
  onPress: (e: Press, object: PageObject) => void
}) {
  const color = object.locked ? '#8b93a7' : object.modified ? '#0b8a5f' : ACCENT
  return (
    <Line
      points={object.quad.flat()}
      closed
      stroke={hovered || outlined ? color : undefined}
      strokeWidth={hovered ? 2.5 : 1.5}
      dash={!hovered && object.origin === 'vision' ? [6, 4] : undefined}
      strokeScaleEnabled={false}
      fill={hovered ? `${color}1f` : '#00000000'}
      hitStrokeWidth={8}
      perfectDrawEnabled={false}
      onMouseEnter={(e) => {
        cursor(object.locked ? 'not-allowed' : 'pointer')(e)
        onHover(object.id)
      }}
      onMouseLeave={(e) => {
        cursor('default')(e)
        onHover(null)
      }}
      onMouseDown={(e) => onPress(e, object)}
    />
  )
})

/** Move the selected object with the pointer, pulled onto nearby lines. */
export function dragObject(e: Press, id: string, others: Quad[], fresh = false) {
  const { doc, page } = store.get()
  if (!doc) return
  const size = doc.pages[page]
  const targets = snapTargets(size.width, size.height, others)
  let start: Quad | null = null
  follow(e, {
    move(from, to, event) {
      const now = store.get()
      const o = now.objects.find((v) => v.id === id)
      if (now.selected !== id || !o || o.locked) return
      start ??= shapeOf(o, now.draft).quad
      let [dx, dy] = [to[0] - from[0], to[1] - from[1]]
      if (event.shiftKey) Math.abs(dx) > Math.abs(dy) ? (dy = 0) : (dx = 0)
      const moved = moveQuad(start, dx, dy)
      const { quad, guides } = now.snap && !event.altKey ? snapMove(moved, targets, 7 / now.view.scale) : { quad: moved, guides: [] }
      store.draftObject({ quad }, guides)
    },
    end(moved) {
      store.set({ guides: [] })
      if (moved) void store.saveDraft()
      else if (!fresh) {
        // A still click on the selected object reaches the one underneath.
        const now = store.get()
        const at = e.target.getStage()?.getRelativePointerPosition()
        if (at && !now.draft?.pending && now.selected === id) {
          const next = pickAt(now.objects, [at.x, at.y], id)
          if (next && next !== id) void store.selectObject(next)
        }
      }
    },
    cancel: () => !store.get().draft?.pending && store.cancelDraft(),
  })
}

export function ObjectHandles({ object, others }: { object: PageObject; others: Quad[] }) {
  const scale = useStore((s) => s.view.scale)
  const top0 = useStore((s) => s.view.y)
  const draft = useStore((s) => s.draft)
  const cropping = useStore((s) => s.cropping)
  const look = shapeOf(object, draft)
  const { quad } = look
  const radius = (coarse() ? 8 : 5.5) / scale
  const { w, h } = quadSize(quad)
  // Small objects keep a middle that moves them: no handle takes more than a quarter.
  const reach = Math.min(coarse() ? 30 : 14, Math.max(4, 2 * (Math.min(w, h) * scale / 4 - radius * scale)))

  const top = midpoint(quad[0], quad[1])
  const bottom = midpoint(quad[3], quad[2])
  const up = Math.hypot(top[0] - bottom[0], top[1] - bottom[1]) || 1
  const arm = 30 / scale
  const unit: Point = [(top[0] - bottom[0]) / up, (top[1] - bottom[1]) / up]
  // The knob goes below when there is no room above.
  const above = (top[1] + unit[1] * arm) * scale + top0 > 12
  const foot = above ? top : bottom
  const knob: Point = [foot[0] + unit[0] * arm * (above ? 1 : -1), foot[1] + unit[1] * arm * (above ? 1 : -1)]

  function start(e: Press, handle: ResizeHandle | 'rotate') {
    const { doc, page } = store.get()
    if (!doc) return
    const size = doc.pages[page]
    const begin = shapeOf(object, store.get().draft)
    const angle = angleOf(begin.quad)
    const upright = Math.abs(angle / 90 - Math.round(angle / 90)) < 0.001
    const targets = snapTargets(size.width, size.height, others)
    const grip = typeof handle === 'number' ? begin.quad[handle]
      : handle === 'top' ? midpoint(begin.quad[0], begin.quad[1]) : handle === 'bottom' ? midpoint(begin.quad[2], begin.quad[3])
      : handle === 'left' ? midpoint(begin.quad[0], begin.quad[3]) : midpoint(begin.quad[1], begin.quad[2])
    follow(e, {
      move(from, to, event) {
        const now = store.get()
        if (handle === 'rotate') {
          const middle = center(begin.quad)
          const at = (p: Point) => Math.atan2(p[1] - middle[1], p[0] - middle[0])
          const turn = snapAngle(angle, at(to) - at(from), event.shiftKey)
          return store.draftObject({ quad: rotateQuad(begin.quad, turn, middle) })
        }
        // Measured from the handle itself, so the box does not jump when gripped off-centre.
        const raw: Point = [grip[0] + to[0] - from[0], grip[1] + to[1] - from[1]]
        const corner = typeof handle === 'number'
        const across = Math.abs(Math.round(angle / 90)) % 2 === 1
        const sideways = handle === 'left' || handle === 'right'
        const use = corner ? { x: true, y: true } : { x: sideways !== across, y: sideways === across }
        const { point, guides } = now.snap && upright && !event.altKey
          ? snapPoint(raw, targets, 7 / now.view.scale, use) : { point: raw, guides: [] }
        if (now.cropping) return store.draftObject(cropResize(begin, handle, point), guides)
        const locked = corner && now.aspect !== event.shiftKey
        store.draftObject({ quad: locked ? resizeLocked(begin.quad, handle, point) : resizeQuad(begin.quad, handle, point) }, locked ? [] : guides)
      },
      end(moved) {
        store.set({ guides: [] })
        if (moved && !store.get().cropping) void store.saveDraft()
      },
      cancel: () => !store.get().draft?.pending && store.cancelDraft(),
    })
  }

  function press(e: Press) {
    if (!store.get().cropping) return dragObject(e, object.id, others)
    const begin = shapeOf(object, store.get().draft)
    follow(e, { move: (from, to) => store.draftObject(cropSlide(begin, to[0] - from[0], to[1] - from[1])) })
  }

  const dot = (handle: ResizeHandle | 'rotate', [x, y]: Point, hint: string) => {
    const events = {
      onMouseDown: (e: Press) => start(e, handle),
      onTouchStart: (e: Press) => start(e, handle),
      onMouseEnter: cursor(hint),
      onMouseLeave: cursor('default'),
    }
    const style = { fill: '#fff', stroke: ACCENT, strokeWidth: 2, strokeScaleEnabled: false, hitStrokeWidth: reach }
    return handle === 'rotate' || typeof handle === 'number' ? (
      <Circle key={handle} x={x} y={y} radius={radius} {...style} {...events} />
    ) : (
      <Rect key={handle} x={x} y={y} offsetX={radius} offsetY={radius * 0.6} width={radius * 2} height={radius * 1.2}
        cornerRadius={radius * 0.6} rotation={angleOf(quad) + (handle === 'left' || handle === 'right' ? 90 : 0)} {...style} {...events} />
    )
  }

  // Resize arrows that follow the box's own turn.
  const arrows = ['ns-resize', 'nesw-resize', 'ew-resize', 'nwse-resize']
  const arrow = (degrees: number) => arrows[((Math.round((angleOf(quad) + degrees) / 45) % 4) + 4) % 4]
  const roomy = (length: number) => length * scale > (coarse() ? 90 : 36)

  return (
    <>
      <Line
        points={quad.flat()}
        closed
        stroke={object.locked ? '#8b93a7' : ACCENT}
        strokeWidth={2}
        strokeScaleEnabled={false}
        fill="#00000000"
        onMouseDown={press}
        onTouchStart={press}
        onMouseEnter={cursor(object.locked ? 'default' : 'move')}
        onMouseLeave={cursor('default')}
      />
      {!object.locked && (
        <>
          {!cropping && <Line points={[...foot, ...knob]} stroke={ACCENT} strokeWidth={1} strokeScaleEnabled={false} listening={false} />}
          {!cropping && dot('rotate', knob, 'grab')}
          {roomy(w) && dot('top', top, arrow(0))}
          {roomy(w) && dot('bottom', bottom, arrow(0))}
          {roomy(h) && dot('left', midpoint(quad[3], quad[0]), arrow(90))}
          {roomy(h) && dot('right', midpoint(quad[1], quad[2]), arrow(90))}
          {dot(0, quad[0], arrow(135))}
          {dot(1, quad[1], arrow(45))}
          {dot(2, quad[2], arrow(135))}
          {dot(3, quad[3], arrow(45))}
        </>
      )}
    </>
  )
}

export function Guides() {
  const guides = useStore((s) => s.guides)
  return (
    <Group listening={false}>
      {guides.map((g) => (
        <Line
          key={`${g.axis}${g.at}`}
          points={g.axis === 'x' ? [g.at, g.from, g.at, g.to] : [g.from, g.at, g.to, g.at]}
          stroke="#e5268a"
          strokeWidth={1}
          strokeScaleEnabled={false}
        />
      ))}
    </Group>
  )
}

