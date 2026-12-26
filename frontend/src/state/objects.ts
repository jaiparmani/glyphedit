import { bounds, center, isUsable, moveQuad, quadSize, resizeQuad, type ResizeHandle } from '../geometry'
import type { Crop, Fit, ObjectChange, PageObject, Point, Quad } from '../types'

export const FULL: Crop = [0, 0, 1, 1]

/** The look of an object while it is being changed. */
export type Shape = Pick<PageObject, 'quad' | 'crop' | 'fit' | 'flip_h' | 'flip_v' | 'opacity' | 'asset'>

/** Unsaved changes to the selected object. */
export interface Draft {
  id: string
  change: Omit<ObjectChange, 'scope'>
  /** A replacement being tried out: saved only when applied. */
  pending?: { width: number; height: number; dpi: number | null; name: string }
}

export const shapeOf = (o: PageObject, draft?: Draft | null): Shape => {
  const shape = { ...o, ...(draft?.id === o.id ? draft.change : {}) } as PageObject
  const size = draft?.id === o.id ? draft.pending : undefined
  const aspect = aspectOf(size ?? o.source)
  return shape.fit === 'custom' || !aspect ? shape : { ...shape, crop: fitCrop(shape.fit, aspect, shape.quad) }
}

export const aspectOf = (s: { width?: number; height?: number }) => (s.width && s.height ? s.width / s.height : 0)

/** Mirrors fit_crop in objects/model.py. */
export function fitCrop(fit: Fit, aspect: number, quad: Quad): Crop {
  const { w, h } = quadSize(quad)
  if (fit === 'stretch' || fit === 'original' || !w || !h) return FULL
  const ratio = w / h / aspect
  if (ratio > 1 === (fit === 'contain')) return [0.5 - ratio / 2, 0, 0.5 + ratio / 2, 1]
  return [0, 0.5 - 0.5 / ratio, 1, 0.5 + 0.5 / ratio]
}

/** a, b, c, d, e, f as canvas `transform` takes them. */
export type Affine = [number, number, number, number, number, number]

/** From picture fractions to page pixels. */
export function placement({ quad, crop, flip_h, flip_v }: Pick<Shape, 'quad' | 'crop' | 'flip_h' | 'flip_v'>): Affine {
  const [o, r, , b] = quad
  const [x0, y0, x1, y1] = crop
  // u = ku * s + mu places picture fraction s inside the frame.
  const ku = (flip_h ? -1 : 1) / (x1 - x0)
  const kv = (flip_v ? -1 : 1) / (y1 - y0)
  const mu = flip_h ? x1 / (x1 - x0) : -x0 / (x1 - x0)
  const mv = flip_v ? y1 / (y1 - y0) : -y0 / (y1 - y0)
  const u: Point = [r[0] - o[0], r[1] - o[1]]
  const v: Point = [b[0] - o[0], b[1] - o[1]]
  return [u[0] * ku, u[1] * ku, v[0] * kv, v[1] * kv, o[0] + u[0] * mu + v[0] * mv, o[1] + u[1] * mu + v[1] * mv]
}

export const through = ([a, b, c, d, e, f]: Affine, [x, y]: Point): Point => [a * x + c * y + e, b * x + d * y + f]

export function back([a, b, c, d, e, f]: Affine, [x, y]: Point): Point {
  const det = a * d - b * c
  return [(d * (x - e) - c * (y - f)) / det, (a * (y - f) - b * (x - e)) / det]
}

const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v))

/** The crop that keeps the picture still while its frame becomes `quad`. */
export function cropFor(shape: Shape, quad: Quad): Crop {
  const m = placement(shape)
  const [a, , c] = quad
  const p = back(m, a)
  const q = back(m, c)
  return [Math.min(p[0], q[0]), Math.min(p[1], q[1]), Math.max(p[0], q[0]), Math.max(p[1], q[1])]
}

/** Drag a crop handle: the frame follows but never leaves the picture. */
export function cropResize(shape: Shape, handle: ResizeHandle, target: Point): { quad: Quad; crop: Crop; fit: Fit } {
  const m = placement(shape)
  const inside = back(m, target)
  const at = through(m, [clamp(inside[0], 0, 1), clamp(inside[1], 0, 1)])
  const quad = resizeQuad(shape.quad, handle, at)
  const crop = cropFor(shape, quad).map((v, i) => (i < 2 ? Math.max(0, v) : Math.min(1, v))) as Crop
  return { quad: frameFor(shape, crop), crop, fit: 'custom' }
}

/** The frame that shows `crop` with the picture staying where it is. */
export function frameFor(shape: Shape, crop: Crop): Quad {
  const m = placement(shape)
  let [x0, y0, x1, y1] = crop
  if (shape.flip_h) [x0, x1] = [x1, x0]
  if (shape.flip_v) [y0, y1] = [y1, y0]
  return ([[x0, y0], [x1, y0], [x1, y1], [x0, y1]] as Quad).map((p) => through(m, p))
}

/** Slide the picture under a fixed frame. */
export function cropSlide(shape: Shape, dx: number, dy: number): { crop: Crop; fit: Fit } {
  const m = placement(shape)
  const from = back(m, [0, 0])
  const to = back(m, [dx, dy])
  const [x0, y0, x1, y1] = shape.crop
  const slide = (move: number, low: number, high: number) =>
    high - low >= 1 ? 0 : clamp(move, -low, 1 - high)
  const x = slide(from[0] - to[0], x0, x1)
  const y = slide(from[1] - to[1], y0, y1)
  return { crop: [x0 + x, y0 + y, x1 + x, y1 + y], fit: 'custom' }
}

export const angleOf = (q: Quad) => (Math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0]) * 180) / Math.PI

/** Corner drags that keep the sides in proportion, measured from the opposite corner. */
export function resizeLocked(q: Quad, corner: 0 | 1 | 2 | 3, target: Point): Quad {
  const fixed = q[(corner + 2) % 4]
  const d: Point = [q[corner][0] - fixed[0], q[corner][1] - fixed[1]]
  const t: Point = [target[0] - fixed[0], target[1] - fixed[1]]
  const k = (t[0] * d[0] + t[1] * d[1]) / (d[0] * d[0] + d[1] * d[1])
  const { w, h } = quadSize(q)
  const factor = Math.max(k, 4 / Math.min(w, h))
  const next = q.map((p): Point => [fixed[0] + (p[0] - fixed[0]) * factor, fixed[1] + (p[1] - fixed[1]) * factor])
  return isUsable(next) ? next : q
}

/** A quad with the given upright size and angle around a centre. */
export function frame(middle: Point, w: number, h: number, degrees = 0): Quad {
  const t = (degrees * Math.PI) / 180
  const u: Point = [(Math.cos(t) * w) / 2, (Math.sin(t) * w) / 2]
  const v: Point = [(-Math.sin(t) * h) / 2, (Math.cos(t) * h) / 2]
  const [x, y] = middle
  return [
    [x - u[0] - v[0], y - u[1] - v[1]], [x + u[0] - v[0], y + u[1] - v[1]],
    [x + u[0] + v[0], y + u[1] + v[1]], [x - u[0] + v[0], y - u[1] + v[1]],
  ]
}

// ---- snapping ----

export interface Guide {
  axis: 'x' | 'y'
  at: number
  from: number
  to: number
}

interface Target {
  at: number
  from: number
  to: number
}

export interface Targets {
  x: Target[]
  y: Target[]
}

/** Lines to snap to: the page's edges and middle, and those of nearby things. */
export function snapTargets(width: number, height: number, others: Quad[]): Targets {
  const out: Targets = {
    x: [0, width / 2, width].map((at) => ({ at, from: 0, to: height })),
    y: [0, height / 2, height].map((at) => ({ at, from: 0, to: width })),
  }
  for (const quad of others) {
    const b = bounds(quad)
    for (const at of [b.x, b.x + b.w / 2, b.x + b.w]) out.x.push({ at, from: b.y, to: b.y + b.h })
    for (const at of [b.y, b.y + b.h / 2, b.y + b.h]) out.y.push({ at, from: b.x, to: b.x + b.w })
  }
  return out
}

function nearest(values: number[], targets: Target[], reach: number) {
  let best: { move: number; target: Target } | null = null
  for (const target of targets)
    for (const value of values) {
      const move = target.at - value
      if (Math.abs(move) <= reach && (!best || Math.abs(move) < Math.abs(best.move) - 1e-6)) best = { move, target }
    }
  return best
}

const line = (axis: 'x' | 'y', target: Target, low: number, high: number): Guide => ({
  axis, at: target.at, from: Math.min(target.from, low), to: Math.max(target.to, high),
})

/** Pull a moving box onto nearby lines. `reach` is in page pixels. */
export function snapMove(quad: Quad, targets: Targets, reach: number): { quad: Quad; guides: Guide[] } {
  const b = bounds(quad)
  const x = nearest([b.x, b.x + b.w / 2, b.x + b.w], targets.x, reach)
  const y = nearest([b.y, b.y + b.h / 2, b.y + b.h], targets.y, reach)
  const next = moveQuad(quad, x?.move ?? 0, y?.move ?? 0)
  const n = bounds(next)
  return {
    quad: next,
    guides: [
      ...(x ? [line('x', x.target, n.y, n.y + n.h)] : []),
      ...(y ? [line('y', y.target, n.x, n.x + n.w)] : []),
    ],
  }
}

/** Pull a dragged point onto nearby lines, for resizing upright boxes. */
export function snapPoint(point: Point, targets: Targets, reach: number, use = { x: true, y: true }) {
  const x = use.x ? nearest([point[0]], targets.x, reach) : null
  const y = use.y ? nearest([point[1]], targets.y, reach) : null
  const at: Point = [point[0] + (x?.move ?? 0), point[1] + (y?.move ?? 0)]
  return {
    point: at,
    guides: [...(x ? [line('x', x.target, at[1], at[1])] : []), ...(y ? [line('y', y.target, at[0], at[0])] : [])],
  }
}

/** Whole quarter turns attract; `step` rounds to 15°. Radians in and out. */
export function snapAngle(start: number, turn: number, step: boolean): number {
  const degrees = start + (turn * 180) / Math.PI
  const unit = step ? 15 : 90
  const near = Math.round(degrees / unit) * unit
  return step || Math.abs(degrees - near) < 2 ? ((near - start) * Math.PI) / 180 : turn
}

// ---- picking ----

export function contains(q: Quad, [x, y]: Point): boolean {
  let sign = 0
  for (let i = 0; i < 4; i++) {
    const [ax, ay] = q[i]
    const [bx, by] = q[(i + 1) % 4]
    const cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
    if (cross === 0) continue
    if (sign && Math.sign(cross) !== sign) return false
    sign = Math.sign(cross)
  }
  return true
}

/** The topmost object at a point; picking again at the same place goes one deeper. */
export function pickAt(objects: PageObject[], at: Point, selected: string | null): string | null {
  const hits = objects.filter((o) => o.visible && contains(o.quad, at)).sort((a, b) => b.z - a.z)
  if (!hits.length) return null
  return hits[(hits.findIndex((o) => o.id === selected) + 1) % hits.length].id
}

/** Where a new picture goes: at its natural size, but within a share of the page. */
export function placeNew(middle: Point, pixels: { width: number; height: number }, page: { width: number; height: number }): Quad {
  const k = Math.min(1, (page.width * 0.5) / pixels.width, (page.height * 0.5) / pixels.height)
  const [w, h] = [Math.max(8, pixels.width * k), Math.max(8, pixels.height * k)]
  const x = clamp(middle[0], w / 2, page.width - w / 2)
  const y = clamp(middle[1], h / 2, page.height - h / 2)
  return frame([x, y], w, h)
}

export { center }
