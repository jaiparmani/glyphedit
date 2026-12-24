import type { Point, Quad } from './types'

/** Row-major 3x3 projective transform. */
export type Matrix = [number, number, number, number, number, number, number, number, number]

/** Corner handles are 0..3 (tl, tr, br, bl); edge handles are named by the side they move. */
export type ResizeHandle = 0 | 1 | 2 | 3 | 'top' | 'right' | 'bottom' | 'left'

export const MIN_SIDE = 4

const sub = (a: Point, b: Point): Point => [a[0] - b[0], a[1] - b[1]]
const length = (v: Point) => Math.hypot(v[0], v[1])
export const midpoint = (a: Point, b: Point): Point => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]

/** The upright rectangle a quad stands for: mean edge lengths. */
export function quadSize(q: Quad): { w: number; h: number } {
  return {
    w: (length(sub(q[1], q[0])) + length(sub(q[2], q[3]))) / 2,
    h: (length(sub(q[3], q[0])) + length(sub(q[2], q[1]))) / 2,
  }
}

export const rect = (w: number, h: number): Quad => [[0, 0], [w, 0], [w, h], [0, h]]

export function center(q: Quad): Point {
  return [q.reduce((s, p) => s + p[0], 0) / q.length, q.reduce((s, p) => s + p[1], 0) / q.length]
}

export function bounds(q: Quad) {
  const xs = q.map((p) => p[0])
  const ys = q.map((p) => p[1])
  const x = Math.min(...xs)
  const y = Math.min(...ys)
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y }
}

function solve(a: number[][], b: number[]): number[] | null {
  const n = b.length
  const m = a.map((row, i) => [...row, b[i]])
  for (let col = 0; col < n; col++) {
    let pivot = col
    for (let r = col + 1; r < n; r++) if (Math.abs(m[r][col]) > Math.abs(m[pivot][col])) pivot = r
    if (Math.abs(m[pivot][col]) < 1e-10) return null
    ;[m[col], m[pivot]] = [m[pivot], m[col]]
    for (let r = 0; r < n; r++) {
      if (r === col) continue
      const factor = m[r][col] / m[col][col]
      for (let c = col; c <= n; c++) m[r][c] -= factor * m[col][c]
    }
  }
  return m.map((row, i) => row[n] / row[i])
}

/** The projective transform taking four source points to four target points. */
export function homography(from: Quad, to: Quad): Matrix | null {
  const a: number[][] = []
  const b: number[] = []
  for (let i = 0; i < 4; i++) {
    const [x, y] = from[i]
    const [u, v] = to[i]
    a.push([x, y, 1, 0, 0, 0, -u * x, -u * y])
    b.push(u)
    a.push([0, 0, 0, x, y, 1, -v * x, -v * y])
    b.push(v)
  }
  const h = solve(a, b)
  return h ? ([...h, 1] as Matrix) : null
}

export function apply(m: Matrix, [x, y]: Point): Point {
  const w = m[6] * x + m[7] * y + m[8]
  return [(m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w]
}

/** m ∘ translate(dx, dy): shifts the source rectangle before mapping it. */
export function preTranslate(m: Matrix, dx: number, dy: number): Matrix {
  return [
    m[0], m[1], m[0] * dx + m[1] * dy + m[2],
    m[3], m[4], m[3] * dx + m[4] * dy + m[5],
    m[6], m[7], m[6] * dx + m[7] * dy + m[8],
  ]
}

/** CSS takes a 4x4 column-major matrix; use with `transform-origin: 0 0`. */
export function cssMatrix3d(m: Matrix): string {
  return `matrix3d(${[m[0], m[3], 0, m[6], m[1], m[4], 0, m[7], 0, 0, 1, 0, m[2], m[5], 0, m[8]].join(',')})`
}

/** A quad that is convex, keeps reading-order winding and has usable sides. */
export function isUsable(q: Quad): boolean {
  if (q.some((p) => !Number.isFinite(p[0]) || !Number.isFinite(p[1]))) return false
  for (let i = 0; i < 4; i++) {
    const a = sub(q[(i + 1) % 4], q[i])
    const b = sub(q[(i + 2) % 4], q[(i + 1) % 4])
    if (length(a) < MIN_SIDE || a[0] * b[1] - a[1] * b[0] <= 0) return false
  }
  return true
}

export const moveQuad = (q: Quad, dx: number, dy: number): Quad => q.map(([x, y]) => [x + dx, y + dy])

export function rotateQuad(q: Quad, radians: number, around: Point = center(q)): Quad {
  const cos = Math.cos(radians)
  const sin = Math.sin(radians)
  return q.map((p) => {
    const [x, y] = sub(p, around)
    return [around[0] + x * cos - y * sin, around[1] + x * sin + y * cos]
  })
}

/**
 * Drag an edge or corner to `target`. The work is done in the box's own upright
 * coordinates, so rotation and perspective are kept. Returns the input if the
 * result would be unusable.
 */
export function resizeQuad(q: Quad, handle: ResizeHandle, target: Point): Quad {
  const { w, h } = quadSize(q)
  const forward = homography(rect(w, h), q)
  const inverse = homography(q, rect(w, h))
  if (!forward || !inverse) return q
  const [x, y] = apply(inverse, target)
  let [left, top, right, bottom] = [0, 0, w, h]
  if (handle === 'left' || handle === 0 || handle === 3) left = Math.min(x, right - MIN_SIDE)
  if (handle === 'right' || handle === 1 || handle === 2) right = Math.max(x, left + MIN_SIDE)
  if (handle === 'top' || handle === 0 || handle === 1) top = Math.min(y, bottom - MIN_SIDE)
  if (handle === 'bottom' || handle === 2 || handle === 3) bottom = Math.max(y, top + MIN_SIDE)
  const next: Quad = ([[left, top], [right, top], [right, bottom], [left, bottom]] as Quad).map((p) => apply(forward, p))
  return isUsable(next) ? next : q
}

/** Perspective mode: move one corner alone. */
export function dragCorner(q: Quad, index: number, target: Point): Quad {
  const next = q.map((p, i): Point => (i === index ? target : p))
  return isUsable(next) ? next : q
}

export const sameQuad = (a: Quad, b: Quad) =>
  a.length === b.length && a.every((p, i) => Math.abs(p[0] - b[i][0]) < 0.01 && Math.abs(p[1] - b[i][1]) < 0.01)

// ---- view (page -> screen) ----

export interface View {
  scale: number
  x: number
  y: number
}

export const MIN_SCALE = 0.02
export const MAX_SCALE = 16
export const toScreen = (v: View, [x, y]: Point): Point => [x * v.scale + v.x, y * v.scale + v.y]
export const toPage = (v: View, [x, y]: Point): Point => [(x - v.x) / v.scale, (y - v.y) / v.scale]

export function zoomAt(v: View, at: Point, factor: number): View {
  const scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, v.scale * factor))
  const [px, py] = toPage(v, at)
  return { scale, x: at[0] - px * scale, y: at[1] - py * scale }
}

export function fitView(pageW: number, pageH: number, viewW: number, viewH: number, margin = 24): View {
  const scale = Math.max(
    MIN_SCALE,
    Math.min(MAX_SCALE, (viewW - margin * 2) / pageW, (viewH - margin * 2) / pageH),
  )
  return { scale, x: (viewW - pageW * scale) / 2, y: (viewH - pageH * scale) / 2 }
}
