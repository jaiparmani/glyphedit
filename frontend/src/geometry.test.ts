import { describe, expect, it } from 'vitest'
import {
  apply, center, cssMatrix3d, dragCorner, fitView, homography, moveQuad, preTranslate, quadSize, rect,
  resizeQuad, rotateQuad, toPage, zoomAt,
} from './geometry'
import type { Point, Quad } from './types'

const trapezoid: Quad = [[100, 50], [400, 80], [390, 190], [110, 140]]
const box: Quad = [[10, 20], [110, 20], [110, 60], [10, 60]]

const near = (a: Point, b: Point) => {
  expect(a[0]).toBeCloseTo(b[0], 6)
  expect(a[1]).toBeCloseTo(b[1], 6)
}
const nearQuad = (a: Quad, b: Quad) => a.forEach((p, i) => near(p, b[i]))

describe('homography', () => {
  it('maps the rectangle corners exactly onto the quad', () => {
    const { w, h } = quadSize(trapezoid)
    const m = homography(rect(w, h), trapezoid)!
    rect(w, h).forEach((corner, i) => near(apply(m, corner), trapezoid[i]))
  })

  it('produces a column-major CSS matrix that maps the same way', () => {
    const m = homography(rect(200, 100), trapezoid)!
    const c = cssMatrix3d(m).slice(9, -1).split(',').map(Number)
    for (const [i, [x, y]] of rect(200, 100).entries()) {
      const w = c[3] * x + c[7] * y + c[15]
      near([(c[0] * x + c[4] * y + c[12]) / w, (c[1] * x + c[5] * y + c[13]) / w], trapezoid[i])
    }
  })

  it('shifts the source with preTranslate', () => {
    const m = homography(rect(200, 100), trapezoid)!
    near(apply(preTranslate(m, 5, -3), [1, 2]), apply(m, [6, -1]))
  })

  it('rejects degenerate quads', () => {
    expect(homography(rect(10, 10), [[0, 0], [0, 0], [0, 0], [0, 0]])).toBeNull()
  })

  it('measures mean edge lengths', () => {
    expect(quadSize(box)).toEqual({ w: 100, h: 40 })
  })
})

describe('moving and resizing', () => {
  it('moves every corner', () => {
    expect(moveQuad(box, 5, -5)[2]).toEqual([115, 55])
  })

  it('resizes one edge and leaves the opposite one', () => {
    nearQuad(resizeQuad(box, 'right', [200, 999]), [[10, 20], [200, 20], [200, 60], [10, 60]])
    nearQuad(resizeQuad(box, 'top', [0, 0]), [[10, 0], [110, 0], [110, 60], [10, 60]])
  })

  it('resizes from a corner', () => {
    nearQuad(resizeQuad(box, 2, [160, 90]), [[10, 20], [160, 20], [160, 90], [10, 90]])
    nearQuad(resizeQuad(box, 0, [0, 0]), [[0, 0], [110, 0], [110, 60], [0, 60]])
  })

  it('resizes a rotated box along its own axes', () => {
    const turned = rotateQuad(box, Math.PI / 2)
    const middle = center(box)
    const target = rotateQuad([[160, 40], [0, 0], [0, 0], [0, 0]], Math.PI / 2, middle)[0]
    nearQuad(resizeQuad(turned, 'right', target), rotateQuad([[10, 20], [160, 20], [160, 60], [10, 60]], Math.PI / 2, middle))
  })

  it('never collapses or flips', () => {
    const squashed = resizeQuad(box, 'right', [-500, 40])
    expect(quadSize(squashed).w).toBeGreaterThan(3)
    expect(squashed[1][0]).toBeGreaterThan(squashed[0][0])
  })

  it('rotates about the centre and keeps the size', () => {
    const turned = rotateQuad(box, 0.7)
    near(center(turned), center(box))
    expect(quadSize(turned).w).toBeCloseTo(100, 6)
    nearQuad(rotateQuad(turned, -0.7), box)
  })

  it('drags a single corner, refusing shapes that fold over', () => {
    expect(dragCorner(box, 2, [130, 70])).toEqual([[10, 20], [110, 20], [130, 70], [10, 60]])
    expect(dragCorner(box, 2, [0, 0])).toBe(box)
  })
})

describe('view', () => {
  it('keeps the page point under the pointer while zooming', () => {
    const view = { scale: 0.5, x: 30, y: 40 }
    near(toPage(zoomAt(view, [200, 150], 3), [200, 150]), toPage(view, [200, 150]))
  })

  it('fits and centres the page', () => {
    expect(fitView(1000, 500, 548, 1000)).toEqual({ scale: 0.5, x: 24, y: 375 })
  })
})
