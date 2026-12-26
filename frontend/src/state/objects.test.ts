import { describe, expect, it } from 'vitest'
import type { PageObject, Point, Quad } from '../types'
import {
  FULL, angleOf, back, cropFor, cropResize, cropSlide, fitCrop, frame, frameFor, pickAt, placeNew, placement,
  resizeLocked, snapAngle, snapMove, snapPoint, snapTargets, through, type Shape,
} from './objects'

const box = (x: number, y: number, w: number, h: number): Quad => [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
const shape = (values: Partial<Shape> = {}): Shape => ({
  quad: box(100, 100, 200, 100), crop: FULL, fit: 'custom', flip_h: false, flip_v: false, opacity: 1, asset: null, ...values,
})
const near = (a: number[], b: number[]) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 6))
const nearQuad = (a: Quad, b: Quad) => near(a.flat(), b.flat())

describe('fitting', () => {
  it('matches the server', () => {
    near(fitCrop('contain', 1, box(0, 0, 200, 100)), [-0.5, 0, 1.5, 1])
    near(fitCrop('cover', 1, box(0, 0, 200, 100)), [0, 0.25, 1, 0.75])
    near(fitCrop('stretch', 3, box(0, 0, 200, 100)), [0, 0, 1, 1])
  })
})

describe('placement', () => {
  it('puts the shown part into the frame, flipped or not', () => {
    const crop: [number, number, number, number] = [0.2, 0.1, 0.7, 0.9]
    near(through(placement(shape({ crop })), [0.2, 0.1]), [100, 100])
    near(through(placement(shape({ crop })), [0.7, 0.9]), [300, 200])
    near(through(placement(shape({ crop, flip_h: true })), [0.2, 0.1]), [300, 100])
    near(through(placement(shape({ crop, flip_v: true })), [0.7, 0.9]), [300, 100])
  })
  it('can be undone', () => {
    const m = placement(shape({ quad: frame([50, 60], 80, 30, 33), crop: [0.1, 0.2, 0.8, 0.7], flip_h: true }))
    near(back(m, through(m, [0.3, 0.4])), [0.3, 0.4])
  })
})

describe('cropping', () => {
  for (const flip_h of [false, true])
    for (const angle of [0, 40])
      it(`keeps the picture still (flipped ${flip_h}, ${angle}°)`, () => {
        const start = shape({ quad: frame([200, 150], 200, 100, angle), flip_h })
        const target = through(placement(start), flip_h ? [0.75, 0.5] : [0.25, 0.5])
        const next = cropResize(start, 'left', target)
        near(next.crop, flip_h ? [0, 0, 0.75, 1] : [0.25, 0, 1, 1])
        near([...placement({ ...start, ...next })], [...placement(start)])
        nearQuad(frameFor(start, next.crop), next.quad)
      })
  it('stops at the edge of the picture and can grow back', () => {
    const half = shape({ quad: box(100, 100, 100, 100), crop: [0, 0, 0.5, 1] })
    const next = cropResize(half, 'right', [900, 150])
    near(next.crop, [0, 0, 1, 1])
    nearQuad(next.quad, box(100, 100, 200, 100))
    near(cropFor(half, box(100, 100, 200, 100)), [0, 0, 1, 1])
  })
  it('slides within the picture only', () => {
    const half = shape({ crop: [0, 0, 0.5, 1] })
    near(cropSlide(half, -100, 30).crop, [0.25, 0, 0.75, 1])
    near(cropSlide(half, 500, 0).crop, [0, 0, 0.5, 1])
  })
})

describe('resizing', () => {
  it('keeps proportions and the opposite corner', () => {
    const next = resizeLocked(frame([200, 150], 200, 100, 20), 2, [420, 300])
    near(next[0], frame([200, 150], 200, 100, 20)[0])
    expect(Math.hypot(next[1][0] - next[0][0], next[1][1] - next[0][1]) / Math.hypot(next[3][0] - next[0][0], next[3][1] - next[0][1])).toBeCloseTo(2)
    expect(angleOf(next)).toBeCloseTo(20)
  })
  it('never turns inside out', () => {
    const next = resizeLocked(box(0, 0, 100, 50), 2, [-300, -300])
    expect(next[2][0]).toBeGreaterThan(0)
  })
})

describe('snapping', () => {
  const targets = snapTargets(1000, 800, [box(300, 300, 100, 100)])
  it('pulls boxes to the page middle and to neighbours', () => {
    const { quad, guides } = snapMove(box(402, 104, 200, 100), targets, 6)
    expect(quad[0][0]).toBe(400)
    expect(guides).toHaveLength(1)
    expect(snapMove(box(612, 304, 90, 70), targets, 6).quad[0]).toEqual([612, 300])
    expect(snapMove(box(612, 512, 90, 70), targets, 6).guides).toEqual([])
  })
  it('pulls a dragged corner', () => {
    expect(snapPoint([497, 640], targets, 6).point).toEqual([500, 640])
    expect(snapPoint([497, 640], targets, 6, { x: false, y: true }).point).toEqual([497, 640])
  })
  it('settles on quarter turns', () => {
    expect(snapAngle(0, (91 * Math.PI) / 180, false)).toBeCloseTo(Math.PI / 2)
    expect(snapAngle(0, (50 * Math.PI) / 180, false)).toBeCloseTo((50 * Math.PI) / 180)
    expect(snapAngle(10, (25 * Math.PI) / 180, true)).toBeCloseTo((20 * Math.PI) / 180)
  })
})

describe('picking', () => {
  const objects = [
    { id: 'back', z: 0, visible: true, quad: box(0, 0, 300, 300) },
    { id: 'front', z: 1, visible: true, quad: box(100, 100, 50, 50) },
    { id: 'gone', z: 2, visible: false, quad: box(0, 0, 300, 300) },
  ] as PageObject[]
  it('goes through overlapping objects', () => {
    const at: Point = [120, 120]
    expect(pickAt(objects, at, null)).toBe('front')
    expect(pickAt(objects, at, 'front')).toBe('back')
    expect(pickAt(objects, at, 'back')).toBe('front')
    expect(pickAt(objects, [20, 20], null)).toBe('back')
    expect(pickAt(objects, [999, 20], null)).toBeNull()
  })
  it('keeps new pictures on the page', () => {
    const quad = placeNew([10, 10], { width: 4000, height: 2000 }, { width: 1000, height: 1400 })
    nearQuad(quad, box(0, 0, 500, 250))
  })
})
