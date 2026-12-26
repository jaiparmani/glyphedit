import { describe, expect, it } from 'vitest'
import type { PageObject, Quad } from '../types'
import { filterImages, imagePages, isChanged, numberByPage, pendingNote, sizeInMm } from './imageList'

const image = (id: string, page: number, extra: Partial<PageObject> = {}) =>
  ({ id, page, modified: false, visible: true, origin: 'native', ...extra }) as PageObject

const images = [
  image('c', 2),
  image('a', 0),
  image('b', 0, { modified: true }),
  image('d', 2, { visible: false }),
  image('e', 3, { origin: 'added' }),
]
const ids = (list: PageObject[]) => list.map((o) => o.id)

describe('image list', () => {
  it('lists only pages with images, in order', () => {
    expect(imagePages(images)).toEqual([0, 2, 3])
    expect(imagePages([])).toEqual([])
  })

  it('counts edits, deletions and additions as changed', () => {
    expect(ids(images.filter(isChanged))).toEqual(['b', 'd', 'e'])
  })

  it('filters by page and by change, in page order', () => {
    expect(ids(filterImages(images, { page: null, changedOnly: false }))).toEqual(['a', 'b', 'c', 'd', 'e'])
    expect(ids(filterImages(images, { page: 2, changedOnly: false }))).toEqual(['c', 'd'])
    expect(ids(filterImages(images, { page: 2, changedOnly: true }))).toEqual(['d'])
    expect(ids(filterImages(images, { page: null, changedOnly: true }))).toEqual(['b', 'd', 'e'])
  })

  it('shows every page when the chosen one has no images left', () => {
    expect(filterImages(images, { page: 1, changedOnly: false })).toHaveLength(5)
  })

  it('does not reorder the list it was given', () => {
    filterImages(images, { page: null, changedOnly: false })
    expect(ids(images)).toEqual(['c', 'a', 'b', 'd', 'e'])
  })

  it('numbers the images of each page', () => {
    expect([...numberByPage(filterImages(images, { page: null, changedOnly: false })).values()]).toEqual([1, 2, 1, 2, 1])
  })

  it('measures a turned picture along its sides, in millimetres', () => {
    const turned: Quad = [[0, 0], [0, 144], [-72, 144], [-72, 0]]
    expect(sizeInMm(turned, 1)).toBe('51 × 25 mm')
    expect(sizeInMm([[0, 0], [20, 0], [20, 10], [0, 10]], 0.5)).toBe('3.5 × 1.8 mm')
  })

  it('words the note about unsearched pages', () => {
    expect(pendingNote(1)).toBe('1 scanned page not searched yet')
    expect(pendingNote(3)).toBe('3 scanned pages not searched yet')
  })
})
