import { describe, expect, it } from 'vitest'
import type { Edit, Quad, Region, Style } from '../types'
import { sibling } from './fonts'
import { related, resolveTarget, shownRegions } from './regions'
import { applyMatch, isDirty, startSession } from './session'

const quad = (x: number, y = 0, w = 10): Quad => [[x, y], [x + w, y], [x + w, y + 10], [x, y + 10]]
const region = (id: string, level: Region['level'], parent: string | null, children: string[], q = quad(0)): Region => ({
  id, level, parent, children, quad: q, text: id, angle: 0, confidence: 0.9, align: 'left', mode: 'image',
})
const regions = [
  region('p', 'paragraph', null, ['l'], quad(0, 0, 30)),
  region('l', 'line', 'p', ['a', 'b'], quad(0, 0, 30)),
  region('a', 'word', 'l', [], quad(0)),
  region('b', 'word', 'l', [], quad(20)),
  region('other', 'line', null, []),
]
const byId = new Map(regions.map((r) => [r.id, r]))
const style: Style = {
  font_id: 'f', size: 20, color: '#000000', letter_spacing: 0, line_height: 24, baseline: 16,
  align: 'left', stretch: 1, wrap: false, fit: 'none', texture: true, reuse: true, mixed: true,
}
const edit = (id: string, q: Quad): Edit => ({ region_id: id, page: 0, original_text: id, text: 'new', quad: q, style })

describe('overlapping regions', () => {
  it('finds ancestors and descendants but not siblings', () => {
    expect(related(byId.get('a')!, byId).sort()).toEqual(['l', 'p'])
    expect(related(byId.get('p')!, byId).sort()).toEqual(['a', 'b', 'l'])
  })

  it('selects the edited child or parent instead', () => {
    expect(resolveTarget(byId.get('l')!, byId, [edit('a', quad(0))])).toBe('a')
    expect(resolveTarget(byId.get('a')!, byId, [edit('p', quad(0, 0, 30))])).toBe('p')
    expect(resolveTarget(byId.get('b')!, byId, [edit('a', quad(0))])).toBe('b')
  })

  it('picks the edited word under the pointer when there are several', () => {
    const edits = [edit('a', quad(0)), edit('b', quad(20))]
    expect(resolveTarget(byId.get('l')!, byId, edits, [25, 5])).toBe('b')
  })

  it('marks covered regions and draws edited ones at every level, where they are now', () => {
    const shown = shownRegions(regions, [edit('a', quad(50))], 'line')
    expect(shown.map((s) => [s.region.id, s.blocked, s.edited])).toEqual([
      ['l', true, false], ['other', false, false], ['a', false, true],
    ])
    expect(shown[2].quad).toEqual(quad(50))
    expect(shown[2].text).toBe('new')
  })
})

describe('edit session', () => {
  it('is unchanged until text, style or position differ', () => {
    const session = startSession(regions[1], undefined)
    expect(isDirty(session)).toBe(false)
    expect(isDirty({ ...session, text: 'x' })).toBe(true)
    expect(isDirty({ ...session, quad: quad(1, 0, 30) })).toBe(true)
    const measured = { ...session, style, base: { ...session.base, style } }
    expect(isDirty({ ...measured, style: { ...style } })).toBe(false)
    expect(isDirty({ ...measured, style: { ...style, size: 21 } })).toBe(true)
  })

  it('keeps colour and alignment when a font match is chosen', () => {
    const match = {
      font: { id: 'g', family: 'G', style: 'Regular', weight: 400, italic: false, source: 'system' as const },
      score: 0.9,
      style: { ...style, font_id: 'g', size: 22 },
      like: null,
    }
    expect(applyMatch({ ...style, color: '#ff0000', align: 'center', mixed: false }, match)).toMatchObject({
      font_id: 'g', size: 22, color: '#ff0000', align: 'center', mixed: false,
    })
  })
})

describe('bold and italic', () => {
  const face = (id: string, weight: number, italic = false, family = 'F') => ({
    id, weight, italic, family, style: id, source: 'system' as const,
  })
  const fonts = [face('r', 400), face('m', 500), face('b', 700), face('x', 900), face('i', 400, true), face('z', 700, false, 'Other')]

  it('chooses the nearest sibling in the same family', () => {
    expect(sibling(fonts, 'r', 'bold')?.id).toBe('b')
    expect(sibling(fonts, 'x', 'bold')?.id).toBe('r')
    expect(sibling(fonts, 'r', 'italic')?.id).toBe('i')
    expect(sibling(fonts, 'z', 'bold')).toBeNull()
  })
})
