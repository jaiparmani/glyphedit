import { describe, expect, it } from 'vitest'
import type { Edit, Region } from '../types'
import { findHits, pattern } from './replace'

const quad = [[0, 0], [1, 0], [1, 1], [0, 1]] as Region['quad']
const line = (id: string, text: string, parent: string | null = null, children: string[] = []): Region => ({
  id, text, level: 'line', quad, angle: 0, confidence: 0.9, parent, children, align: 'left', mode: 'image',
})
const plain = { matchCase: false, wholeWord: false }
const edit = (region_id: string, text: string, page = 0) => ({ region_id, text, page }) as Edit

describe('find and replace', () => {
  it('finds every line that would change', () => {
    const hits = findHits(2, [line('a', 'Tea at noon, tea at four'), line('b', 'Coffee')], [], 'tea', 'Lunch', plain)
    expect(hits).toEqual([{ page: 2, regionId: 'a', before: 'Tea at noon, tea at four', after: 'Lunch at noon, Lunch at four', confidence: 0.9 }])
  })

  it('treats special characters as text on both sides', () => {
    expect(findHits(0, [line('a', 'Cost (net) $5.00')], [], '(net) $5.00', '$& $1', plain)[0].after).toBe('Cost $& $1')
  })

  it('matches whole words in any script', () => {
    const options = { matchCase: true, wholeWord: true }
    expect(findHits(0, [line('a', 'cat catalogue cat')], [], 'cat', 'dog', options)[0].after).toBe('dog catalogue dog')
    expect('नमक नमकीन'.replace(pattern('नमक', options)!, 'चीनी')).toBe('चीनी नमकीन')
  })

  it('works on what an edit says now and skips lines edited in part', () => {
    const regions = [line('a', 'old tea'), line('b', 'tea', null, ['w']), { ...line('w', 'tea', 'b'), level: 'word' as const }]
    expect(findHits(0, regions, [edit('a', 'new tea')], 'tea', 'x', plain).map((h) => [h.regionId, h.after])).toEqual([['a', 'new x'], ['b', 'x']])
    expect(findHits(0, regions, [edit('w', 'milk')], 'tea', 'x', plain).map((h) => h.regionId)).toEqual(['a'])
    // Edits of other pages do not matter here.
    expect(findHits(0, regions, [edit('w', 'milk', 3)], 'tea', 'x', plain)).toHaveLength(2)
  })

  it('finds nothing for an empty search', () => {
    expect(findHits(0, [line('a', 'x')], [], '  ', 'y', plain)).toEqual([])
  })
})
