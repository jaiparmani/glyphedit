import { describe, expect, it } from 'vitest'
import { dispositionName } from './api'

describe('download names', () => {
  it('reads plain and UTF-8 forms', () => {
    expect(dispositionName('attachment; filename="page.png"', 'x')).toBe('page.png')
    expect(dispositionName("attachment; filename*=UTF-8''caf%C3%A9.pdf", 'x')).toBe('café.pdf')
    expect(dispositionName(null, 'x.png')).toBe('x.png')
  })
})
