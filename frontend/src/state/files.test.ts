import { describe, expect, it } from 'vitest'
import { countPixels } from './files'

const bytes = (...parts: number[][]) => new Blob([new Uint8Array(parts.flat())])
const two = (n: number) => [n >> 8, n & 255]

describe('countPixels', () => {
  it('reads the size of a JPEG behind its other segments', async () => {
    const exif = [0xff, 0xe1, ...two(10), 1, 2, 3, 4, 5, 6, 7, 8]
    const tables = [0xff, 0xc4, ...two(4), 9, 9]
    const frame = [0xff, 0xc0, ...two(17), 8, ...two(6048), ...two(8064), 3]
    expect(await countPixels(bytes([0xff, 0xd8], exif, tables, frame))).toBe(6048 * 8064)
  })
  it('reads the size of a PNG', async () => {
    const start = [0x89, 0x50, 0x4e, 0x47, 13, 10, 26, 10, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52]
    expect(await countPixels(bytes(start, [0, 0, ...two(400)], [0, 0, ...two(300)]))).toBe(120000)
  })
  it('does not guess', async () => {
    expect(await countPixels(bytes([0xff, 0xd8, 0xff]))).toBeNull()
    expect(await countPixels(new Blob(['RIFF....WEBP']))).toBeNull()
  })
})
