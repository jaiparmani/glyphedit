import { fontUrl } from '../api'
import type { FontInfo } from '../types'

export const fontFamily = (id: string) => `ge-${id.replace(/[^a-zA-Z0-9_-]/g, (c) => `_${c.charCodeAt(0)}`)}`

const loading = new Map<string, Promise<string>>()

/** Loads a font file once and resolves to the CSS family name for it. */
export function loadFont(id: string): Promise<string> {
  let promise = loading.get(id)
  if (!promise) {
    const family = fontFamily(id)
    const face = new FontFace(family, `url("${fontUrl(id)}")`)
    promise = face.load().then(() => {
      document.fonts.add(face)
      return family
    })
    promise.catch(() => loading.delete(id))
    loading.set(id, promise)
  }
  return promise
}

const isBold = (f: FontInfo) => f.weight >= 600

/** The closest face in the same family with bold or italic flipped. */
export function sibling(fonts: FontInfo[], id: string, toggle: 'bold' | 'italic'): FontInfo | null {
  const current = fonts.find((f) => f.id === id)
  if (!current) return null
  const family = fonts.filter((f) => f.family === current.family && f.id !== id)
  if (toggle === 'italic') {
    const options = family.filter((f) => f.italic !== current.italic)
    return nearest(options, current.weight)
  }
  const options = family.filter((f) => f.italic === current.italic && isBold(f) !== isBold(current))
  return nearest(options, isBold(current) ? 400 : 700)
}

const nearest = (fonts: FontInfo[], weight: number) =>
  [...fonts].sort((a, b) => Math.abs(a.weight - weight) - Math.abs(b.weight - weight))[0] ?? null
