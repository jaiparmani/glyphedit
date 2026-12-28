import { sameQuad } from '../geometry'
import type { Edit, Match, Quad, Region, Style } from '../types'

export interface Values {
  text: string
  quad: Quad
  /** null until measured (and always for exact PDF text). */
  style: Style | null
}

export interface Session extends Values {
  region: Region
  base: Values
}

export function startSession(region: Region, edit: Edit | undefined): Session {
  const base: Values = edit
    ? { text: edit.text, quad: edit.quad, style: edit.style }
    : { text: region.text, quad: region.quad, style: null }
  return { region, base, ...base }
}

export const sameStyle = (a: Style | null, b: Style | null) =>
  a === b || (!!a && !!b && (Object.keys(a) as (keyof Style)[]).every((k) => a[k] === b[k]))

export const isDirty = (s: Session) =>
  s.text !== s.base.text || !sameQuad(s.quad, s.base.quad) || !sameStyle(s.style, s.base.style)

/** A match brings its own metrics; the user's colour, alignment and switches stay. */
export function applyMatch(current: Style, match: Match): Style {
  const { color, align, wrap, fit, texture, reuse, mixed } = current
  return { ...match.style, color, align, wrap, fit, texture, reuse, mixed }
}
