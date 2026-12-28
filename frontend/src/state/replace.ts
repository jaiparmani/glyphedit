import type { Edit, Region } from '../types'

export interface Options {
  matchCase: boolean
  wholeWord: boolean
}

export interface Hit {
  page: number
  regionId: string
  before: string
  after: string
  confidence: number
}

const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

export function pattern(find: string, { matchCase, wholeWord }: Options): RegExp | null {
  const words = find.trim().split(/\s+/).filter(Boolean).map(escape)
  if (!words.length) return null
  const body = words.join('\\s+')
  // \b only knows Latin letters, so look for neighbouring letters or digits of any script.
  const source = wholeWord ? `(?<![\\p{L}\\p{M}\\p{N}_])${body}(?![\\p{L}\\p{M}\\p{N}_])` : body
  return new RegExp(source, matchCase ? 'gu' : 'giu')
}

/** Lines whose text would change, with edits already made taken into account. */
export function findHits(page: number, regions: Region[], edits: Edit[], find: string, replacement: string, options: Options): Hit[] {
  const expression = pattern(find, options)
  if (!expression) return []
  const here = edits.filter((e) => e.page === page)
  const edited = new Map(here.map((e) => [e.region_id, e]))
  const byId = new Map(regions.map((r) => [r.id, r]))
  const covered = new Set<string>()
  for (const e of here) {
    const region = byId.get(e.region_id)
    if (!region) continue
    // A line is taken when its paragraph or one of its words is edited.
    if (region.parent) covered.add(region.parent)
    region.children.forEach((id) => covered.add(id))
  }
  const hits: Hit[] = []
  for (const region of regions) {
    const edit = edited.get(region.id)
    if (!edit && (region.level !== 'line' || covered.has(region.id))) continue
    const before = edit ? edit.text : region.text
    // A function, so that $ in the new text means nothing special.
    const after = before.replace(expression, () => replacement)
    if (after !== before) hits.push({ page, regionId: region.id, before, after, confidence: region.confidence })
  }
  return hits
}
