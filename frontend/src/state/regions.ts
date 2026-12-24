import type { Edit, Level, Point, Quad, Region } from '../types'

/** Every ancestor and descendant of a region. */
export function related(region: Region, byId: Map<string, Region>): string[] {
  const found: string[] = []
  const seen = new Set([region.id])
  for (let id = region.parent; id && !seen.has(id); id = byId.get(id)?.parent ?? null) {
    seen.add(id)
    found.push(id)
  }
  const queue = [...region.children]
  while (queue.length) {
    const id = queue.shift() as string
    if (seen.has(id)) continue
    seen.add(id)
    found.push(id)
    queue.push(...(byId.get(id)?.children ?? []))
  }
  return found
}

export function pointInQuad([x, y]: Point, quad: Quad): boolean {
  let inside = false
  for (let i = 0, j = quad.length - 1; i < quad.length; j = i++) {
    const [xi, yi] = quad[i]
    const [xj, yj] = quad[j]
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

/**
 * The region that should really be selected when `region` is clicked: an edited
 * parent or child takes over, the one under the pointer if there are several.
 */
export function resolveTarget(region: Region, byId: Map<string, Region>, edits: Edit[], at?: Point): string {
  const edited = new Map(edits.map((e) => [e.region_id, e]))
  if (edited.has(region.id)) return region.id
  const owners = related(region, byId).filter((id) => edited.has(id))
  if (!owners.length) return region.id
  return owners.find((id) => at && pointInQuad(at, edited.get(id)!.quad)) ?? owners[0]
}

export interface Shown {
  region: Region
  /** Where it is now (an edit may have moved it). */
  quad: Quad
  text: string
  edited: boolean
  /** Covered by an edit at another level: not selectable itself. */
  blocked: boolean
}

/** Regions to draw: the chosen level, with edited regions of any level on top. */
export function shownRegions(regions: Region[], edits: Edit[], level: Level): Shown[] {
  const byId = new Map(regions.map((r) => [r.id, r]))
  const edited = new Map(edits.map((e) => [e.region_id, e]))
  const covered = new Set<string>()
  for (const id of edited.keys()) {
    const region = byId.get(id)
    if (region) for (const other of related(region, byId)) if (!edited.has(other)) covered.add(other)
  }
  const plain: Shown[] = []
  const marked: Shown[] = []
  for (const region of regions) {
    const edit = edited.get(region.id)
    if (edit) marked.push({ region, quad: edit.quad, text: edit.text, edited: true, blocked: false })
    else if (region.level === level)
      plain.push({ region, quad: region.quad, text: region.text, edited: false, blocked: covered.has(region.id) })
  }
  return [...plain, ...marked]
}
