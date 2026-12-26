import { quadSize } from '../geometry'
import type { PageObject, Quad } from '../types'

export interface ImageFilter {
  /** Page index, or null for every page. */
  page: number | null
  changedOnly: boolean
}

export const isChanged = (o: PageObject) => o.modified || !o.visible || o.origin === 'added'

/** The pages that have at least one image, in order. */
export const imagePages = (images: PageObject[]) => [...new Set(images.map((o) => o.page))].sort((a, b) => a - b)

/** The images to list, in page order. A page that no longer has images counts as "all pages". */
export function filterImages(images: PageObject[], { page, changedOnly }: ImageFilter): PageObject[] {
  const only = page !== null && images.some((o) => o.page === page) ? page : null
  return images
    .filter((o) => (only === null || o.page === only) && (!changedOnly || isChanged(o)))
    .sort((a, b) => a.page - b.page)
}

/** Each image's position among those of its page, from 1, to tell rows apart. */
export function numberByPage(images: PageObject[]): Map<PageObject, number> {
  const counts = new Map<number, number>()
  return new Map(
    images.map((o) => {
      const n = (counts.get(o.page) ?? 0) + 1
      counts.set(o.page, n)
      return [o, n]
    }),
  )
}

const length = (points: number) => {
  const mm = (points * 25.4) / 72
  return mm < 10 ? String(Math.round(mm * 10) / 10) : String(Math.round(mm))
}

/** The size on the page. `scale` is PDF points per page pixel. */
export function sizeInMm(quad: Quad, scale: number): string {
  const { w, h } = quadSize(quad)
  return `${length(w * scale)} × ${length(h * scale)} mm`
}

export const pendingNote = (n: number) => `${n} scanned ${n === 1 ? 'page' : 'pages'} not searched yet`
