/** Mirrors the HTTP API section of docs/ARCHITECTURE.md. */
export type Point = [number, number]
export type Quad = Point[]
export type Level = 'word' | 'line' | 'paragraph'
export type Align = 'left' | 'center' | 'right' | 'justify'
export type Mode = 'image' | 'exact'

export interface FontInfo {
  id: string
  family: string
  style: string
  weight: number
  italic: boolean
  source: 'system' | 'bundled'
}

export interface Style {
  font_id: string
  size: number
  color: string
  letter_spacing: number
  line_height: number
  baseline: number
  align: Align
  stretch: number
  wrap: boolean
  fit: 'none' | 'shrink'
  texture: boolean
  reuse: boolean
  /** Bold and italic words keep their own weight and slant. */
  mixed: boolean
}

export interface Region {
  id: string
  level: Level
  text: string
  quad: Quad
  angle: number
  confidence: number
  parent: string | null
  children: string[]
  align: string
  mode: Mode
  /** The text was put right by hand; `recognised` is what was read. */
  corrected?: boolean
  recognised?: string
}

export interface Note {
  page: number
  region_id: string
  quad: Quad
  original: string
  text: string
}

export interface Edit {
  region_id: string
  page: number
  original_text: string
  text: string
  quad: Quad
  style: Style
}

export interface Page {
  index: number
  width: number
  height: number
  mode: Mode
  version: string
  /** PDF points per page pixel. */
  scale: number
}

export type Fit = 'contain' | 'cover' | 'stretch' | 'original' | 'custom'
export type Crop = [number, number, number, number]

/** Something on a page. Text, vector art and notes share this shape on the server. */
export interface PageObject {
  id: string
  type: 'text' | 'image' | 'vector' | 'annotation' | 'drawing' | 'page'
  page: number
  /** Top-left, top-right, bottom-right, bottom-left, in page pixels. */
  quad: Quad
  origin: 'native' | 'vision' | 'manual' | 'added'
  z: number
  visible: boolean
  modified: boolean
  /** Why it cannot be edited, if it cannot. */
  locked: string | null
  base_quad: Quad | null
  /** The part of the picture the frame shows, as fractions; outside 0..1 is empty. */
  crop: Crop
  fit: Fit
  flip_h: boolean
  flip_v: boolean
  opacity: number
  /** A new picture gets the look of the page around it. */
  blend: boolean
  /** Whether that makes a difference here. */
  blends: boolean
  asset: string | null
  source: { width?: number; height?: number; format?: string; bytes?: number; alpha?: boolean; dpi?: number | null; name?: string }
  digest: string | null
  repeats: number
  confidence: number | null
  kind: 'photo' | 'graphic' | null
  label: string
  stroke: { points: Point[]; box: [number, number, number, number]; color: string; width: number } | null
}

export interface Asset {
  id: string
  name: string
  format: string
  width: number
  height: number
  bytes: number
  alpha: boolean
  dpi: number | null
}

export interface ObjectChange {
  quad?: Quad
  crop?: Crop
  fit?: Fit
  flip_h?: boolean
  flip_v?: boolean
  opacity?: number
  blend?: boolean
  hidden?: boolean
  asset?: string
  scope?: 'one' | 'all'
}

export interface ObjectResult {
  doc: Doc
  id: string | null
  objects: PageObject[]
}

export interface Doc {
  id: string
  name: string
  kind: 'image' | 'pdf'
  pages: Page[]
  edits: Edit[]
  /** Visible corrections beside the text, for pages that must not be altered. */
  notes: Note[]
  objects: { id: string; page: number; type: string }[]
  history: { label: string; time: string; page: number }[]
  cursor: number
  can_undo: boolean
  can_redo: boolean
  blocked: string | null
  /** The PDF's owner does not allow changes. */
  restricted: boolean
  /** Width and height of the photo before it was made smaller to fit in a phone's memory. */
  reduced?: [number, number] | null
}

export interface Match {
  font: FontInfo
  score: number
  style: Style
  /** The office font this one replaces letter for letter, if any. */
  like: string | null
}

export interface Typography {
  style: Style
  matches: Match[]
  /** False when no available font is a real match. */
  sure: boolean
  /** The line mixes weights or italics. */
  mixed: boolean
  words: { text: string; font: FontInfo }[]
  measured: { stroke: number; slant: number; blur: number; line_spacing: number }
}

export interface Sample {
  id: string
  title: string
}

export interface RecentDoc {
  id: string
  name: string
  updated: string | number
  pages: number
}

export type ExportFormat = 'png' | 'jpeg' | 'pdf'
