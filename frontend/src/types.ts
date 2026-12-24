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
}

export interface Doc {
  id: string
  name: string
  kind: 'image' | 'pdf'
  pages: Page[]
  edits: Edit[]
  history: { label: string; time: string; page: number }[]
  cursor: number
  can_undo: boolean
  can_redo: boolean
  blocked: string | null
}

export interface Match {
  font: FontInfo
  score: number
  style: Style
}

export interface Typography {
  style: Style
  matches: Match[]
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
