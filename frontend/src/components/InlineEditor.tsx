import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type KeyboardEvent } from 'react'
import { cssMatrix3d, homography, preTranslate, quadSize, rect, toScreen, type View } from '../geometry'
import { fontFamily, loadFont } from '../state/fonts'
import type { Session } from '../state/session'
import { store, useStore } from '../state/store'

let measurer: CanvasRenderingContext2D | null = null

/** Where the browser would put the first baseline, and how wide the longest line is. */
function measure(text: string, family: string, size: number, spacing: number, lineHeight: number) {
  measurer ??= document.createElement('canvas').getContext('2d')
  if (!measurer) return { baseline: lineHeight * 0.8, width: 0 }
  measurer.font = `${size}px "${family}"`
  const m = measurer.measureText('Hg')
  const ascent = m.fontBoundingBoxAscent ?? size * 0.8
  const descent = m.fontBoundingBoxDescent ?? size * 0.2
  const width = Math.max(...text.split('\n').map((l) => measurer!.measureText(l).width + l.length * spacing))
  return { baseline: (lineHeight - ascent - descent) / 2 + ascent, width }
}

export function InlineEditor({ session, view, hidden }: { session: Session; view: View; hidden: boolean }) {
  const ref = useRef<HTMLTextAreaElement>(null)
  const adjust = useStore((s) => s.adjust)
  const busy = useStore((s) => s.busy)
  const [loaded, setLoaded] = useState<string | null>(null)
  const { region, style, text, quad } = session
  const exact = region.mode === 'exact'
  const fontId = style?.font_id

  useEffect(() => {
    if (!fontId) return
    let live = true
    loadFont(fontId).then(
      () => live && setLoaded(fontId),
      () => live && store.fail(new Error('That font could not be loaded.')),
    )
    return () => {
      live = false
    }
  }, [fontId])

  useEffect(() => {
    const area = ref.current
    if (!area || adjust) return
    area.focus({ preventScroll: true })
    area.setSelectionRange(area.value.length, area.value.length)
  }, [region.id, adjust])

  // The box in upright page pixels, then adjusted so CSS glyphs land where the render puts them.
  const { w: boxW, h: boxH } = quadSize(quad)
  const stretch = style?.stretch || 1
  const family = fontId ? fontFamily(fontId) : 'sans-serif'
  let size = style?.size ?? boxH * 0.72
  const lineHeight = style?.line_height || size * 1.2
  let spacing = style?.letter_spacing ?? 0
  const wrap = style ? style.wrap : region.level === 'paragraph'
  const width = boxW / stretch
  // Only the cursor is drawn here. On a line with bold words the single font is too narrow, so
  // spread the letters until the text as printed fills its box.
  if (style && !exact && !wrap && region.text) {
    const spare = (boxW / stretch - measure(region.text, family, size, spacing, lineHeight).width) / region.text.length
    if (Math.abs(spare) < size * 0.08) spacing += spare
  }
  const measured = measure(text, family, size, spacing, lineHeight)
  if (!wrap && style?.fit === 'shrink' && measured.width > width) size *= width / measured.width
  const textWidth = wrap ? width : Math.max(width, measured.width + size)
  const align = style?.align ?? 'left'
  const dx = !wrap && align === 'right' ? width - textWidth : !wrap && align === 'center' ? (width - textWidth) / 2 : 0
  const dy = style ? style.baseline - measured.baseline : (boxH - lineHeight) / 2
  const baseHeight = Math.max(boxH - dy, lineHeight)

  const screen = quad.map((p) => toScreen(view, p))
  const matrix = homography(rect(width, boxH), screen)

  useLayoutEffect(() => {
    const area = ref.current
    if (!area) return
    area.style.height = '0px'
    area.style.height = `${Math.max(baseHeight, area.scrollHeight)}px`
  }, [text, size, baseHeight, textWidth, lineHeight, spacing, loaded, adjust])

  if (!matrix || adjust) return null

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    // Keys pressed while an input method is composing belong to the input method.
    if (e.nativeEvent.isComposing || e.keyCode === 229) return
    if (e.key === 'Escape') {
      e.preventDefault()
      store.cancel()
    } else if (e.key === 'Enter') {
      const always = e.metaKey || e.ctrlKey
      if (always || (region.level !== 'paragraph' && !e.shiftKey)) {
        e.preventDefault()
        void store.commit()
      }
    }
  }

  const css: CSSProperties = {
    width: textWidth,
    visibility: hidden ? 'hidden' : 'visible',
    fontFamily: `"${family}", sans-serif`,
    fontSize: size,
    lineHeight: `${lineHeight}px`,
    letterSpacing: spacing,
    textAlign: align,
    transform: cssMatrix3d(preTranslate(matrix, dx, dy)),
    ...(exact ? {} : { caretColor: style?.color ?? '#5145d9' }),
  }

  return (
    <textarea
      ref={ref}
      data-testid="inline-editor"
      aria-label="Edit the selected text"
      className={exact ? 'inline exact' : 'inline'}
      style={css}
      value={text}
      rows={1}
      wrap={wrap ? 'soft' : 'off'}
      spellCheck={false}
      readOnly={!!busy}
      autoCorrect="off"
      autoCapitalize="off"
      onChange={(e) => store.change({ text: e.target.value })}
      onKeyDown={onKeyDown}
      onScroll={(e) => {
        e.currentTarget.scrollTop = 0
        e.currentTarget.scrollLeft = 0
      }}
    />
  )
}
