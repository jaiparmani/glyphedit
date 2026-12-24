import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { Image as KonvaImage, Layer, Stage } from 'react-konva'
import type { KonvaEventObject } from 'konva/lib/Node'
import { imageUrl } from '../api'
import { bounds, fitView, toScreen, zoomAt } from '../geometry'
import { loadImage } from '../state/images'
import { shownRegions } from '../state/regions'
import { store, useStore } from '../state/store'
import type { Point } from '../types'
import { Handles } from './Handles'
import { InlineEditor } from './InlineEditor'
import { RegionShape } from './RegionOverlay'

/** The image for a URL; the previous one stays up while the next loads for the same key. */
function usePageImage(key: string, url: string | null) {
  const [loaded, setLoaded] = useState<{ key: string; image: HTMLImageElement } | null>(null)
  useEffect(() => {
    if (!url) return
    let live = true
    loadImage(url).then(
      (image) => live && setLoaded({ key, image }),
      (error) => live && store.fail(error),
    )
    return () => {
      live = false
    }
  }, [key, url])
  return loaded?.key === key ? loaded.image : null
}

export function Canvas({ onViewport }: { onViewport: (size: { w: number; h: number }) => void }) {
  const doc = useStore((s) => s.doc)!
  const page = useStore((s) => s.page)
  const regions = useStore((s) => s.regions)
  const level = useStore((s) => s.level)
  const outlines = useStore((s) => s.outlines)
  const session = useStore((s) => s.session)
  const patch = useStore((s) => s.patch)
  const view = useStore((s) => s.view)
  const adjust = useStore((s) => s.adjust)
  const compare = useStore((s) => s.compare)
  const detecting = useStore((s) => s.detecting)
  const detectFailed = useStore((s) => s.detectFailed)
  const busy = useStore((s) => s.busy)
  const reveal = useStore((s) => s.reveal)

  const wrapper = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })
  const [hover, setHover] = useState<string | null>(null)
  const [space, setSpace] = useState(false)

  const info = doc.pages[page]
  const key = `${doc.id}/${page}`
  const current = usePageImage(key, imageUrl(doc.id, page, info.version))
  const original = usePageImage(`${key}/original`, compare ? imageUrl(doc.id, page, info.version, true) : null)
  const image = compare && original ? original : current

  useEffect(() => {
    const element = wrapper.current!
    const observer = new ResizeObserver(() => {
      const next = { w: element.clientWidth, h: element.clientHeight }
      setSize(next)
      onViewport(next)
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [onViewport])

  // Fit each newly shown page.
  const fitted = useRef('')
  useEffect(() => {
    if (!size.w || !size.h || fitted.current === key) return
    fitted.current = key
    store.set({ view: fitView(info.width, info.height, size.w, size.h) })
  }, [key, size.w, size.h, info.width, info.height])

  // Bring a region chosen from the list into view.
  useEffect(() => {
    if (!reveal || !size.w) return
    const box = bounds(reveal.quad)
    const now = store.get().view
    const scale = Math.min(Math.max(now.scale, 14 / Math.max(1, box.h)), (size.w * 0.8) / Math.max(1, box.w), 4)
    const middle: Point = [box.x + box.w / 2, box.y + box.h / 2]
    store.set({ view: { scale, x: size.w / 2 - middle[0] * scale, y: size.h / 2 - middle[1] * scale } })
    // Only a new request should move the view.
  }, [reveal?.n]) // eslint-disable-line react-hooks/exhaustive-deps

  // For browser tests.
  useEffect(() => {
    const target = window as unknown as { __glyphedit?: { pageToScreen(x: number, y: number): { x: number; y: number } } }
    target.__glyphedit = {
      pageToScreen(x, y) {
        const box = wrapper.current!.getBoundingClientRect()
        const [sx, sy] = toScreen(store.get().view, [x, y])
        return { x: box.left + sx, y: box.top + sy }
      },
    }
    return () => void delete target.__glyphedit
  }, [])

  // Wheel pans; pinch or Ctrl/⌘ + wheel zooms around the pointer.
  useEffect(() => {
    const element = wrapper.current!
    const at = (e: { clientX: number; clientY: number }): Point => {
      const box = element.getBoundingClientRect()
      return [e.clientX - box.left, e.clientY - box.top]
    }
    const wheel = (e: WheelEvent) => {
      e.preventDefault()
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? element.clientHeight : 1
      const now = store.get().view
      if (e.ctrlKey || e.metaKey) {
        const delta = Math.max(-50, Math.min(50, e.deltaY * unit))
        store.set({ view: zoomAt(now, at(e), Math.exp(-delta * 0.01)) })
      } else {
        store.set({ view: { ...now, x: now.x - e.deltaX * unit, y: now.y - e.deltaY * unit } })
      }
    }
    // Safari reports trackpad pinches as gesture events.
    let last = 1
    const gesture = (e: Event) => {
      e.preventDefault()
      const g = e as Event & { scale: number; clientX: number; clientY: number }
      if (e.type === 'gesturechange') store.set({ view: zoomAt(store.get().view, at(g), g.scale / last) })
      last = g.scale
    }
    element.addEventListener('wheel', wheel, { passive: false })
    element.addEventListener('gesturestart', gesture)
    element.addEventListener('gesturechange', gesture)
    return () => {
      element.removeEventListener('wheel', wheel)
      element.removeEventListener('gesturestart', gesture)
      element.removeEventListener('gesturechange', gesture)
    }
  }, [])

  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement
      if (e.code !== 'Space' || target.closest('input, textarea, select, button, a, [role="listbox"]')) return
      e.preventDefault()
      setSpace(true)
    }
    const up = (e: KeyboardEvent) => e.code === 'Space' && setSpace(false)
    const blur = () => setSpace(false)
    window.addEventListener('keydown', down)
    window.addEventListener('keyup', up)
    window.addEventListener('blur', blur)
    return () => {
      window.removeEventListener('keydown', down)
      window.removeEventListener('keyup', up)
      window.removeEventListener('blur', blur)
    }
  }, [])

  function pan(e: ReactPointerEvent) {
    e.preventDefault()
    const start = store.get().view
    const [x, y] = [e.clientX, e.clientY]
    const move = (m: PointerEvent) =>
      store.set({ view: { ...start, x: start.x + m.clientX - x, y: start.y + m.clientY - y } })
    const end = () => {
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', end)
      window.removeEventListener('pointercancel', end)
    }
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', end)
    window.addEventListener('pointercancel', end)
  }

  // Only a still click on the bare background closes the editor; a drag does not.
  const down = useRef<Point>([0, 0])
  const clickAway = (e: KonvaEventObject<MouseEvent | TouchEvent>) => {
    const stage = e.target.getStage()
    const at = stage?.getPointerPosition()
    if (e.target === stage && at && Math.hypot(at.x - down.current[0], at.y - down.current[1]) < 5) void store.commit()
  }
  const press = (e: KonvaEventObject<MouseEvent | TouchEvent>) => {
    const at = e.target.getStage()?.getPointerPosition()
    if (at) down.current = [at.x, at.y]
  }

  const items = useMemo(
    () => shownRegions(regions, doc.edits.filter((e) => e.page === page), level),
    [regions, doc.edits, page, level],
  )
  const pick = useCallback((id: string, at: Point | undefined) => void store.select(id, at), [])
  const hovered = items.find((i) => i.region.id === hover)

  return (
    <div className="canvas" data-testid="stage" ref={wrapper}>
      <Stage
        width={size.w}
        height={size.h}
        x={view.x}
        y={view.y}
        scaleX={view.scale}
        scaleY={view.scale}
        onMouseDown={press}
        onTouchStart={press}
        onClick={clickAway}
        onTap={clickAway}
      >
        {/* Printed pixels stay crisp at full size and larger. */}
        <Layer listening={false} imageSmoothingEnabled={view.scale < 1}>
          {image && (
            <KonvaImage
              image={image}
              width={info.width}
              height={info.height}
              perfectDrawEnabled={false}
            />
          )}
          {patch && !compare && (
            <KonvaImage
              image={patch.image}
              x={patch.box.x}
              y={patch.box.y}
              width={patch.box.w}
              height={patch.box.h}
            />
          )}
        </Layer>
        <Layer visible={!compare && !doc.blocked}>
          {items.map((item) => {
            const selected = session?.region.id === item.region.id
            // While editing, the outline follows the box being edited.
            const shown = selected ? { ...item, quad: session.quad } : item
            if (selected && adjust) return null
            return (
              <RegionShape
                key={item.region.id}
                item={shown}
                selected={selected}
                hovered={hover === item.region.id}
                outlines={outlines}
                onHover={setHover}
                onPick={pick}
              />
            )
          })}
          {session && adjust && <Handles quad={session.quad} />}
        </Layer>
      </Stage>

      {session && <InlineEditor key={session.region.id} session={session} view={view} hidden={compare} />}
      {space && <div className="pan-surface" onPointerDown={pan} />}

      {(detecting || busy || !current) && (
        <div className="progress" role="status">
          <span className="spinner" aria-hidden="true" />
          {busy ?? (detecting ? 'Finding text…' : 'Loading page…')}
        </div>
      )}
      {detectFailed && !detecting && (
        <div className="progress">
          Could not find text on this page. <button onClick={() => void store.detect()}>Try again</button>
        </div>
      )}
      {hovered && (
        <div className="status-line" role="tooltip">
          <span>{hovered.text}</span>
          <small>
            {Math.round(hovered.region.confidence * 100)}% sure
            {hovered.edited ? ' · edited' : hovered.blocked ? ' · part of an edit' : ''}
          </small>
        </div>
      )}
    </div>
  )
}
