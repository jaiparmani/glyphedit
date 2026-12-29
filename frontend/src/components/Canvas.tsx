import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { Image as KonvaImage, Layer, Line, Rect, Stage } from 'react-konva'
import type { KonvaEventObject } from 'konva/lib/Node'
import { imageUrl, sourceUrl, withoutUrl } from '../api'
import { bounds, fitView, toScreen, zoomAt } from '../geometry'
import type { View } from '../geometry'
import { cancelDrag, follow, newPress } from '../state/drag'
import { pickPicture } from '../state/files'
import { loadImage } from '../state/images'
import { pickAt, shapeOf, type Shape } from '../state/objects'
import { shownRegions } from '../state/regions'
import { store, useStore } from '../state/store'
import type { PageObject, Point } from '../types'
import { Handles } from './Handles'
import { InlineEditor } from './InlineEditor'
import { Guides, ObjectHandles, ObjectShape, Picture, Stroke, dragObject } from './ObjectLayer'
import { ObjectToolbar } from './ObjectToolbar'
import { RegionShape } from './RegionOverlay'

/** The image for a URL; the previous one stays up while the next loads for the same key. */
function usePageImage(key: string, url: string | null, quiet = false) {
  const [loaded, setLoaded] = useState<{ key: string; url: string; image: HTMLImageElement } | null>(null)
  useEffect(() => {
    if (!url) return
    let live = true
    loadImage(url).then(
      (image) => live && setLoaded({ key, url, image }),
      (error) => live && !quiet && store.fail(error),
    )
    return () => {
      live = false
    }
  }, [key, url, quiet])
  return loaded?.key === key ? { image: loaded.image, fresh: loaded.url === url } : null
}

/** What the canvas draws in place of a picture that is being changed. */
interface Live {
  object: PageObject
  look: Shape
  page: HTMLImageElement | null
  picture: HTMLImageElement | null
}

const MOVED = 5

export function describe(o: PageObject) {
  if (o.type === 'drawing') return 'Drawing'
  const kind = o.origin === 'vision' ? (o.kind === 'graphic' ? 'Graphic on a scan' : 'Photo on a scan') : o.origin === 'manual' ? 'Marked area' : 'Image'
  const parts = [kind, o.source.width ? `${o.source.width} × ${o.source.height} px` : '', o.source.format === 'Scan' ? '' : o.source.format ?? '']
  if (o.confidence != null) parts.push(`${Math.round(o.confidence * 100)}% sure`)
  if (o.repeats > 1) parts.push(`used ${o.repeats} times`)
  return parts.filter(Boolean).join(' · ')
}

export function Canvas({ onViewport }: { onViewport: (size: { w: number; h: number }) => void }) {
  const doc = useStore((s) => s.doc)!
  const page = useStore((s) => s.page)
  const regions = useStore((s) => s.regions)
  const level = useStore((s) => s.level)
  const outlines = useStore((s) => s.outlines)
  const session = useStore((s) => s.session)
  const editing = useStore((s) => s.editing)
  const patch = useStore((s) => s.patch)
  const view = useStore((s) => s.view)
  const adjust = useStore((s) => s.adjust)
  const compare = useStore((s) => s.compare)
  const detecting = useStore((s) => s.detecting)
  const detectFailed = useStore((s) => s.detectFailed)
  const busy = useStore((s) => s.busy)
  const reveal = useStore((s) => s.reveal)
  const findingObjects = useStore((s) => s.findingObjects)

  const wrapper = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })
  const [hover, setHover] = useState<string | null>(null)
  const [space, setSpace] = useState(false)

  const info = doc.pages[page]
  const key = `${doc.id}/${page}`
  const current = usePageImage(key, imageUrl(doc.id, page, info.version))
  const original = usePageImage(`${key}/original`, compare ? imageUrl(doc.id, page, info.version, true) : null)
  const objects = useStore((s) => s.objects)
  const mode = useStore((s) => s.mode)
  const selected = useStore((s) => s.selected)
  const draft = useStore((s) => s.draft)
  const cropping = useStore((s) => s.cropping)
  const marking = useStore((s) => s.marking)
  const pen = useStore((s) => s.pen)
  const [hoverObject, setHoverObject] = useState<string | null>(null)
  const [stroke, setStroke] = useState<Point[]>([])
  const [area, setArea] = useState<[Point, Point] | null>(null)

  const object = objects.find((o) => o.id === selected && o.visible)
  // Fetched on selection, so a drag shows the real picture from its first frame.
  const live = object && !object.locked ? object : null
  const without = usePageImage(`${key}/without/${live?.id}`, live && withoutUrl(doc.id, page, info.version, live.id), true)
  const shownAsset = (live && draft?.id === live.id && draft.change.asset) || live?.asset || null
  const source = usePageImage(
    `${key}/source/${live?.id}/${shownAsset}`,
    live?.type === 'image' ? sourceUrl(doc.id, { ...live, asset: shownAsset }, 1600) : null, true)
  const held = useRef<Live | null>(null)
  if (live && (draft?.id === live.id || cropping))
    held.current = { object: live, look: shapeOf(live, draft), page: without?.image ?? null, picture: source?.image ?? null }
  // After saving, the last look stays until the page itself shows the change.
  else if (!current || current.fresh) held.current = null
  const peek = useStore((s) => s.peek)
  const shown = !!current
  useEffect(() => {
    if (!shown || !peek) return
    // The canvas draws in the next frame. Taking the picture away before that would flash.
    const timer = setTimeout(store.peeked, 100)
    return () => clearTimeout(timer)
  }, [shown, peek])
  const changing = compare ? null : held.current
  const image = compare && original ? original.image : (changing?.page ?? current?.image)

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

  // Fit each newly shown page, and again when the phone is turned or the window changes shape
  // while the page is still as it was fitted.
  const fitted = useRef<{ key: string; view: View | null; width: number }>({ key: '', view: null, width: 0 })
  useEffect(() => {
    if (!size.w || !size.h) return
    const last = fitted.current
    if (last.key === key) {
      if (last.width === size.w) return // Only the panel or the keyboard opened
      const now = store.get().view
      if (now.scale !== last.view?.scale || store.get().session) return
    }
    const view = fitView(info.width, info.height, size.w, size.h)
    fitted.current = { key, view, width: size.w }
    store.set({ view })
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

  // Keep the chosen text in sight when the panel or the keyboard takes half of the screen.
  const chosen = session?.region.id
  const closer = useRef<{ before: View; scale: number } | null>(null)
  useEffect(() => {
    const quad = store.get().session?.quad
    let now = store.get().view
    // Small print can not be typed in on a phone, so go closer while typing and back afterwards.
    if (!editing && closer.current) {
      if (now.scale === closer.current.scale) store.set({ view: (now = closer.current.before) })
      closer.current = null
    }
    if (!quad || !size.h) return
    if (editing && !closer.current && matchMedia('(pointer: coarse)').matches) {
      const page = bounds(quad)
      const scale = Math.min(30 / Math.max(1, page.h), (size.w * 0.88) / Math.max(1, page.w), 6)
      if (scale > now.scale * 1.15) {
        closer.current = { before: now, scale }
        now = { scale, x: size.w * 0.06 - page.x * scale, y: size.h / 2 - (page.y + page.h / 2) * scale }
        store.set({ view: now })
      }
    }
    const box = bounds(quad.map((p) => toScreen(now, p)) as typeof quad)
    const edge = 16
    const shift = (from: number, length: number, room: number) =>
      length > room - 2 * edge ? edge - from : from < edge ? edge - from : from + length > room - edge ? room - edge - from - length : 0
    const [dx, dy] = [shift(box.x, box.w, size.w), shift(box.y, box.h, size.h)]
    if (dx || dy) store.set({ view: { ...now, x: now.x + dx, y: now.y + dy } })
  }, [chosen, editing, size.w, size.h])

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
      if (navigator.maxTouchPoints > 1) return // Fingers are followed below
      const g = e as Event & { scale: number; clientX: number; clientY: number }
      if (e.type === 'gesturechange') store.set({ view: zoomAt(store.get().view, at(g), g.scale / last) })
      last = g.scale
    }
    // Two fingers zoom and pan together, whatever is under them.
    const fingers = new Map<number, Point>()
    const pair = () => {
      const [a, b] = [...fingers.values()]
      return { middle: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] as Point, gap: Math.hypot(a[0] - b[0], a[1] - b[1]) || 1 }
    }
    const touch = (e: PointerEvent) => {
      if (e.pointerType !== 'touch') return
      if (e.type === 'pointerdown') {
        fingers.set(e.pointerId, at(e))
        if (fingers.size === 2) cancelDrag()
        return
      }
      if (!fingers.has(e.pointerId)) return
      if (e.type !== 'pointermove') return void fingers.delete(e.pointerId)
      if (fingers.size !== 2) return void fingers.set(e.pointerId, at(e))
      const before = pair()
      fingers.set(e.pointerId, at(e))
      const after = pair()
      const zoomed = zoomAt(store.get().view, before.middle, after.gap / before.gap)
      store.set({
        view: { ...zoomed, x: zoomed.x + after.middle[0] - before.middle[0], y: zoomed.y + after.middle[1] - before.middle[1] },
      })
    }
    element.addEventListener('pointerdown', touch, true)
    for (const name of ['pointermove', 'pointerup', 'pointercancel'] as const) window.addEventListener(name, touch, true)
    element.addEventListener('wheel', wheel, { passive: false })
    element.addEventListener('gesturestart', gesture)
    element.addEventListener('gesturechange', gesture)
    return () => {
      element.removeEventListener('pointerdown', touch, true)
      for (const name of ['pointermove', 'pointerup', 'pointercancel'] as const) window.removeEventListener(name, touch, true)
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
  const still = (e: KonvaEventObject<Event>) => {
    const at = e.target.getStage()?.getPointerPosition()
    return !!at && Math.hypot(at.x - down.current[0], at.y - down.current[1]) < MOVED
  }
  const clickAway = (e: KonvaEventObject<MouseEvent | TouchEvent>) => {
    const stage = e.target.getStage()
    if (!stage || !still(e)) return
    const spot = stage.getRelativePointerPosition()
    if (!spot) return
    const at: Point = [spot.x, spot.y]
    const now = store.get()
    if (mode === 'add') return pickPicture((file) => void store.addImage(file, at))
    // A tap can land on a picture below the text outlines' own shapes.
    const touched = 'changedTouches' in e.evt
    if (touched && picksObjects && !now.draft?.pending && !now.cropping && (e.target === stage || mode === 'image')) {
      const id = pickAt(now.objects, at, now.selected)
      if (id) return void store.selectObject(id)
    }
    if (e.target !== stage) return
    if (now.draft?.pending || now.cropping) return // Finished with their own buttons
    if (now.session) return void store.commit()
    void store.selectObject(null)
  }
  const press = (e: KonvaEventObject<MouseEvent | TouchEvent>) => {
    const stage = e.target.getStage()
    const at = stage?.getPointerPosition()
    if (at) down.current = [at.x, at.y]
    newPress()
    if (doc.blocked || compare) return
    if (marking) {
      let last: [Point, Point] | null = null
      return follow(e, {
        move: (from, to) => setArea((last = [from, to])),
        end() {
          setArea(null)
          if (!last) return
          const [[ax, ay], [bx, by]] = last
          const [x0, x1, y0, y1] = [Math.min(ax, bx), Math.max(ax, bx), Math.min(ay, by), Math.max(ay, by)]
          void store.markRegion([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        },
        cancel: () => setArea(null),
      })
    }
    if (mode === 'draw') {
      const line: Point[] = []
      return follow(e, {
        move(from, to) {
          if (!line.length) line.push(from)
          const last = line[line.length - 1]
          if (line.length < 5000 && Math.hypot(to[0] - last[0], to[1] - last[1]) * store.get().view.scale > 1.5) line.push(to)
          setStroke([...line])
        },
        end: () => void (line.length ? store.addDrawing(line) : Promise.resolve()).then(() => setStroke([])),
        cancel: () => setStroke([]),
      })
    }
    // One finger on anything that is not selected pans the page.
    if ('touches' in e.evt && e.evt.touches.length === 1) {
      const start = store.get().view
      const first = e.evt.touches[0]
      const [x, y] = [first.clientX, first.clientY]
      follow(e, {
        move: (_from, _to, event) =>
          store.set({ view: { ...store.get().view, x: start.x + event.clientX - x, y: start.y + event.clientY - y } }),
      })
    }
  }

  const items = useMemo(
    () => shownRegions(regions, doc.edits.filter((e) => e.page === page), level),
    [regions, doc.edits, page, level],
  )
  // The first click selects; a second one, or a double click, starts typing.
  const pick = useCallback((id: string, at: Point | undefined, twice: boolean) => {
    const now = store.get()
    if (now.draft?.pending || now.cropping) return
    void store.select(id, at, false, twice || now.session?.region.id === id)
  }, [])
  const picksObjects = (mode === 'select' || mode === 'image') && !marking && !doc.blocked && !doc.restricted
  const picksText = mode === 'select' || mode === 'text'
  const pressObject = useCallback((e: KonvaEventObject<MouseEvent | TouchEvent>, o: PageObject) => {
    const now = store.get()
    if (now.draft?.pending || now.cropping || o.locked) return
    const at = e.target.getStage()?.getRelativePointerPosition()
    const id = (at && pickAt(now.objects, [at.x, at.y], null)) ?? o.id
    void store.selectObject(id)
    // Selecting and moving can be one gesture.
    dragObject(e, id, now.objects.filter((v) => v.visible && v.id !== id).map((v) => v.quad), true)
  }, [])
  const others = useMemo(
    () => objects.filter((o) => o.visible && o.id !== selected).map((o) => o.quad), [objects, selected])
  const hoveredObject = objects.find((o) => o.id === hoverObject)
  const hovered = items.find((i) => i.region.id === hover)

  return (
    <div className={`canvas ${mode}${marking ? ' marking' : ''}`} data-testid="stage" ref={wrapper}>
      {peek?.url && (
        <img className="peek" src={peek.url} alt="" style={{ left: view.x, top: view.y, width: info.width * view.scale, height: info.height * view.scale }} />
      )}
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
          {changing?.picture && <Picture image={changing.picture} look={changing.look} ghost={cropping} />}
          {changing && <Stroke object={changing.object} look={changing.look} />}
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
        <Layer visible={!compare}>
          {picksObjects && objects.map((o) => o.visible && o.id !== selected && (
            <ObjectShape
              key={o.id}
              object={o}
              hovered={hoverObject === o.id}
              outlined={mode === 'image'}
              onHover={setHoverObject}
              onPress={pressObject}
            />
          ))}
          {picksText && items.map((item) => {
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
          {object && <ObjectHandles object={object} others={others} />}
          {doc.notes.filter((n) => n.page === page).map((n) => (
            <Line key={n.region_id} points={n.quad.flat()} closed stroke="#d95a00" fill="#ffe96b66" strokeWidth={2}
              strokeScaleEnabled={false} listening={false} />
          ))}
          <Guides />
          {stroke.length > 0 && (
            <Line
              points={stroke.flat()} stroke={pen.color} strokeWidth={pen.width / info.scale} opacity={pen.opacity}
              lineCap="round" lineJoin="round" listening={false}
            />
          )}
          {area && (
            <Rect
              x={Math.min(area[0][0], area[1][0])} y={Math.min(area[0][1], area[1][1])}
              width={Math.abs(area[1][0] - area[0][0])} height={Math.abs(area[1][1] - area[0][1])}
              stroke="#0b84d8" fill="#0b84d822" strokeWidth={2} strokeScaleEnabled={false} listening={false}
            />
          )}
        </Layer>
      </Stage>

      {session && editing && <InlineEditor key={session.region.id} session={session} view={view} hidden={compare} />}
      {object && !compare && <ObjectToolbar object={object} view={view} size={size} />}
      {(space || mode === 'pan') && <div className="pan-surface" onPointerDown={pan} />}

      {(detecting || findingObjects || busy || !current) && (
        <div className="progress" role="status">
          <span className="spinner" aria-hidden="true" />
          {busy ?? (!current ? 'Loading page…' : detecting ? 'Finding text…' : 'Finding images…')}
        </div>
      )}
      {detectFailed && !detecting && (
        <div className="progress">
          The text on this page could not be read. <button onClick={() => void store.detect()}>Try again</button>
        </div>
      )}
      {current && !regions.length && !detecting && !detectFailed && !findingObjects && !busy && (
        <div className="progress" role="status" data-testid="no-text">No text found on this page.</div>
      )}
      {!hovered && hoveredObject && (
        <div className="status-line" role="tooltip">
          <span>{describe(hoveredObject)}</span>
          {hoveredObject.locked && <small>{hoveredObject.locked}</small>}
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
