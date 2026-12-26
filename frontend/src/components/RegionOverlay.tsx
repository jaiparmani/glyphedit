import { memo } from 'react'
import { Circle, Group, Line } from 'react-konva'
import type { KonvaEventObject } from 'konva/lib/Node'
import { panned } from '../state/drag'
import type { Shown } from '../state/regions'
import type { Point } from '../types'

const LOW = 0.8

interface Props {
  item: Shown
  hovered: boolean
  selected: boolean
  outlines: boolean
  onHover: (id: string | null) => void
  onPick: (id: string, at: Point | undefined) => void
}

export const RegionShape = memo(function RegionShape({ item, hovered, selected, outlines, onHover, onPick }: Props) {
  const { region, quad, edited, blocked } = item
  const low = region.confidence < LOW
  let stroke = low ? '#c2620a' : '#675beb99'
  if (edited) stroke = '#0b8a5f'
  if (blocked) stroke = '#8b93a730'
  if (hovered && !blocked) stroke = '#5145d9'
  if (selected) stroke = '#5145d9'
  const visible = outlines || selected || hovered
  const pick = (e: KonvaEventObject<Event>) => {
    const at = e.target.getStage()?.getRelativePointerPosition()
    if (panned()) return
    onPick(region.id, at ? [at.x, at.y] : undefined)
  }
  return (
    <Group>
      <Line
        points={quad.flat()}
        closed
        stroke={visible ? stroke : undefined}
        strokeWidth={selected || (hovered && !blocked) ? 2 : 1}
        dash={low && !edited && !selected ? [4, 3] : undefined}
        strokeScaleEnabled={false}
        fill={hovered && !selected ? '#7060ff22' : '#00000000'}
        perfectDrawEnabled={false}
        onMouseEnter={() => onHover(region.id)}
        onMouseLeave={() => onHover(null)}
        onClick={pick}
        onTap={pick}
      />
      {edited && outlines && <Circle x={quad[1][0]} y={quad[1][1]} radius={4} fill="#0b8a5f" listening={false} />}
    </Group>
  )
})
