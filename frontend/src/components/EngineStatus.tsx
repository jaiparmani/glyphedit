import { useSyncExternalStore } from 'react'
import { engine } from '../backend'

/** Loading progress and storage notices of the engine that runs in this browser. */
export function EngineStatus() {
  const { progress, persistent, warning } = useSyncExternalStore(engine.subscribe, engine.get)
  const notice = warning ?? (persistent === false
    ? 'Your documents will be lost when this tab closes. Another GlyphEdit tab is open, or this browser blocks storage.'
    : null)
  if (!progress && !notice) return null
  return (
    <div className="engine" role="status">
      {notice && <p>{notice}</p>}
      {progress && (
        <p>
          {progress.text}
          {progress.share === null ? <progress /> : <progress value={progress.share} />}
        </p>
      )}
    </div>
  )
}
