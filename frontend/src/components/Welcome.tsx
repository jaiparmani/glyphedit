import { useEffect, useState } from 'react'
import { api } from '../api'
import { store, useStore } from '../state/store'
import type { RecentDoc, Sample } from '../types'

export function Welcome({ choose }: { choose: () => void }) {
  const busy = useStore((s) => s.busy)
  const hosted = useStore((s) => s.hosted)
  const [samples, setSamples] = useState<Sample[]>([])
  const [recent, setRecent] = useState<RecentDoc[]>([])

  useEffect(() => {
    let live = true
    api.health().then((v) => live && store.set({ hosted: !!v.hosted }), () => undefined)
    api.samples().then((v) => live && setSamples(v), (e) => live && store.fail(e))
    api.documents().then((v) => live && setRecent(v), (e) => live && store.fail(e))
    return () => {
      live = false
    }
  }, [])

  async function remove(doc: RecentDoc) {
    if (!window.confirm(`Delete “${doc.name}” and its edit history? This cannot be undone.`)) return
    try {
      await api.remove(doc.id)
      setRecent((list) => list.filter((d) => d.id !== doc.id))
    } catch (error) {
      store.fail(error)
    }
  }

  return (
    <div className="welcome">
      <div className="welcome-inner">
        <div className="drop">
          <div className="sheet" aria-hidden="true"><em>Aa</em></div>
          <h1>Edit the text and images in scans and PDFs.</h1>
          <p>Drop a PDF or a scan here: PDF, PNG, JPEG, WebP. Printed text keeps its look, and images can be swapped, moved and resized.</p>
          <button className="primary" onClick={choose} disabled={!!busy}>Choose file</button>
          {busy && <p role="status" className="working">{busy}</p>}
        </div>
        {samples.length > 0 && (
          <section aria-labelledby="samples-title">
            <h2 id="samples-title">Try a sample</h2>
            <ul className="samples">
              {samples.map((s) => (
                <li key={s.id}>
                  <button onClick={() => void store.openSample(s.id)} disabled={!!busy}>{s.title}</button>
                </li>
              ))}
            </ul>
          </section>
        )}
        {recent.length > 0 && (
          <section aria-labelledby="recent-title">
            <h2 id="recent-title">Recent documents</h2>
            <ul className="recent">
              {recent.map((d) => (
                <li key={d.id}>
                  <button className="row" onClick={() => void store.openId(d.id)} disabled={!!busy}>
                    <span>{d.name}</span>
                    <small>{d.pages === 1 ? '1 page' : `${d.pages} pages`}</small>
                  </button>
                  <button onClick={() => void remove(d)} aria-label={`Delete ${d.name}`}>Delete</button>
                </li>
              ))}
            </ul>
          </section>
        )}
        <p className="foot">{hosted ? '● Private server. Files are kept there until you delete them.' : '● Files stay on this device.'} {!hosted && <a href="showcase/">See what it can do</a>} <a href="classic/">Classic PDF editor</a></p>
      </div>
    </div>
  )
}
