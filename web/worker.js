// Runs the Python engine in the browser for the static GitHub Pages build.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.0/full/'
let python

async function start() {
  postMessage({progress:'Loading the PDF engine. The first visit takes longer…'})
  importScripts(PYODIDE + 'pyodide.js')
  const runtime = await loadPyodide({indexURL:PYODIDE})
  const manifest = await (await fetch('engine/manifest.json' + location.search)).json()
  await runtime.loadPackage(['pymupdf', 'pillow', new URL('engine/' + manifest.pypdf, location).href])
  for (const name of ['engine.py', 'scan.py', 'rebuild.py', 'service.py']) {
    const response = await fetch('engine/' + name + location.search)
    if (!response.ok) throw Error('Missing ' + name)
    runtime.FS.writeFile(name, await response.text())
  }
  return runtime.runPython(`
import json
import service

def call(name, *args):
    try:
        if name == "sample":
            return "ok", service.sample()
        data, *rest = args
        data = data.to_bytes()
        if name == "convert":
            return "ok", service.convert(data)
        if name == "edit":
            return "ok", service.edit(data, *rest)
        if name == "edit_image":
            return "ok", service.edit_image(data, *rest)
        return "ok", json.dumps(service.view(data, *rest))
    except ValueError as exc:
        return "error", str(exc)
    except Exception:
        return "error", "Unable to read or verify this file."
call`)
}

onmessage = async ({data:{id, name, args}}) => {
  try {
    python ??= start()
    const call = await python
    postMessage({progress:'Processing locally…'})
    const reply = call(name, ...args)
    const [state, result] = reply.toJs()
    reply.destroy()
    postMessage(state === 'ok' ? {id, result} : {id, error:result})
  } catch (error) {
    console.error(error)
    postMessage({fatal:'The PDF engine could not load. Check your connection and try again.'})
  }
}
