// Runs the Python image engine and text recognition in the browser for the static site.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.0/full/'
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'
const PACKAGES = ['lzma', 'fastapi', 'numpy', 'opencv-python', 'fonttools', 'pillow', 'pillow-heif', 'pymupdf']
const DOCUMENTS = '/home/pyodide/.data/documents'
const query = self.location.search

const tell = (text, share = null) => postMessage({ progress: { text, share } })

/** Download with progress. Large files are kept in the browser's own cache between visits. */
async function download(url, onShare) {
  const store = await caches.open('glyphedit').catch(() => null)
  const saved = await store?.match(url).catch(() => null)
  if (saved) return new Uint8Array(await saved.arrayBuffer())
  const response = await fetch(url)
  if (!response.ok) throw Error(`Could not download ${url} (${response.status}).`)
  const total = Number(response.headers.get('Content-Length')) || 0
  const encoded = response.headers.get('Content-Encoding')
  const parts = []
  let size = 0
  for (const reader = response.body.getReader(); ;) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value)
    size += value.length
    if (total && !encoded) onShare?.(size / total)
  }
  const data = new Uint8Array(await new Blob(parts).arrayBuffer())
  if (store) {
    // Forget the same file from older builds.
    const plain = new URL(url).pathname
    for (const old of await store.keys()) if (new URL(old.url).pathname === plain) await store.delete(old)
    await store.put(url, new Response(data)).catch(() => {})
  }
  return data
}

const file = (name) => new URL(name + query, self.location.href).href

let persistent = false
let python

/** Only one tab may save, or tabs would undo each other's work. */
const claim = () => new Promise((resolve) => {
  if (!navigator.locks) return resolve(false)
  navigator.locks.request('glyphedit-documents', { ifAvailable: true }, (lock) => {
    resolve(!!lock)
    return lock && new Promise(() => {})
  }).catch(() => resolve(false))
})

const sync = (runtime, load) => new Promise((resolve, reject) =>
  runtime.FS.syncfs(load, (error) => (error ? reject(error) : resolve())))

async function start() {
  tell('Loading the editor engine. The first visit takes longer.')
  importScripts(PYODIDE + 'pyodide.js')
  const shares = [0, 0]
  const report = (i) => (share) => {
    shares[i] = share
    tell('Loading fonts…', (shares[0] + shares[1]) / 2)
  }
  const [runtime, code, fonts, manifest] = await Promise.all([
    loadPyodide({ indexURL: PYODIDE }),
    download(file('engine/app.zip')), download(file('engine/fonts.tar.xz'), report(1)),
    fetch(file('engine/manifest.json')).then((r) => r.json()),
  ])
  tell('Loading image tools…')
  await runtime.loadPackage([...PACKAGES, ...manifest.wheels.map((w) => file('engine/' + w).split('?')[0])])
  tell('Preparing fonts…')
  runtime.unpackArchive(code, 'zip')
  runtime.FS.writeFile('/tmp/fonts.tar.xz', fonts)
  runtime.runPython(`
import os, tarfile
with tarfile.open("/tmp/fonts.tar.xz") as pack:
    pack.extractall(".", filter="data")
os.remove("/tmp/fonts.tar.xz")
`)
  runtime.FS.mkdirTree(DOCUMENTS)
  if (await claim()) {
    try {
      runtime.FS.mount(runtime.FS.filesystems.IDBFS, {}, DOCUMENTS)
      await sync(runtime, true)
      persistent = true
    } catch (error) {
      console.warn('Documents will not be kept after this tab closes.', error)
    }
  }
  postMessage({ persistent })
  const bridge = runtime.pyimport('bridge')
  tell(null)
  return { runtime, bridge }
}

let saving = Promise.resolve()
let timer
function save(runtime) {
  if (!persistent) return
  clearTimeout(timer)
  timer = setTimeout(() => {
    saving = saving.then(() => sync(runtime, false)).catch((error) =>
      postMessage({ warning: 'This browser could not save your work: ' + (error?.message ?? error) }))
  }, 200)
}

// Text recognition ------------------------------------------------------------------------

let models
async function loadModels() {
  importScripts(ORT + 'ort.webgpu.min.js')
  ort.env.wasm.wasmPaths = ORT
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1
  ort.env.logLevel = 'error'
  const names = ['det', 'ori', 'rec', 'hindi'], weights = [.38, .04, .48, .1], shares = [0, 0, 0, 0]
  const files = await Promise.all(names.map((name, i) => download(file(`models/${name}.onnx`), (share) => {
    shares[i] = share
    tell('Downloading text recognition (81 MB, once)…', shares.reduce((sum, s, k) => sum + s * weights[k], 0))
  })))
  tell('Starting text recognition…')
  const open = async (providers) => {
    const sessions = {}
    for (const [i, name] of names.entries()) {
      sessions[name] = await ort.InferenceSession.create(files[i], { executionProviders: providers, logSeverityLevel: 3 })
    }
    return sessions
  }
  if (await navigator.gpu?.requestAdapter().catch(() => null)) {
    try {
      return { gpu: true, open, sessions: await open(['webgpu', 'wasm']) }
    } catch (error) {
      console.warn('The graphics card could not be used.', error)
    }
  }
  return { gpu: false, open, sessions: await open(['wasm']) }
}

async function readPage(engine) {
  models ??= loadModels().catch((error) => { models = null; throw error })
  const loaded = await models
  try {
    await runModels(engine, loaded.sessions)
  } catch (error) {
    if (!loaded.gpu) throw error
    // Some graphics drivers fail only once a model runs.
    console.warn('The graphics card failed. Continuing without it.', error)
    loaded.gpu = false
    loaded.sessions = await loaded.open(['wasm'])
    await runModels(engine, loaded.sessions)
  }
  tell(null)
}

async function runModels({ runtime, bridge }, sessions) {
  tell('Finding text…')
  const reader = bridge.reader
  let step = reader.advance(), lines = 0, checking = false
  while (step) {
    const [name, shape, data] = step.toJs({ depth: 1 })
    const dims = shape.toJs ? shape.toJs() : shape
    const view = data.getBuffer('f32')
    const input = new ort.Tensor('float32', view.data.slice(), [...dims])
    view.release()
    data.destroy()
    shape.destroy?.()
    step.destroy()
    const result = await sessions[name].run({ [sessions[name].inputNames[0]]: input })
    const output = result[sessions[name].outputNames[0]]
    const values = await output.getData()
    if (name === 'hindi' && !checking) tell('Checking the script of each line…')
    checking ||= name === 'hindi'
    if (name === 'rec' && !checking) tell(`Reading text… ${++lines} ${lines === 1 ? 'line' : 'lines'}`)
    const passed = runtime.toPy(values)
    const size = runtime.toPy([...output.dims])
    step = reader.advance(passed, size)
    passed.destroy()
    size.destroy()
    output.dispose?.()
  }
  reader.destroy()
}

// Requests --------------------------------------------------------------------------------

const queue = []
let busy = false
let ready = false

async function answer({ id, method, path, headers, body }) {
  python ??= start()
  const engine = await python
  ready = true
  const { runtime, bridge } = engine
  const url = new URL(path, 'http://local')
  const respond = (status, sent, content) => {
    const buffer = content.getBuffer ? content.getBuffer() : null
    const bytes = buffer ? buffer.data.slice() : content.toJs().slice()
    buffer?.release()
    postMessage({ id, status, headers: sent.toJs(), body: bytes.buffer }, [bytes.buffer])
  }
  for (let attempt = 0; attempt < 3; attempt++) {
    const args = [runtime.toPy(headers), runtime.toPy(new Uint8Array(body)).tobytes()]
    const unread = await bridge.handle(method, decodeURIComponent(url.pathname), url.search.slice(1), ...args, respond)
    if (!unread) break
    await readPage(engine)
  }
  if (method !== 'GET') save(runtime)
}

async function work() {
  if (busy) return
  busy = true
  while (queue.length) {
    const job = queue.shift()
    try {
      await answer(job)
    } catch (error) {
      console.error(error)
      if (!ready) python = null
      postMessage({ id: job.id, error: ready
        ? 'Something went wrong while working on this file.'
        : 'The editor engine could not load. Check your connection and reload the page.' })
      tell(null)
    }
    await new Promise((resolve) => setTimeout(resolve))     // Let cancellations arrive
  }
  busy = false
}

onmessage = ({ data }) => {
  if (data.cancel) {
    const at = queue.findIndex((job) => job.id === data.cancel)
    if (at >= 0) queue.splice(at, 1)
    return
  }
  queue.push(data)
  void work()
}
