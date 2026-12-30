// Runs the Python image engine and text recognition in the browser for the static site.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.0/full/'
const PACKAGES = ['lzma', 'fastapi', 'numpy', 'opencv-python', 'fonttools', 'pillow']
const DOCUMENTS = '/home/pyodide/.data/documents'
const small = new URLSearchParams(self.location.search).get('small') === '1'
const query = '?v=' + (new URLSearchParams(self.location.search).get('v') ?? '')
importScripts('download.js' + query)

const tell = (text, share = null) => postMessage({ progress: { text, share } })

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
    tell('Loading the editor engine. The first visit takes longer.', .02 * shares[0] + .98 * shares[1])
  }
  // Everything is fetched at once. Only the last steps wait for each other.
  const tools = (async () => {
    const [runtime, manifest] = await Promise.all([
      loadPyodide({ indexURL: PYODIDE }), fetch(file('engine/manifest.json')).then((r) => r.json())])
    await runtime.loadPackage([...PACKAGES, ...manifest.wheels.map((w) => file('engine/' + w).split('?')[0])])
    return runtime
  })()
  let [runtime, code, fonts] = await Promise.all([
    tools, download(file('engine/app.zip'), report(0)), download(file('engine/fonts.tar.xz'), report(1))])
  tell('Preparing fonts…')
  runtime.unpackArchive(code, 'zip')
  runtime.FS.writeFile('/tmp/fonts.tar.xz', fonts, { canOwn: true })
  code = fonts = null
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
  bridge.configure(small)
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

// The models run in a worker of their own, see reader.js.
let models = null
let graphics = true

function openReader() {
  if (models) return models
  const worker = new Worker('reader.js' + query + (small ? '&small=1' : '') + (graphics ? '' : '&gpu=0'))
  let waiting = null
  const settle = (how, value) => {
    const now = waiting
    waiting = null
    now?.[how](value)
  }
  worker.onmessage = ({ data }) => {
    if (models?.worker !== worker) return         // Closed meanwhile
    if (data.progress) {
      // While the engine itself still loads, that is the more useful thing to tell.
      if (ready) tell(data.progress.text, data.progress.share)
    } else if (data.failed) {
      if (!waiting) return closeReader()          // Could not even start: try afresh next time
      settle('reject', Error(data.failed))
    } else if (data.values) settle('resolve', data)
  }
  worker.onerror = (event) => {
    event.preventDefault?.()
    const lost = waiting
    waiting = null
    closeReader()
    lost?.reject(Error(event.message || 'Text recognition stopped.'))
  }
  models = {
    worker,
    run: (name, dims, input) => new Promise((resolve, reject) => {
      waiting = { resolve, reject }
      worker.postMessage({ name, dims, input: input.buffer }, [input.buffer])
    }),
  }
  return models
}

function closeReader() {
  models?.worker.terminate()
  models = null
}

async function readPage(engine) {
  try {
    await runModels(engine)
  } catch (error) {
    // Some graphics drivers fail only once a model runs.
    console.warn('Text recognition stopped. Trying again without the graphics card.', error)
    closeReader()
    graphics = false
    await runModels(engine)
  } finally {
    // Reading happens once per page, while editing needs all the memory a phone has.
    if (small) closeReader()
  }
  tell(null)
}

async function runModels({ runtime, bridge }) {
  tell('Finding text…')
  const models = openReader()
  const reader = bridge.reader
  let step = reader.advance(), lines = 0, checking = false
  while (step) {
    const [name, shape, data] = step.toJs({ depth: 1 })
    const dims = [...(shape.toJs ? shape.toJs() : shape)]
    const view = data.getBuffer('f32')
    const input = view.data.slice()
    view.release()
    data.destroy()
    shape.destroy?.()
    step.destroy()
    const output = await models.run(name, dims, input)
    if (name === 'hindi' && !checking) tell('Checking the script of each line…')
    checking ||= name === 'hindi'
    if (name === 'rec' && !checking) tell(`Reading text… ${++lines} ${lines === 1 ? 'line' : 'lines'}`)
    const passed = runtime.toPy(output.values)
    const size = runtime.toPy(output.dims)
    step = reader.advance(passed, size)
    passed.destroy()
    size.destroy()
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
  for (let attempt = 0; attempt < 5; attempt++) {
    const args = [runtime.toPy(headers), runtime.toPy(new Uint8Array(body)).tobytes()]
    const first = await bridge.handle(method, decodeURIComponent(url.pathname), url.search.slice(1), ...args, respond)
    if (!first) return void (method !== 'GET' && save(runtime))
    if (first === 'read') await readPage(engine)
    else {
      tell(first === 'pymupdf' ? 'Loading PDF tools…' : 'Loading image tools…')
      await runtime.loadPackage(first)
      bridge.provide(first)
      tell(null)
    }
  }
  throw Error('The request could not be answered.')
}

/** Let new requests and cancellations arrive. */
const breathe = () => new Promise((resolve) => setTimeout(resolve))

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
    await breathe()
    // Get ready for what comes next, unless something is asked for meanwhile.
    while (ready && !queue.length) {
      const { bridge } = await python
      try {
        if (!bridge.rest()) break
      } catch (error) {
        console.error(error)
      }
      await breathe()
    }
  }
  busy = false
}

onmessage = ({ data }) => {
  if (data.cancel) {
    const at = queue.findIndex((job) => job.id === data.cancel)
    if (at >= 0) queue.splice(at, 1)
    return
  }
  // A file is being opened, so its text will be read next. Fetch the models meanwhile.
  if (data.method === 'POST' && !data.path.includes('/', '/api/documents'.length) && !small) openReader()
  queue.push(data)
  void work()
}
