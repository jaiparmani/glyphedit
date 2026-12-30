// Runs the text recognition models, apart from the editor engine: memory a worker has used is
// only given back when the worker ends.
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'
const query = new URLSearchParams(self.location.search)
const small = query.get('small') === '1'
const NAMES = ['det', 'ori', 'rec', 'hindi'], WEIGHTS = [.38, .04, .48, .1]
importScripts('download.js' + self.location.search)

const tell = (text, share = null) => postMessage({ progress: { text, share } })
const file = (name) => new URL(`models/${name}.onnx?v=${query.get('v') ?? ''}`, self.location.href).href

let gpu = false
const files = {}
const sessions = {}

/** Whether a real graphics card can be used. Browsers may offer one that is only simulated. */
async function graphics() {
  // On phones the models need over 2 GB this way, and the browser closes the page.
  if (small || query.get('gpu') === '0') return false
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null)
  return !!adapter && !(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter)
}

const ready = (async () => {
  const shares = NAMES.map(() => 0)
  const [card] = await Promise.all([graphics(), ...NAMES.map(async (name, i) => {
    const data = await download(file(name), (share) => {
      shares[i] = share
      tell('Downloading text recognition (81 MB, once)…', shares.reduce((sum, s, k) => sum + s * WEIGHTS[k], 0))
    })
    // Phones read each model from the browser's cache when its turn comes.
    if (!small) files[name] = data
  })])
  gpu = card
  importScripts(ORT + (gpu ? 'ort.webgpu.min.js' : 'ort.wasm.min.js'))
  ort.env.wasm.wasmPaths = ORT
  ort.env.wasm.numThreads = self.crossOriginIsolated && !small ? Math.min(4, Math.ceil((navigator.hardwareConcurrency || 2) / 2)) : 1
  ort.env.logLevel = 'error'
  postMessage({ ready: true })
})()
ready.catch((error) => postMessage({ failed: String(error?.message ?? error) }))

async function open(name) {
  if (sessions[name]) return sessions[name]
  // Text is found first and only then read, so phones never need both large models at once.
  if (small && sessions.det) {
    await sessions.det.release()
    delete sessions.det
  }
  const data = files[name] ?? await download(file(name))
  sessions[name] = await ort.InferenceSession.create(data, {
    executionProviders: gpu ? ['webgpu', 'wasm'] : ['wasm'], logSeverityLevel: 3,
  })
  return sessions[name]
}

async function run({ name, dims, input }) {
  await ready
  const session = await open(name)
  const result = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', new Float32Array(input), dims) })
  const output = result[session.outputNames[0]]
  const values = Float32Array.from(await output.getData())
  const shape = [...output.dims]
  output.dispose?.()
  return { values, dims: shape }
}

onmessage = async ({ data }) => {
  try {
    const { values, dims } = await run(data)
    postMessage({ values, dims }, [values.buffer])
  } catch (error) {
    postMessage({ failed: String(error?.message ?? error) })
  }
}
