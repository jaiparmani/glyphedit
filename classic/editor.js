const $ = id => document.getElementById(id)
const form = document.querySelector('form')
let file, realText = [], page = 0, pages = 0, selected, busy = false, zoom = 0
let past = [], future = []
// Recognized words belong to one version of a file, so undo restores them too.
const words = new WeakMap()

function status(message, error = false) {
  $('status').textContent = message
  $('status').className = error ? 'error' : ''
}
function controls() {
  $('undo').disabled = !past.length
  $('redo').disabled = !future.length
  $('prev').disabled = page === 0
  $('next').disabled = page + 1 >= pages
  $('export').disabled = !file
}
async function task(fn) {
  if (busy) return
  busy = true
  document.body.inert = true
  status('Processing locally…')
  try { await fn() }
  catch (e) { status(e.message, true) }
  finally {
    busy = false
    document.body.inert = false
    controls()
  }
}
// The local server and the GitHub Pages build run the same Python engine.
const server = {
  async sample() { return (await fetch('/sample')).blob() },
  async convert(body) {
    const response = await fetch('/convert', {method:'POST', body, headers:{'X-GlyphEdit':'1'}})
    if (!response.ok) throw Error(await response.text())
    return response.blob()
  },
  async request(body, n, edit) {
    const headers = {'X-GlyphEdit':'1'}
    if (edit) headers['X-Replacement'] = btoa(Array.from(new TextEncoder().encode(edit.scan || edit.value),
      c => String.fromCharCode(c)).join(''))
    const response = await fetch('/page/' + n + (edit ? edit.scan ? '?scan=1' : '?target=' + edit.id : ''),
      {method:'POST', body, headers})
    if (!response.ok) throw Error(await response.text())
    return edit ? response.blob() : response.json()
  }
}
function browser() {
  let worker, last = 0
  const waiting = new Map()
  function fail(message) {
    worker?.terminate()
    worker = null
    for (const {reject} of waiting.values()) reject(Error(message))
    waiting.clear()
  }
  function call(name, ...args) {
    if (!worker) {
      worker = new Worker('worker.js?v=' + settings.version)
      worker.onmessage = ({data}) => {
        if (data.progress) return status(data.progress)
        if (data.fatal) return fail(data.fatal)
        const {resolve, reject} = waiting.get(data.id)
        waiting.delete(data.id)
        data.error ? reject(Error(data.error)) : resolve(data.result)
      }
      worker.onerror = () => fail('The PDF engine stopped. Try again.')
    }
    return new Promise((resolve, reject) => {
      waiting.set(++last, {resolve, reject})
      worker.postMessage({id:last, name, args})
    })
  }
  const blob = bytes => new Blob([bytes], {type:'application/pdf'})
  return {
    async sample() { return blob(await call('sample')) },
    async convert(body) { return blob(await call('convert', await body.arrayBuffer())) },
    async request(body, n, edit) {
      const data = await body.arrayBuffer()
      if (edit?.scan) return blob(await call('edit_image', data, n, edit.scan))
      return edit ? blob(await call('edit', data, n, edit.id, edit.value)) : JSON.parse(await call('view', data, n))
    }
  }
}
const settings = document.querySelector('meta[name=engine]')
settings.version = settings.dataset.version || ''
const engine = settings.content === 'browser' ? browser() : server
function resize() {
  const available = $('canvas').clientWidth - 56
  $('paper').style.width = (zoom ? zoom * 720 : Math.min(available, 820)) + 'px'
  $('zoom').textContent = zoom ? Math.round(zoom * 100) + '%' : 'Fit'
}
function select(span, button) {
  document.querySelector('.selected')?.classList.remove('selected')
  button.classList.add('selected')
  selected = span
  $('title').textContent = 'Edit text'
  $('hint').textContent = 'Page ' + (page + 1) + (span.image ? ' · Similar font' : ' · Original font')
  $('font').textContent = span.image ? 'Text in image' : span.font + ' · ' + span.size + ' pt'
  $('style').hidden = !span.image
  $('method').textContent = span.image
    ? 'Covers the word and draws the new text in a similar font. The page gets a small printed note saying its image text was edited.'
    : 'Uses the original PDF font. If a character cannot be verified, the edit is blocked.'
  form.hidden = false
  $('value').value = span.text
  $('value').focus()
  $('value').select()
  status('')
}
async function show(data, n, reset = false) {
  const info = await engine.request(data, n)
  const image = new Image()
  image.src = 'data:image/png;base64,' + info.image
  await image.decode()
  image.alt = 'Page ' + (n + 1)
  $('paper').querySelector('img').replaceWith(image)
  file = data
  page = n
  pages = info.pages
  $('welcome').hidden = true
  $('paper').hidden = false
  $('regions').replaceChildren()
  const found = words.get(data)?.[n]
  const spans = info.spans.concat(found || [])
  for (const span of spans) {
    const button = document.createElement('button')
    const [x,y,right,bottom] = span.box
    Object.assign(button.style, {
      left: x / info.width * 100 + '%', top: y / info.height * 100 + '%',
      width: (right-x) / info.width * 100 + '%', height: (bottom-y) / info.height * 100 + '%'
    })
    button.title = span.text
    if (span.image) button.className = 'word'
    button.setAttribute('aria-label','Edit ' + span.text)
    button.onclick = () => select(span, button)
    $('regions').append(button)
  }
  selected = null
  form.hidden = true
  realText = info.spans
  $('copy').hidden = !info.images
  $('recognize').hidden = !info.images || Boolean(found)
  $('title').textContent = spans.length ? 'Select text' : info.images ? 'Text in image' : 'View only'
  $('hint').textContent = spans.length ? spans.length + ' text regions detected. Click text to edit it.'
    : found ? 'No words recognized in this image.'
    : info.images ? 'This page is an image. Make a clean copy with editable text, or find words to replace in the image.' : info.note
  $('count').textContent = (n+1) + ' / ' + pages
  resize()
  if (reset) $('canvas').scrollTo(0,0)
  status('')
}
let reader
function recognizer() {
  const base = 'https://cdn.jsdelivr.net/npm/'
  reader ??= (async () => {
    await new Promise((resolve, reject) => {
      const script = document.createElement('script')
      script.src = base + 'tesseract.js@7.0.0/dist/tesseract.min.js'
      script.onload = resolve
      script.onerror = () => reject(Error('Text recognition could not load. Check your connection.'))
      document.head.append(script)
    })
    return Tesseract.createWorker('eng')
  })().catch(error => { reader = null; throw error })
  return reader
}
async function recognize() {
  status('Finding text. The first time takes longer…')
  const image = $('paper').querySelector('img')
  const scale = Math.min(1, 3000 / Math.max(image.naturalWidth, image.naturalHeight))
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(image.naturalWidth * scale)
  canvas.height = Math.round(image.naturalHeight * scale)
  canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height)
  const {data} = await (await recognizer()).recognize(canvas, {}, {blocks:true})
  const info = await engine.request(file, page)
  const sx = info.width / canvas.width, sy = info.height / canvas.height
  const inside = (box, x, y) => x >= box[0] && x <= box[2] && y >= box[1] && y <= box[3]
  const found = (data.blocks || []).flatMap(b => b.paragraphs).flatMap(p => p.lines).flatMap((l, line) => l.words.map(w => ({...w, line})))
    .filter(w => w.confidence >= 40 && /[\p{L}\p{N}]/u.test(w.text))
    .map(w => ({image:true, line:w.line, text:w.text, box:[w.bbox.x0*sx, w.bbox.y0*sy, w.bbox.x1*sx, w.bbox.y1*sy]}))
    // Real text, and the edit label at the foot of the page, are not image words.
    .filter(w => { const x = (w.box[0]+w.box[2])/2, y = (w.box[1]+w.box[3])/2
      return y < info.height * .985 && !info.spans.some(s => inside(s.box, x, y)) })
  words.set(file, {...words.get(file), [page]:found})
  await show(file, page)
}
$('recognize').onclick = () => task(recognize)
$('copy').onclick = () => task(async () => {
  if (!words.get(file)?.[page]) await recognize()
  const found = words.get(file)[page].map(({text, box, line}) => ({text, box, line}))
  const typed = realText.map((s, i) => ({text:s.text, box:s.box, line:'typed' + i}))
  const prior = {file,page}
  const known = words.get(file)
  const made = await engine.request(file, page, {scan:JSON.stringify({words:found.concat(typed)})})
  words.set(made, {...known, [page]:undefined})
  await show(made, page)
  past.push(prior)
  if (past.length > 10) past.shift()
  future = []
  status('Editable copy ready. Check it against the image: recognition can misread text.')
})
function load(getFile, name) {
  if (past.length && !confirm('Close this document and discard its edit history?')) return
  task(async () => {
    let data = await getFile()
    if (data.size > 20 * 1024 * 1024) throw Error('File exceeds 20 MB.')
    if (await data.slice(0, 5).text() !== '%PDF-') data = await engine.convert(data)
    await show(data, 0, true)
    past = []
    future = []
    $('name').textContent = name
  })
}
function openFile(data) { if (data) load(() => data, data.name) }
$('demo').onclick = () => load(() => engine.sample(), 'Weekend.pdf')
$('choose').onclick = $('open').onclick = () => $('file').click()
$('file').onchange = e => { openFile(e.target.files[0]); e.target.value = '' }
window.ondragover = e => e.preventDefault()
window.ondrop = e => { e.preventDefault(); openFile(e.dataTransfer.files[0]) }
window.onresize = resize
$('prev').onclick = () => task(() => show(file, page-1, true))
$('next').onclick = () => task(() => show(file, page+1, true))
$('plus').onclick = () => { zoom = Math.min(3, (zoom || $('paper').offsetWidth/720) + .2); resize() }
$('minus').onclick = () => { zoom = Math.max(.3, (zoom || $('paper').offsetWidth/720) - .2); resize() }
$('zoom').onclick = () => { zoom = 0; resize() }
form.onsubmit = e => {
  e.preventDefault()
  if (!selected || selected.text === $('value').value) return status('Change the text first.')
  task(async () => {
    const prior = {file,page}
    const span = selected, value = $('value').value
    const changed = await engine.request(file, page, span.image
      ? {scan:JSON.stringify({box:span.box, text:span.text, value, font:$('family').value})}
      : {id:span.id, value})
    const known = words.get(file)
    if (known) words.set(changed, {...known, ...(known[page] && {[page]:known[page].filter(w => w !== span)})})
    await show(changed, page)
    past.push(prior)
    if (past.length > 10) past.shift()
    future = []
    status(span.image ? 'Applied in a similar font and labeled. Check the preview.' : 'Applied. Font and surrounding page verified.')
  })
}
function restore(from, to) {
  task(async () => {
    const current = {file,page}
    const item = from.at(-1)
    await show(item.file, item.page, page !== item.page)
    from.pop()
    to.push(current)
  })
}
$('undo').onclick = () => restore(past, future)
$('redo').onclick = () => restore(future, past)
$('export').onclick = () => {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(file)
  link.download = $('name').textContent.replace(/\.(pdf|jpe?g|png)$/i,'') + '-edited.pdf'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 30000)
  status('Exported the current PDF with applied edits.')
}
// An open tab or cached page would otherwise keep running an old engine.
async function refresh() {
  if (!settings.version || file || busy) return
  try {
    const response = await fetch(location.pathname, {cache:'no-store'})
    const latest = (await response.text()).match(/data-version="(\w+)"/)?.[1]
    const address = '?v=' + latest
    if (latest && latest !== settings.version && location.search !== address && !file && !busy)
      location.replace(location.pathname + address)
  } catch { /* Offline: keep the current version. */ }
}
window.addEventListener('focus', refresh)
refresh()
