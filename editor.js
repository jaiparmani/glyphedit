const $ = id => document.getElementById(id)
const form = document.querySelector('form')
let file, page = 0, pages = 0, selected, busy = false, zoom = 0
let past = [], future = []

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
  async request(body, n, edit) {
    const headers = {'X-GlyphEdit':'1'}
    if (edit) headers['X-Replacement'] = btoa(Array.from(new TextEncoder().encode(edit.value),
      c => String.fromCharCode(c)).join(''))
    const response = await fetch('/page/' + n + (edit ? '?target=' + edit.id : ''),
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
    async request(body, n, edit) {
      const data = await body.arrayBuffer()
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
  $('hint').textContent = 'Page ' + (page + 1) + ' · Original font'
  $('font').textContent = span.font + ' · ' + span.size + ' pt'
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
  for (const span of info.spans) {
    const button = document.createElement('button')
    const [x,y,right,bottom] = span.box
    Object.assign(button.style, {
      left: x / info.width * 100 + '%', top: y / info.height * 100 + '%',
      width: (right-x) / info.width * 100 + '%', height: (bottom-y) / info.height * 100 + '%'
    })
    button.title = span.text
    button.setAttribute('aria-label','Edit ' + span.text)
    button.onclick = () => select(span, button)
    $('regions').append(button)
  }
  selected = null
  form.hidden = true
  $('title').textContent = info.spans.length ? 'Select text' : 'View only'
  $('hint').textContent = info.note || info.spans.length + ' text regions detected. Click text to edit it.'
  $('count').textContent = (n+1) + ' / ' + pages
  resize()
  if (reset) $('canvas').scrollTo(0,0)
  status('')
}
function load(getFile, name) {
  if (past.length && !confirm('Close this document and discard its edit history?')) return
  task(async () => {
    const data = await getFile()
    if (data.size > 20 * 1024 * 1024) throw Error('File exceeds 20 MB.')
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
    const changed = await engine.request(file, page, {id:selected.id, value:$('value').value})
    await show(changed, page)
    past.push(prior)
    if (past.length > 10) past.shift()
    future = []
    status('Applied. Font and surrounding page verified.')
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
  link.download = $('name').textContent.replace(/\.pdf$/i,'') + '-edited.pdf'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 30000)
  status('Exported the current PDF with applied edits.')
}
