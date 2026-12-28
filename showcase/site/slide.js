// Before and after pictures with a divider that follows the finger, the mouse or the arrow keys.
for (const box of document.querySelectorAll('.slide')) {
  const range = box.querySelector('input')
  const show = (value) => {
    range.value = value
    box.style.setProperty('--x', `${range.value}%`)
  }
  const follow = (event) => {
    const area = box.getBoundingClientRect()
    show(((event.clientX - area.left) / area.width) * 100)
  }
  range.addEventListener('input', () => show(range.value))
  box.addEventListener('pointerdown', (event) => {
    if (event.button) return
    box.setPointerCapture(event.pointerId)
    follow(event)
  })
  box.addEventListener('pointermove', (event) => {
    if (box.hasPointerCapture(event.pointerId)) follow(event)
  })
  show(box.dataset.start || 50)
}
