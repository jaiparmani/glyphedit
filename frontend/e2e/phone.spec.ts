import { expect, test } from '@playwright/test'
import { line, open, press } from './helpers'

test.beforeEach(({}, info) => test.skip(!info.project.name.startsWith('iphone'), 'Only for phones'))

test('nothing is wider than the screen and the page gets most of it', async ({ page }) => {
  await open(page, /clipping/i)
  const size = page.viewportSize()!
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(size.width)
  const canvas = (await page.locator('.canvas').boundingBox())!
  expect((canvas.width * canvas.height) / (size.width * size.height)).toBeGreaterThan(0.38)
})

test('buttons are big enough for a finger and fields do not make the phone zoom', async ({ page }) => {
  const regions = await open(page, /clipping/i)
  await press(page, line(regions, 'Ferry'))
  await expect(page.getByTestId('font-match').first()).toBeAttached()
  const small = await page.evaluate(() => [...document.querySelectorAll('button')]
    .filter((b) => b.offsetParent && b.getBoundingClientRect().height < 43).map((b) => b.textContent))
  expect(small).toEqual([])
  const tiny = await page.evaluate(() => [...document.querySelectorAll('input:not([type=checkbox]):not([type=radio]):not([type=range]):not([hidden]), textarea:not(.inline)')]
    .filter((i) => parseFloat(getComputedStyle(i).fontSize) < 16).length)
  expect(tiny).toBe(0)
})

test('typing closes the sheet and stays above the keyboard', async ({ page }) => {
  const regions = await open(page, /clipping/i)
  const target = line(regions, 'Ferry')
  await press(page, target)
  await page.getByTestId('type').click()
  const editor = page.getByTestId('inline-editor')
  await expect(editor).toBeFocused()
  // The keyboard takes about 300 points in portrait and most of the height in landscape.
  const size = page.viewportSize()!
  await page.setViewportSize({ width: size.width, height: size.height > 400 ? size.height - 260 : size.height })
  await page.waitForTimeout(300)
  const canvas = (await page.locator('.canvas').boundingBox())!
  const box = (await editor.boundingBox())!
  expect(box.y).toBeGreaterThanOrEqual(canvas.y - 2)
  expect(box.y).toBeLessThan(canvas.y + canvas.height)
})

test('two fingers zoom around the point between them', async ({ page }) => {
  await open(page, /clipping/i)
  const before = await page.locator('output').textContent()
  await page.locator('.canvas').evaluate((stage) => {
    const box = stage.getBoundingClientRect()
    const [x, y] = [box.left + box.width / 2, box.top + box.height / 2]
    const send = (type: string, id: number, dx: number) => (type === 'pointerdown' ? stage : window).dispatchEvent(
      new PointerEvent(type, { pointerId: id, pointerType: 'touch', clientX: x + dx, clientY: y, bubbles: true }))
    send('pointerdown', 1, -20); send('pointerdown', 2, 20)
    for (let d = 20; d <= 60; d += 10) { send('pointermove', 1, -d); send('pointermove', 2, d) }
    send('pointerup', 1, 0); send('pointerup', 2, 0)
  })
  await expect(page.locator('output')).not.toHaveText(before!)
})

test('typing leaves only the page, Cancel and Done, with print large enough to read', async ({ page }, info) => {
  test.skip(info.project.name !== 'iphone')
  const regions = await open(page, /clipping/i)
  const target = line(regions, 'Volunteers')
  const zoom = page.locator('output')
  const before = await zoom.textContent()
  await press(page, target)
  await page.getByTestId('type').click()
  const editor = page.getByTestId('inline-editor')
  await expect(editor).toBeFocused()
  await expect(page.locator('.modes')).toBeHidden()
  await expect(page.locator('aside')).toBeHidden()
  await expect.poll(async () => (await editor.boundingBox())!.width).toBeGreaterThan(page.viewportSize()!.width * 0.6)
  await editor.fill('Volunteers spent ten years')
  await page.getByTestId('typing-done').tap()
  await expect(editor).toHaveCount(0)
  await expect(page.getByTestId('undo')).toBeEnabled()
  await expect(zoom).toHaveText(before!)
})

test('the page is fitted again when the phone is turned', async ({ page }, info) => {
  test.skip(info.project.name !== 'iphone')
  await open(page, /clipping/i)
  for (const size of [{ width: 844, height: 340 }, { width: 390, height: 664 }]) {
    await page.setViewportSize(size)
    await expect.poll(async () => {
      const canvas = (await page.locator('.canvas').boundingBox())!
      const top = await page.evaluate(() => (window as any).__glyphedit.pageToScreen(0, 0))
      return top.x >= canvas.x && top.y >= canvas.y && top.x < canvas.x + canvas.width && top.y < canvas.y + canvas.height
    }).toBe(true)
  }
})
