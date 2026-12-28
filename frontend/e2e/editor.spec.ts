import { readFile } from 'node:fs/promises'
import { expect, test } from '@playwright/test'
import { line, open, panel, pixels, press, save, spot } from './helpers'

test('the first click selects and the second types', async ({ page }) => {
  const regions = await open(page, /clipping/i)
  const target = line(regions, 'Ferry')
  await press(page, target)
  await expect(page.getByTestId('read-as')).toHaveText(target.text)
  await expect(page.getByTestId('inline-editor')).toHaveCount(0)
  await press(page, target)
  await expect(page.getByTestId('inline-editor')).toBeFocused()
})

test('an edit is previewed, saved, undone and redone without loss', async ({ page }) => {
  const regions = await open(page, /clipping/i)
  const before = await pixels(page)
  const target = line(regions, 'Ferry')
  await press(page, target, 2)
  const editor = page.getByTestId('inline-editor')
  await expect(page.getByTestId('font-match').first()).toBeAttached()
  const preview = page.waitForResponse((r) => r.url().endsWith('/preview') && r.ok())
  await editor.fill('Winter Boats Return')
  await preview
  await save(page)
  const after = await pixels(page)
  expect(after).not.toBe(before)
  await page.getByTestId('undo').click()
  await expect(page.getByTestId('redo')).toBeEnabled()
  expect(await pixels(page)).toBe(before)
  // The button is also off while the request runs, so wait for the answer itself.
  const redone = page.waitForResponse((r) => r.url().endsWith('/redo') && r.ok())
  await page.getByTestId('redo').click()
  await redone
  await expect(page.getByTestId('redo')).toBeDisabled()
  expect(await pixels(page)).toBe(after)
  // Nothing is lost when the page is closed and opened again.
  await page.reload()
  await expect(page.getByTestId('undo')).toBeEnabled()
  expect(await pixels(page)).toBe(after)
})

test('five fonts with live samples are offered and can be chosen', async ({ page }) => {
  const regions = await open(page, /clipping/i)
  await press(page, line(regions, 'Ferry'))
  const matches = page.getByTestId('font-match')
  await expect(matches).toHaveCount(5)
  await expect(matches.first()).toContainText('Playfair Display')
  await expect(matches.first().locator('.specimen')).toHaveCSS('font-family', /ge-/)
  await expect(page.getByTestId('font-unsure')).toHaveCount(0)
  await matches.nth(1).click()
  await expect(matches.nth(1)).toHaveAttribute('aria-pressed', 'true')
})

test('misread text can be corrected without touching the page', async ({ page }) => {
  const regions = await open(page, /clipping/i)
  const before = await pixels(page)
  await press(page, line(regions, 'Ferry'))
  await page.getByTestId('misread').click()
  await page.getByTestId('correct-text').fill('Fairy Times Change')
  await page.getByTestId('correct-save').click()
  await expect(page.getByTestId('read-as')).toHaveText('Fairy Times Change')
  await expect(page.getByText('Corrected by you')).toBeVisible()
  expect(await pixels(page)).toBe(before)
})

test('find and replace shows every change first and is one undo step', async ({ page }) => {
  await open(page, /clipping/i)
  const before = await pixels(page)
  await panel(page)
  await page.getByText('Find and replace').click()
  await page.getByTestId('find').fill('the')
  await page.getByTestId('replace-with').fill('our')
  await page.getByLabel('Whole words only').check()
  await page.getByLabel('Match capitals').check()
  await page.getByTestId('find-all').click()
  const hits = page.locator('.hits li')
  await expect(hits.first()).toBeVisible()
  const count = await hits.count()
  expect(count).toBeGreaterThan(3)
  await hits.first().getByRole('checkbox').uncheck()
  await page.getByTestId('replace-all').click()
  await expect(page.locator('.progress')).toHaveCount(0, { timeout: 45_000 })
  await expect(page.getByTestId('undo')).toBeEnabled()
  expect(await pixels(page)).not.toBe(before)
  await page.getByTestId('undo').click()
  await expect(page.getByTestId('undo')).toBeDisabled()
  expect(await pixels(page)).toBe(before)
})

test('reset takes back everything and can itself be undone', async ({ page }) => {
  const regions = await open(page, /clipping/i)
  const before = await pixels(page)
  await press(page, line(regions, 'Ferry'), 2)
  await page.getByTestId('inline-editor').fill('Boats')
  await save(page)
  await panel(page)
  await page.locator('.history summary').click()
  await page.getByTestId('reset-all').click()
  await expect(page.getByTestId('reset-all')).toHaveCount(0)
  expect(await pixels(page)).toBe(before)
  await page.getByTestId('undo').click()
  await expect(page.getByTestId('redo')).toBeEnabled()
  expect(await pixels(page)).not.toBe(before)
})

test('a lost connection keeps the typing and offers to try again', async ({ page, context }) => {
  const regions = await open(page, /clipping/i)
  await press(page, line(regions, 'Ferry'), 2)
  const editor = page.getByTestId('inline-editor')
  await expect(page.getByTestId('font-match').first()).toBeAttached()
  await editor.fill('Late Boats')
  await context.route('**/edits', (route) => route.abort())
  await page.keyboard.press('Enter')
  await expect(page.getByTestId('retry')).toBeVisible()
  await expect(editor).toHaveValue('Late Boats')
  await context.unroute('**/edits')
  await page.getByTestId('retry').click()
  await expect(editor).toHaveCount(0)
  await expect(page.getByTestId('undo')).toBeEnabled()
})

test('a server crash is explained and the document survives', async ({ page, context }) => {
  await context.route('**/detect', (route) => route.fulfill({ status: 500, contentType: 'application/json', body: '{"detail":"GlyphEdit could not finish that. Your saved edits are safe."}' }))
  await page.goto('/')
  await page.locator('.samples').getByRole('button', { name: /clipping/i }).click()
  await expect(page.getByText('The text on this page could not be read.')).toBeVisible()
  await context.unroute('**/detect')
  await page.getByRole('button', { name: 'Try again' }).last().click()
  await expect(page.getByText('The text on this page could not be read.')).toHaveCount(0)
})

for (const [kind, magic] of [['PDF', '%PDF-'], ['PNG', '\x89PNG'], ['JPEG', '\xff\xd8\xff']] as const)
  test(`export as ${kind} produces a real file`, async ({ page }) => {
    const regions = await open(page, /clipping/i)
    await press(page, line(regions, 'Ferry'), 2)
    await page.getByTestId('inline-editor').fill('Boats Today')
    await save(page)
    await page.getByTestId('export-open').click()
    await page.getByRole('radio', { name: kind }).check()
    const saved = page.waitForEvent('download')
    await page.getByTestId('export-download').click()
    // Phones that can share offer that first; the plain download is beside it.
    const direct = page.getByTestId('export-save')
    const file = await Promise.race([saved, direct.waitFor().then(async () => (await direct.click(), saved), () => saved)])
    const data = await readFile(await file.path())
    expect(data.subarray(0, magic.length).toString('latin1')).toBe(magic)
    expect(data.length).toBeGreaterThan(20_000)
    expect(file.suggestedFilename()).toMatch(/-edited\./)
  })

test('pages have pictures to move between', async ({ page }) => {
  await page.goto('/')
  await page.getByTestId('file-input').setInputFiles({ name: 'three.pdf', mimeType: 'application/pdf', buffer: threePages() })
  await expect(page.getByTestId('thumb-2')).toBeAttached()
  await expect(page.getByTestId('thumb-0')).toHaveAttribute('aria-current', 'page')
  await page.getByTestId('thumb-2').click()
  await expect(page.getByTestId('thumb-2')).toHaveAttribute('aria-current', 'page')
  await expect(page).toHaveURL(/page=3/)
  await expect(page.getByTestId('thumb-2').locator('img')).toHaveJSProperty('complete', true)
})

test('a photo without text is not treated as a failure', async ({ page }) => {
  await page.goto('/')
  const png = Buffer.from(await page.evaluate(async () => {
    const canvas = Object.assign(document.createElement('canvas'), { width: 400, height: 300 })
    const paint = canvas.getContext('2d')!
    paint.fillStyle = '#7a9'
    paint.fillRect(0, 0, 400, 300)
    return canvas.toDataURL().split(',')[1]
  }), 'base64')
  await page.getByTestId('file-input').setInputFiles({ name: 'field.png', mimeType: 'image/png', buffer: png })
  await expect(page.getByTestId('no-text')).toBeVisible()
  await expect(page.locator('.message')).toHaveCount(0)
})

test('a damaged file is refused in plain words', async ({ page }) => {
  await page.goto('/')
  await page.getByTestId('file-input').setInputFiles({ name: 'broken.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-1.7 nothing here') })
  await expect(page.locator('.message')).toContainText(/damaged/i)
})

test('compare shows the original until tapped again', async ({ page }) => {
  await open(page, /clipping/i)
  const button = page.getByTestId('compare')
  await button.click()
  await expect(button).toHaveAttribute('aria-pressed', 'true')
  await button.click()
  await expect(button).toHaveAttribute('aria-pressed', 'false')
})

test('clicking beside the text saves it', async ({ page }) => {
  const regions = await open(page, /clipping/i)
  const target = line(regions, 'Ferry')
  await press(page, target, 2)
  await expect(page.getByTestId('font-match').first()).toBeAttached()
  await page.getByTestId('inline-editor').fill('Boats')
  const { x, y } = await spot(page, target, 1.45)
  await page.mouse.click(x, y)
  await expect(page.getByTestId('undo')).toBeEnabled()
})

/** A small PDF with three pages of text, written by hand. */
function threePages() {
  const parts = ['%PDF-1.4\n']
  const at: number[] = []
  const add = (body: string) => {
    at.push(parts.join('').length)
    parts.push(`${at.length} 0 obj\n${body}\nendobj\n`)
  }
  add('<</Type/Catalog/Pages 2 0 R>>')
  add('<</Type/Pages/Kids[4 0 R 6 0 R 8 0 R]/Count 3>>')
  add('<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>')
  for (let i = 0; i < 3; i++) {
    const text = `BT /F1 24 Tf 40 200 Td (This is page ${i + 1}) Tj ET`
    add(`<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 400]/Contents ${5 + 2 * i} 0 R/Resources<</Font<</F1 3 0 R>>>>>>`)
    add(`<</Length ${text.length}>>stream\n${text}\nendstream`)
  }
  const start = parts.join('').length
  parts.push(`xref\n0 ${at.length + 1}\n0000000000 65535 f \n${at.map((n) => `${String(n).padStart(10, '0')} 00000 n \n`).join('')}`)
  parts.push(`trailer<</Size ${at.length + 1}/Root 1 0 R>>\nstartxref\n${start}\n%%EOF`)
  return Buffer.from(parts.join(''), 'latin1')
}

test('a PDF without the needed letters offers a full font before anything changes', async ({ page }) => {
  await page.goto('/')
  await page.getByTestId('file-input').setInputFiles('e2e/coves.pdf')
  await panel(page)
  await page.getByTestId('region-item').filter({ hasText: 'Eleven quiet coves' }).click()
  await panel(page)
  await page.getByLabel('Replacement').fill('Twelve quiet coves')
  await page.getByTestId('commit').click()
  await expect(page.locator('.message')).toContainText('has no “T w”')
  await expect(page.getByTestId('undo')).toBeDisabled()
  await page.getByRole('button', { name: 'Use Crimson Text Bold' }).click()
  await expect(page.getByTestId('undo')).toBeEnabled()
  await expect(page.locator('.message')).toHaveCount(0)
})
