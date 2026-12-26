import { expect, test } from '@playwright/test'

test('the showcase shows every example, fits the screen and compares by drag and by keyboard', async ({ page }) => {
  const problems: string[] = []
  page.on('pageerror', (e) => problems.push(e.message))
  page.on('response', (r) => r.status() >= 400 && problems.push(r.url()))
  page.on('console', (m) => m.type() === 'error' && problems.push(m.text()))
  await page.goto('/showcase/')
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  const pictures = await page.evaluate(async () => {
    const all = [...document.images]
    all.forEach((i) => (i.loading = 'eager'))
    await Promise.all(all.map((i) => i.decode()))
    return all.filter((i) => Math.abs(i.naturalWidth / i.naturalHeight - Number(i.getAttribute('width')) / Number(i.getAttribute('height'))) > 0.02).map((i) => i.src)
  })
  expect(pictures, 'Sizes in the page must be those of the pictures').toEqual([])
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0)

  const slide = page.locator('.slide').first()
  await slide.scrollIntoViewIfNeeded()
  const area = (await slide.boundingBox())!
  await page.mouse.move(area.x + area.width * 0.3, area.y + 40)
  await page.mouse.down()
  await page.mouse.move(area.x + area.width * 0.8, area.y + 40, { steps: 4 })
  await page.mouse.up()
  await expect(slide.locator('input')).toHaveValue('80')
  await slide.locator('input').focus()
  await page.keyboard.press('ArrowLeft')
  await expect(slide.locator('input')).toHaveValue('78')
  expect(await slide.evaluate((e) => getComputedStyle(e).getPropertyValue('--x'))).toBe('78%')
  expect(problems).toEqual([])
})
