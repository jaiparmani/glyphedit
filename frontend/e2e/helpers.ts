import { expect, type Page } from '@playwright/test'

export type Region = { id: string; level: string; text: string; quad: [number, number][] }

/** Opens a built-in sample and returns its regions as the server knows them. */
export async function open(page: Page, title: RegExp): Promise<Region[]> {
  await page.goto('/')
  const detected = page.waitForResponse((r) => r.url().endsWith('/detect') && r.ok())
  await page.locator('.samples').getByRole('button', { name: title }).click()
  const { regions } = await (await detected).json()
  await expect(page.locator('.progress')).toHaveCount(0)
  return regions
}

export const line = (regions: Region[], start: string) => {
  const found = regions.find((r) => r.level === 'line' && r.text.startsWith(start))
  if (!found) throw new Error(`No line starts with ${start}`)
  return found
}

/** Where a region's middle is on the screen. */
export async function spot(page: Page, region: Region, at = 0.5) {
  const [a, b, , d] = region.quad
  const x = a[0] + (b[0] - a[0]) * at + (d[0] - a[0]) / 2
  const y = a[1] + (b[1] - a[1]) * at + (d[1] - a[1]) / 2
  return page.evaluate(([px, py]) => (window as any).__glyphedit.pageToScreen(px, py), [x, y])
}

export async function press(page: Page, region: Region, times = 1) {
  for (let i = 0; i < times; i++) {
    let { x, y } = await spot(page, region)
    for (let still = 0; still < 3; ) { // The page may be sliding into view
      await page.waitForTimeout(50)
      const now = await spot(page, region)
      still = now.x === x && now.y === y ? still + 1 : 0
      ;({ x, y } = now)
    }
    if (await page.evaluate(() => matchMedia('(pointer: coarse)').matches)) await page.touchscreen.tap(x, y)
    else await page.mouse.click(x, y)
    if (i + 1 < times) await page.waitForTimeout(450) // Two single clicks, not a double click
  }
}

/** The saved page as the server has it. */
export async function pixels(page: Page) {
  const id = new URL(page.url()).hash.replace('#doc=', '').split('&')[0]
  return Buffer.from(await (await page.request.get(`/api/documents/${id}/pages/0/image`)).body()).toString('base64')
}

/** On phones the panel is a sheet that may be closed. */
export async function panel(page: Page) {
  const aside = page.locator('aside')
  if (await page.evaluate(() => matchMedia('(max-width: 720px)').matches) && !(await aside.evaluate((a) => a.classList.contains('open'))))
    await page.getByRole('button', { name: 'Edit', exact: true }).click()
}

export async function save(page: Page) {
  await page.keyboard.press('Enter')
  await expect(page.getByTestId('inline-editor')).toHaveCount(0)
  await expect(page.locator('.progress')).toHaveCount(0)
}
