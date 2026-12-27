import { defineConfig, devices } from '@playwright/test'

const port = 8790
/** Set to test a server that is already running, for example from a container. */
const running = process.env.GLYPHEDIT_URL
/** The closest preset to an iPhone 16e: the same 390 × 844 points at three pixels each. */
const phone = { ...devices['iPhone 14'], viewport: { width: 390, height: 664 } }

export default defineConfig({
  testDir: 'e2e',
  timeout: 60_000,
  expect: { timeout: 15_000 },
  workers: 3,
  reporter: [['list']],
  use: { baseURL: running ?? `http://127.0.0.1:${port}`, trace: 'retain-on-failure', acceptDownloads: true },
  webServer: running ? undefined : {
    command: `../.venv/bin/python -W ignore ../tests/serve.py ${port}`,
    url: `http://127.0.0.1:${port}/api/ready`,
    timeout: 180_000,
    env: { GLYPHEDIT_LOG: 'ERROR' },
  },
  projects: [
    { name: 'chromium', use: devices['Desktop Chrome'] },
    { name: 'firefox', use: devices['Desktop Firefox'] },
    { name: 'webkit', use: devices['Desktop Safari'] },
    { name: 'iphone', use: phone },
    { name: 'iphone-landscape', use: { ...phone, viewport: { width: 844, height: 340 } }, testMatch: /phone/ },
  ],
})
