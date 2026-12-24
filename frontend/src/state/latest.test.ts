import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Latest } from './latest'

beforeEach(() => vi.useFakeTimers())
afterEach(() => vi.useRealTimers())

function deferred() {
  let resolve!: (v: string) => void
  let reject!: (e: unknown) => void
  const promise = new Promise<string>((a, b) => ((resolve = a), (reject = b)))
  return { promise, resolve, reject }
}

describe('stale previews', () => {
  it('debounces to the last request', async () => {
    const latest = new Latest<string>(80)
    const first = vi.fn(async () => 'a')
    const done = vi.fn()
    latest.schedule(first, done, vi.fn())
    vi.advanceTimersByTime(50)
    latest.schedule(async () => 'b', done, vi.fn())
    await vi.advanceTimersByTimeAsync(80)
    expect(first).not.toHaveBeenCalled()
    expect(done.mock.calls).toEqual([['b']])
  })

  it('aborts the request in flight and ignores its late answer', async () => {
    const latest = new Latest<string>(80)
    const slow = deferred()
    let signal: AbortSignal | undefined
    const done = vi.fn()
    const failed = vi.fn()
    latest.schedule((s) => ((signal = s), slow.promise), done, failed)
    await vi.advanceTimersByTimeAsync(80)
    latest.schedule(async () => 'new', done, failed)
    expect(signal?.aborted).toBe(true)
    await vi.advanceTimersByTimeAsync(80)
    slow.resolve('old')
    await vi.advanceTimersByTimeAsync(0)
    expect(done.mock.calls).toEqual([['new']])
    expect(failed).not.toHaveBeenCalled()
  })

  it('delivers nothing after cancel', async () => {
    const latest = new Latest<string>(0)
    const slow = deferred()
    const done = vi.fn()
    const failed = vi.fn()
    latest.schedule(() => slow.promise, done, failed)
    await vi.advanceTimersByTimeAsync(0)
    latest.cancel()
    slow.reject(new Error('late'))
    await vi.advanceTimersByTimeAsync(0)
    expect(done).not.toHaveBeenCalled()
    expect(failed).not.toHaveBeenCalled()
  })
})
