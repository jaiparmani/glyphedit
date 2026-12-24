/**
 * Debounced "newest wins" runner. Scheduling again aborts the request in flight,
 * and a response is delivered only if nothing newer was scheduled or cancelled.
 */
export class Latest<T> {
  private ticket = 0
  private timer: ReturnType<typeof setTimeout> | undefined
  private controller: AbortController | undefined

  constructor(private readonly delay = 80) {}

  schedule(task: (signal: AbortSignal) => Promise<T>, done: (value: T) => void, failed: (error: unknown) => void) {
    this.cancel()
    const ticket = this.ticket
    this.timer = setTimeout(() => {
      const controller = (this.controller = new AbortController())
      task(controller.signal).then(
        (value) => {
          if (ticket === this.ticket) done(value)
        },
        (error) => {
          if (ticket === this.ticket && !controller.signal.aborted) failed(error)
        },
      )
    }, this.delay)
  }

  cancel() {
    this.ticket++
    clearTimeout(this.timer)
    this.controller?.abort()
    this.controller = undefined
  }
}
