import { useEffect, useRef, useState, type FormEvent } from 'react'
import { store, useStore, type State } from '../state/store'

export function PasswordDialog() {
  const locked = useStore((s) => s.locked)
  return locked ? <PasswordForm locked={locked} /> : null
}

function PasswordForm({ locked }: { locked: NonNullable<State['locked']> }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const [working, setWorking] = useState(false)

  useEffect(() => {
    if (!dialog.current!.open) dialog.current!.showModal()
    input.current!.focus()
  }, [locked])

  async function submit(event: FormEvent) {
    event.preventDefault()
    const value = input.current!.value
    if (working || !value) return
    input.current!.value = ''
    setWorking(true)
    await store.openFile(locked.file, value)
    setWorking(false)
    // Neither opened nor refused: close, so the error message behind the dialog can be read.
    if (store.get().locked === locked) store.set({ locked: null })
  }

  return (
    <dialog
      ref={dialog}
      aria-labelledby="password-title"
      onCancel={(e) => working && e.preventDefault()}
      onClose={() => store.set({ locked: null })}
    >
      <form onSubmit={(e) => void submit(e)}>
        <h2 id="password-title">This PDF needs a password</h2>
        <p className="hint file-name">{locked.file.name}</p>
        <label className="block">
          Password
          <input ref={input} type="password" className="wide" autoComplete="off" readOnly={working} aria-describedby="password-note" />
        </label>
        {locked.wrong && !working && <p className="warning" role="alert">That password does not open this PDF.</p>}
        <p className="hint" id="password-note">The password is only used on this computer.</p>
        <div className="row-buttons end">
          <button type="button" disabled={working} onClick={() => store.set({ locked: null })}>Cancel</button>
          <button type="submit" className="primary" disabled={working}>{working ? 'Opening…' : 'Open'}</button>
        </div>
      </form>
    </dialog>
  )
}
