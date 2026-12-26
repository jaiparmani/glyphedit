import { useSyncExternalStore } from 'react'

export type Theme = 'auto' | 'light' | 'dark'

const KEY = 'glyphedit-theme'
const listeners = new Set<() => void>()
/** Kept here as well, so the choice holds when storage is unavailable. */
let chosen: Theme | null = null

function stored(): Theme {
  try {
    const value = localStorage.getItem(KEY)
    return value === 'light' || value === 'dark' ? value : 'auto'
  } catch {
    return 'auto'
  }
}

export const getTheme = (): Theme => (chosen ??= stored())

/** Put the choice on the page. Call once at start-up. */
export function applyTheme(theme: Theme = getTheme()) {
  const root = document.documentElement
  if (theme === 'auto') delete root.dataset.theme
  else root.dataset.theme = theme
}

export function setTheme(theme: Theme) {
  chosen = theme
  try {
    localStorage.setItem(KEY, theme)
  } catch {
    /* not remembered next time */
  }
  applyTheme(theme)
  listeners.forEach((l) => l())
}

function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => void listeners.delete(listener)
}

export const useTheme = () => [useSyncExternalStore(subscribe, getTheme), setTheme] as const
