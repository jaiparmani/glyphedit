import { useTheme, type Theme } from '../state/theme'

const CHOICES: Record<Theme, { icon: string; label: string; next: Theme }> = {
  auto: { icon: '◐', label: 'Theme: automatic', next: 'light' },
  light: { icon: '☀︎', label: 'Theme: light', next: 'dark' },
  dark: { icon: '☾', label: 'Theme: dark', next: 'auto' },
}

export function ThemeButton() {
  const [theme, setTheme] = useTheme()
  const { icon, label, next } = CHOICES[theme]
  return (
    <button type="button" className="theme-button" aria-label={label} title={label} onClick={() => setTheme(next)}>
      <span aria-hidden="true">{icon}</span>
    </button>
  )
}
