import { useState } from 'react'

export type Theme = 'light' | 'dark'
const KEY = 'kerniq-theme'

/** Light is the default; the choice is remembered per browser. index.html applies it before first paint. */
export function currentTheme(): Theme {
  return document.documentElement.classList.contains('dark') ? 'dark' : 'light'
}

export function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(currentTheme)
  const toggle = () => {
    const next: Theme = theme === 'dark' ? 'light' : 'dark'
    document.documentElement.classList.toggle('dark', next === 'dark')
    try { localStorage.setItem(KEY, next) } catch { /* private mode: still switches for this visit */ }
    setTheme(next)
  }
  return [theme, toggle]
}
