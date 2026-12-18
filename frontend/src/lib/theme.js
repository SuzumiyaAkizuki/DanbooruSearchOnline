import { THEME_STORAGE_KEY } from './workspace.js'

const STYLE_TAG_ID = 'danbooru-theme-vars'

export function injectThemePalette(themeConfig) {
  if (!themeConfig || !themeConfig.light || !themeConfig.dark) return
  const buildVars = (palette, scheme) =>
    Object.entries(palette)
      .map(([k, v]) => `--${k}: ${v};`)
      .concat(`color-scheme: ${scheme};`)
      .join(' ')

  const css = `
:root { ${buildVars(themeConfig.light, 'light')} }
html.dark { ${buildVars(themeConfig.dark, 'dark')} }
`.trim()

  let styleEl = document.getElementById(STYLE_TAG_ID)
  if (!styleEl) {
    styleEl = document.createElement('style')
    styleEl.id = STYLE_TAG_ID
    document.head.appendChild(styleEl)
  }
  styleEl.textContent = css
}

export function resolveInitialThemeMode(defaultMode = 'light') {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY)
    if (saved === 'light' || saved === 'dark') return saved
  } catch {
    // ignore
  }
  return defaultMode === 'dark' ? 'dark' : 'light'
}

export function applyThemeMode(mode) {
  const isDark = mode === 'dark'
  document.documentElement.classList.toggle('dark', isDark)
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, isDark ? 'dark' : 'light')
  } catch {
    // ignore
  }
}
