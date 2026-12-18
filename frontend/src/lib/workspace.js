// 100% 兼容 core/workspace.py 与 webui/helpers.py 的纯浏览器工作区数据协议

export const WORKSPACE_SCHEMA_VERSION = 1
export const HISTORY_SCHEMA_VERSION = 2
export const LEGACY_HISTORY_SCHEMA_VERSION = 1
export const FAVORITES_SCHEMA_VERSION = 1
export const BACKUP_SCHEMA_VERSION = 1

export const CONFIG_STORAGE_KEY = 'danbooru_search_config'
export const CONFIG_VERSION = 7
export const WORKSPACE_STORAGE_KEY = 'danbooru_workspace_v1'
export const HISTORY_STORAGE_KEY = 'danbooru_search_history_v1'
export const FAVORITES_STORAGE_KEY = 'danbooru_favorites_v1'
export const LEGACY_STAGED_STORAGE_KEY = 'danbooru_staged_tags'
export const THEME_STORAGE_KEY = 'danbooru_next_theme_v1'

export const SUPPORTED_PROMPT_FORMATS = new Set(['sdxl', 'nai', 'anima'])
export const ARTIST_SELECTION_ORIGINS = new Set([
  'artist_search',
  'artist_recommendation',
  'prompt_import_artist',
])

export const MAX_SELECTED_TAGS = 2000
export const MAX_QUERIES = 100
export const MAX_DISMISSED = 2000
export const MAX_HISTORY_ITEMS = 100
export const MAX_FAVORITES = 200

export const DEFAULT_LAYERS = ['英文', '中文扩展词', '释义', '中文核心词', 'artist']
export const DEFAULT_CATEGORIES = ['General', 'Character', 'Copyright']

export const DEFAULT_CONFIG = Object.freeze({
  version: CONFIG_VERSION,
  top_k: 5,
  limit: 80,
  popularity_weight: 0.15,
  show_nsfw: false,
  use_segmentation: true,
  search_mode: '完整场景',
  selected_layers: {
    英文: true,
    中文扩展词: true,
    释义: true,
    中文核心词: true,
    artist: true,
  },
  selected_cats: {
    General: true,
    Character: true,
    Copyright: true,
  },
  group_mode: 'off',
  max_per_group: 2,
  prompt_format: 'sdxl',
  sw_semantic: false,
  sw_layer: false,
  sw_source: false,
  rows_per_page: 15,
  search_query: '',
  dismissed_announcement_version: '',
})

export function utcNowIso() {
  return new Date().toISOString()
}

function randomHex(len = 24) {
  if (typeof crypto !== 'undefined' && crypto.getRandomValues) {
    const bytes = new Uint8Array(Math.ceil(len / 2))
    crypto.getRandomValues(bytes)
    return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('').slice(0, len)
  }
  let out = ''
  while (out.length < len) {
    out += Math.floor(Math.random() * 16).toString(16)
  }
  return out.slice(0, len)
}

function deepCloneJson(value) {
  return JSON.parse(JSON.stringify(value))
}

export function cleanText(value, maxLength = 500) {
  if (value === null || value === undefined) return ''
  return String(value).trim().slice(0, maxLength)
}

export function cleanWeight(value) {
  const num = Number(value)
  if (!Number.isFinite(num)) return 1.0
  const clamped = Math.min(5.0, Math.max(0.1, num))
  return Math.round(clamped * 10) / 10
}

export function newWorkspace(promptFormat = 'sdxl') {
  const now = utcNowIso()
  return {
    schema_version: WORKSPACE_SCHEMA_VERSION,
    workspace_id: `ws_${randomHex(32)}`,
    title: '',
    queries: [],
    selected: [],
    dismissed: [],
    prompt_format: SUPPORTED_PROMPT_FORMATS.has(promptFormat) ? promptFormat : 'sdxl',
    updated_at: now,
  }
}

export function normalizeWorkspace(raw) {
  let data = raw
  if (typeof data === 'string') {
    data = JSON.parse(data)
  }
  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    throw new Error('workspace must be a JSON object')
  }
  if (data.schema_version !== WORKSPACE_SCHEMA_VERSION) {
    throw new Error('unsupported workspace schema_version')
  }
  const now = utcNowIso()
  const workspaceId = cleanText(data.workspace_id, 100) || `ws_${randomHex(32)}`
  const queries = []
  if (Array.isArray(data.queries)) {
    for (const item of data.queries.slice(0, MAX_QUERIES)) {
      if (!item || typeof item !== 'object') continue
      const q = cleanText(item.query, 4000)
      if (!q) continue
      queries.push({
        query: q,
        searched_at: cleanText(item.searched_at, 100) || now,
        settings: item.settings && typeof item.settings === 'object' && !Array.isArray(item.settings)
          ? { ...item.settings }
          : {},
      })
    }
  }

  const selected = []
  const seen = new Set()
  if (Array.isArray(data.selected)) {
    for (const item of data.selected.slice(0, MAX_SELECTED_TAGS)) {
      if (!item || typeof item !== 'object') continue
      const tag = cleanText(item.tag, 300)
      if (!tag || seen.has(tag)) continue
      seen.add(tag)
      selected.push({
        tag,
        cn_name: cleanText(item.cn_name, 1000),
        weight: cleanWeight(item.weight ?? 1.0),
        origin: cleanText(item.origin, 100) || 'unknown',
        source: cleanText(item.source, 1000),
        added_at: cleanText(item.added_at, 100) || now,
      })
    }
  }

  const dismissed = []
  if (Array.isArray(data.dismissed)) {
    for (const item of data.dismissed.slice(0, MAX_DISMISSED)) {
      if (typeof item === 'string') {
        dismissed.push(item.slice(0, 300))
      } else if (item && typeof item === 'object') {
        dismissed.push(deepCloneJson(item))
      }
    }
  }

  const fmt = SUPPORTED_PROMPT_FORMATS.has(data.prompt_format) ? data.prompt_format : 'sdxl'
  return {
    schema_version: WORKSPACE_SCHEMA_VERSION,
    workspace_id: workspaceId,
    title: cleanText(data.title, 200),
    queries,
    selected,
    dismissed,
    prompt_format: fmt,
    updated_at: cleanText(data.updated_at, 100) || now,
  }
}

export function cloneWorkspace(ws) {
  return normalizeWorkspace(deepCloneJson(ws))
}

export function migrateLegacyStagedTags(raw) {
  let list = raw
  if (typeof list === 'string') {
    list = JSON.parse(list)
  }
  if (!Array.isArray(list)) return newWorkspace()
  const ws = newWorkspace()
  const now = utcNowIso()
  const seen = new Set()
  for (const item of list.slice(0, MAX_SELECTED_TAGS)) {
    const tag = cleanText(typeof item === 'string' ? item : item?.tag, 300)
    if (!tag || seen.has(tag)) continue
    seen.add(tag)
    ws.selected.push({
      tag,
      cn_name: cleanText(item?.cn_name, 1000),
      weight: cleanWeight(item?.weight ?? 1.0),
      origin: 'legacy_migration',
      source: '',
      added_at: now,
    })
  }
  return ws
}

export function emptyHistory() {
  return { schema_version: HISTORY_SCHEMA_VERSION, items: [] }
}

function stableStringify(value) {
  if (value === null || typeof value !== 'object') return JSON.stringify(value)
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`
  const keys = Object.keys(value).sort()
  return `{${keys.map((k) => `${JSON.stringify(k)}:${stableStringify(value[k])}`).join(',')}}`
}

function historySignature(query, settings) {
  const normalizedQuery = query.trim().split(/\s+/).join(' ').toLowerCase()
  return stableStringify([normalizedQuery, settings || {}])
}

function historyWorkspaceSnapshot(workspace, query, settings, searchedAt) {
  const snapshot = cloneWorkspace(workspace)
  snapshot.queries = [{ query, searched_at: searchedAt, settings: { ...(settings || {}) } }]
  snapshot.updated_at = searchedAt
  return snapshot
}

export function normalizeHistory(raw) {
  if (!raw) return emptyHistory()
  let data = raw
  if (typeof data === 'string') data = JSON.parse(data)
  if (!data || typeof data !== 'object') throw new Error('history must be an object')
  if (
    data.schema_version !== HISTORY_SCHEMA_VERSION &&
    data.schema_version !== LEGACY_HISTORY_SCHEMA_VERSION
  ) {
    throw new Error('unsupported history schema_version')
  }
  if (!Array.isArray(data.items)) throw new Error('history items must be an array')

  const items = []
  const seen = new Set()
  for (const entry of data.items) {
    if (items.length >= MAX_HISTORY_ITEMS) break
    if (!entry || typeof entry !== 'object') continue
    const query = cleanText(entry.query, 4000)
    const settings = entry.settings && typeof entry.settings === 'object' ? entry.settings : null
    if (!query || !settings) continue
    const searchedAt = cleanText(entry.searched_at, 100) || utcNowIso()
    let ws
    try {
      ws = normalizeWorkspace(entry.workspace)
    } catch {
      continue
    }
    const snapshot = historyWorkspaceSnapshot(ws, query, settings, searchedAt)
    const sig = historySignature(query, settings)
    if (seen.has(sig)) continue
    seen.add(sig)
    items.push({
      history_id: cleanText(entry.history_id, 100) || `hist_${randomHex(32)}`,
      query,
      searched_at: searchedAt,
      settings: { ...settings },
      workspace_id: snapshot.workspace_id,
      workspace: snapshot,
    })
  }
  return { schema_version: HISTORY_SCHEMA_VERSION, items }
}

export function addHistoryEntry(history, query, settings, workspace, searchedAt = utcNowIso()) {
  const normalized = normalizeHistory(history)
  const cleanQ = cleanText(query, 4000)
  if (!cleanQ) return normalized
  const safeSettings = settings && typeof settings === 'object' ? { ...settings } : {}
  const snapshot = historyWorkspaceSnapshot(workspace, cleanQ, safeSettings, searchedAt)
  const sig = historySignature(cleanQ, safeSettings)
  const remaining = normalized.items.filter(
    (item) => historySignature(item.query, item.settings) !== sig
  )
  const entry = {
    history_id: `hist_${randomHex(32)}`,
    query: cleanQ,
    searched_at: searchedAt,
    settings: safeSettings,
    workspace_id: snapshot.workspace_id,
    workspace: snapshot,
  }
  return {
    schema_version: HISTORY_SCHEMA_VERSION,
    items: [entry, ...remaining.slice(0, MAX_HISTORY_ITEMS - 1)],
  }
}

export function mergeHistory(current, incoming) {
  const curItems = normalizeHistory(current).items
  const incItems = normalizeHistory(incoming).items
  const combined = [...incItems, ...curItems].sort((a, b) =>
    String(b.searched_at || '').localeCompare(String(a.searched_at || ''))
  )
  const items = []
  const seen = new Set()
  for (const item of combined) {
    const sig = historySignature(item.query, item.settings)
    if (seen.has(sig)) continue
    seen.add(sig)
    items.push(item)
    if (items.length >= MAX_HISTORY_ITEMS) break
  }
  return { schema_version: HISTORY_SCHEMA_VERSION, items }
}

export function emptyFavorites() {
  return { schema_version: FAVORITES_SCHEMA_VERSION, items: [] }
}

export function normalizeFavorite(raw) {
  if (!raw || typeof raw !== 'object') throw new Error('favorite must be an object')
  const name = cleanText(raw.name, 200)
  if (!name) throw new Error('favorite name is required')
  const ws = newWorkspace(raw.prompt_format || 'sdxl')
  ws.selected = Array.isArray(raw.selected) ? raw.selected : []
  const normWs = normalizeWorkspace(ws)
  const createdAt = cleanText(raw.created_at, 100) || utcNowIso()
  return {
    favorite_id: cleanText(raw.favorite_id, 100) || `fav_${randomHex(32)}`,
    name,
    selected: normWs.selected,
    prompt_format: normWs.prompt_format,
    source_query: cleanText(raw.source_query, 4000),
    notes: cleanText(raw.notes, 2000),
    created_at: createdAt,
    updated_at: cleanText(raw.updated_at, 100) || createdAt,
  }
}

export function normalizeFavorites(raw) {
  if (!raw) return emptyFavorites()
  let data = raw
  if (typeof data === 'string') data = JSON.parse(data)
  if (!data || typeof data !== 'object') throw new Error('favorites must be an object')
  if (data.schema_version !== FAVORITES_SCHEMA_VERSION) {
    throw new Error('unsupported favorites schema_version')
  }
  if (!Array.isArray(data.items)) throw new Error('favorites items must be an array')
  const items = []
  const seen = new Set()
  for (const item of data.items.slice(0, MAX_FAVORITES)) {
    try {
      const fav = normalizeFavorite(item)
      if (seen.has(fav.favorite_id)) continue
      seen.add(fav.favorite_id)
      items.push(fav)
    } catch {
      // skip invalid
    }
  }
  return { schema_version: FAVORITES_SCHEMA_VERSION, items }
}

export function createFavorite(name, workspace, { notes = '', sourceQuery = '' } = {}) {
  const normWs = cloneWorkspace(workspace)
  const now = utcNowIso()
  const inferredQuery =
    cleanText(sourceQuery, 4000) ||
    (normWs.queries.length ? normWs.queries[normWs.queries.length - 1].query : '')
  return normalizeFavorite({
    favorite_id: `fav_${randomHex(32)}`,
    name,
    selected: normWs.selected,
    prompt_format: normWs.prompt_format,
    source_query: inferredQuery,
    notes,
    created_at: now,
    updated_at: now,
  })
}

export function restoreFavoriteToWorkspace(favorite) {
  const fav = normalizeFavorite(favorite)
  const ws = newWorkspace(fav.prompt_format)
  const now = utcNowIso()
  ws.title = fav.name
  ws.selected = fav.selected.map((item) => ({
    ...item,
    origin: ARTIST_SELECTION_ORIGINS.has(item.origin) ? item.origin : 'favorite_restore',
    source: fav.name,
    added_at: now,
  }))
  if (fav.source_query) {
    ws.queries = [{ query: fav.source_query, searched_at: now, settings: {} }]
  }
  ws.updated_at = now
  return normalizeWorkspace(ws)
}

export function mergeFavoriteIntoWorkspace(workspace, favorite) {
  const ws = cloneWorkspace(workspace)
  const fav = normalizeFavorite(favorite)
  const existing = new Set(ws.selected.map((i) => i.tag))
  const now = utcNowIso()
  let added = 0
  for (const item of fav.selected) {
    if (existing.has(item.tag)) continue
    existing.add(item.tag)
    ws.selected.push({
      ...item,
      origin: ARTIST_SELECTION_ORIGINS.has(item.origin) ? item.origin : 'favorite_restore',
      source: fav.name,
      added_at: now,
    })
    added += 1
  }
  ws.updated_at = now
  return { workspace: normalizeWorkspace(ws), added }
}

export function mergeWorkspaces(current, incoming, origin = 'backup_import', source = 'JSON backup') {
  const ws = cloneWorkspace(current)
  const inc = cloneWorkspace(incoming)
  const existing = new Set(ws.selected.map((i) => i.tag))
  const now = utcNowIso()
  for (const item of inc.selected) {
    if (existing.has(item.tag)) continue
    existing.add(item.tag)
    ws.selected.push({
      ...item,
      origin: ARTIST_SELECTION_ORIGINS.has(item.origin) ? item.origin : origin,
      source,
      added_at: now,
    })
  }
  ws.queries = [...ws.queries, ...inc.queries].slice(-MAX_QUERIES)
  ws.updated_at = now
  return normalizeWorkspace(ws)
}

export function mergeFavorites(current, incoming) {
  const curItems = normalizeFavorites(current).items
  const incItems = normalizeFavorites(incoming).items
  const ids = new Set(curItems.map((i) => i.favorite_id))
  const merged = [...curItems, ...incItems.filter((i) => !ids.has(i.favorite_id))]
  merged.sort((a, b) => String(b.updated_at || '').localeCompare(String(a.updated_at || '')))
  return { schema_version: FAVORITES_SCHEMA_VERSION, items: merged.slice(0, MAX_FAVORITES) }
}

export function buildBackup({ config, workspace, history, favorites }) {
  return {
    schema_version: BACKUP_SCHEMA_VERSION,
    exported_at: utcNowIso(),
    config: config && typeof config === 'object' ? { ...config } : {},
    workspace: cloneWorkspace(workspace),
    history: normalizeHistory(history),
    favorites: normalizeFavorites(favorites),
  }
}

export function normalizeBackup(raw) {
  let data = raw
  if (typeof data === 'string') data = JSON.parse(data)
  if (!data || typeof data !== 'object') throw new Error('备份文件必须是 JSON 对象')
  if (data.schema_version !== BACKUP_SCHEMA_VERSION) {
    throw new Error('不支持的备份版本（schema_version）')
  }
  return {
    schema_version: BACKUP_SCHEMA_VERSION,
    exported_at: cleanText(data.exported_at, 100),
    config: data.config && typeof data.config === 'object' && !Array.isArray(data.config)
      ? { ...data.config }
      : {},
    workspace: normalizeWorkspace(data.workspace),
    history: normalizeHistory(data.history),
    favorites: normalizeFavorites(data.favorites),
  }
}

export function sanitizeRestoredConfig(cfg, presets = {}) {
  const safe = { ...DEFAULT_CONFIG }
  if (!cfg || typeof cfg !== 'object') return safe

  const numRules = {
    top_k: [1, 200, true],
    limit: [10, 500, true],
    popularity_weight: [0.0, 1.0, false],
    max_per_group: [1, 10, true],
  }
  for (const [key, [min, max, isInt]] of Object.entries(numRules)) {
    if (!(key in cfg)) continue
    const num = Number(cfg[key])
    if (Number.isFinite(num) && num >= min && num <= max) {
      safe[key] = isInt ? Math.round(num) : num
    }
  }
  for (const key of ['show_nsfw', 'use_segmentation', 'sw_semantic', 'sw_layer', 'sw_source']) {
    if (typeof cfg[key] === 'boolean') safe[key] = cfg[key]
  }
  for (const key of ['selected_layers', 'selected_cats']) {
    if (cfg[key] && typeof cfg[key] === 'object' && !Array.isArray(cfg[key])) {
      const merged = { ...safe[key] }
      for (const [k, v] of Object.entries(cfg[key])) {
        if (typeof v === 'boolean') merged[k] = v
      }
      safe[key] = merged
    }
  }
  if (SUPPORTED_PROMPT_FORMATS.has(cfg.prompt_format)) safe.prompt_format = cfg.prompt_format
  if (typeof cfg.search_mode === 'string' && (cfg.search_mode === '自定义' || cfg.search_mode in presets)) {
    safe.search_mode = cfg.search_mode
  }
  if (safe.search_mode === '精确查词' && safe.top_k === 20 && presets['精确查词']) {
    safe.top_k = presets['精确查词'].top_k
  }
  if (['off', 'expand', 'diverse'].includes(cfg.group_mode)) safe.group_mode = cfg.group_mode
  if ([0, 5, 7, 10, 15, 20, 25, 50].includes(cfg.rows_per_page)) safe.rows_per_page = cfg.rows_per_page
  if (typeof cfg.search_query === 'string') safe.search_query = cfg.search_query.slice(0, 4000)
  if (typeof cfg.dismissed_announcement_version === 'string') {
    safe.dismissed_announcement_version = cfg.dismissed_announcement_version.slice(0, 100)
  }
  return safe
}

// ── Prompt 格式化（与 webui/helpers.py 逐字符等价）────────────────────────────

export function formatTagWithWeight(tag, weight = 1.0, fmt = 'sdxl') {
  let escaped = String(tag || '').replace(/\(/g, '\\(').replace(/\)/g, '\\)')
  if (fmt === 'anima') {
    escaped = escaped.replace(/_/g, ' ')
  }
  const w = cleanWeight(weight)
  if (w === 1.0) return escaped
  if (fmt === 'nai') return `${w.toFixed(1)}::${escaped}::`
  return `(${escaped}:${w.toFixed(1)})`
}

export function isArtistOrigin(origin) {
  return ARTIST_SELECTION_ORIGINS.has(origin)
}

export function formatPromptEntries(selectedItems, fmt = 'sdxl', knownArtists = new Set()) {
  return selectedItems
    .map((item) => {
      const isArtist = isArtistOrigin(item.origin) || knownArtists.has(item.tag)
      const name = fmt === 'anima' && isArtist && !item.tag.startsWith('@')
        ? `@${item.tag}`
        : item.tag
      return formatTagWithWeight(name, item.weight, fmt)
    })
    .join(', ')
}

export function cnShortName(cnName = '') {
  return String(cnName || '').split(',')[0].trim()
}

export function formatSelectedTagLabel(tag, cnName = '') {
  const short = cnShortName(cnName)
  return short ? `${tag} | ${short}` : tag
}

export function formatHistoryTime(isoStr) {
  if (!isoStr) return '--'
  const d = new Date(isoStr)
  if (Number.isNaN(d.getTime())) return String(isoStr)
  const pad = (n) => String(n).padStart(2, '0')
  // 按 UTC+8 北京时间展示，与原版一致
  const bj = new Date(d.getTime() + 8 * 3600 * 1000)
  return `${String(bj.getUTCFullYear()).slice(-2)}-${pad(bj.getUTCMonth() + 1)}-${pad(bj.getUTCDate())} ${pad(bj.getUTCHours())}:${pad(bj.getUTCMinutes())}:${pad(bj.getUTCSeconds())}`
}

export function formatHistorySettings(settings, presets = {}) {
  const s = settings && typeof settings === 'object' ? settings : {}
  const mode = s.search_mode
  const preset = mode ? presets[mode] : null
  if (preset && Object.entries(preset).every(([k, v]) => s[k] === v)) {
    return `预设：${mode}`
  }
  const seg = s.use_segmentation === true ? '开启' : s.use_segmentation === false ? '关闭' : '--'
  return `Top K：${s.top_k ?? '--'} · 上限：${s.limit ?? '--'} · 分词：${seg}`
}

export function selectedTagReason(origin, source) {
  const s = String(source || '').trim()
  if (origin === 'semantic_search') return s ? `来自搜索：${s}` : '来自语义搜索'
  if (origin === 'related_recommendation') return s ? `来自关联推荐：${s}` : '来自关联推荐'
  if (origin === 'tag_group') return s ? `来自标签组：${s}` : '来自标签组'
  if (origin === 'artist_search' || origin === 'artist_recommendation') {
    return s ? `根据已选 ${s} 推荐` : '根据当前已选视觉标签推荐'
  }
  if (origin === 'prompt_import' || origin === 'prompt_import_artist') return '来自导入 Prompt'
  if (origin === 'favorite_restore') return s ? `来自收藏：${s}` : '来自收藏恢复'
  if (origin === 'backup_import') return '来自 JSON 备份'
  return s ? `来源：${s}` : '已选标签'
}

export function computeConceptCoverage(segments, results, selectedTags, minScore = 0.45) {
  const ordered = []
  const seenSeg = new Set()
  for (const raw of segments || []) {
    const seg = String(raw || '').trim()
    if (!seg || seenSeg.has(seg)) continue
    seenSeg.add(seg)
    ordered.push(seg)
  }
  const selected = new Set(selectedTags || [])
  return ordered.map((segment) => {
    const candidates = []
    const seen = new Set()
    for (const row of results || []) {
      if (String(row.source || '') !== segment) continue
      const score = Number(row.final_score || 0)
      if (!Number.isFinite(score) || score < minScore) continue
      const tag = String(row.tag || '').trim()
      if (!tag || seen.has(tag)) continue
      seen.add(tag)
      candidates.push(tag)
    }
    const selectedCandidates = candidates.filter((t) => selected.has(t))
    let status = 'uncovered'
    if (selectedCandidates.length > 0) status = 'covered'
    else if (candidates.length > 0) status = 'candidate_unselected'
    return { segment, status, candidates, selectedCandidates }
  })
}

export function pendingReasonLabel(reason) {
  const map = {
    not_found: '词库中未找到',
    ambiguous_compact: '存在多个候选，需手动选择',
    alias_target_missing: '官方 Alias 目标不在当前词库（频数 < 100）',
    nsfw_blocked: 'NSFW 标签在当前保护模式下已跳过',
    artist_not_found: '画师共现库中未找到',
  }
  return map[reason] || reason || '待确认'
}

export function danbooruWikiUrl(tag) {
  return `https://danbooru.donmai.us/wiki_pages/${encodeURIComponent(tag)}`
}

export function loadFromStorageSafe(key) {
  try {
    return window.localStorage.getItem(key)
  } catch {
    return null
  }
}

export function saveToStorageSafe(key, obj) {
  try {
    window.localStorage.setItem(key, JSON.stringify(obj))
    return true
  } catch {
    return false
  }
}

export function removeFromStorageSafe(key) {
  try {
    window.localStorage.removeItem(key)
  } catch {
    // ignore
  }
}
