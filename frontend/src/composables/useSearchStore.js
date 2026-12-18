import { computed, reactive, ref } from 'vue'
import {
  apiFeedback,
  apiImportPrompt,
  apiRecommendations,
  apiSearch,
  apiTelemetry,
  apiWorkspaceMetadata,
  fetchBootstrap,
  fetchStatus,
  notifyPresenceLeave,
} from '../lib/api.js'
import { applyThemeMode, injectThemePalette, resolveInitialThemeMode } from '../lib/theme.js'
import {
  ARTIST_SELECTION_ORIGINS,
  CONFIG_STORAGE_KEY,
  CONFIG_VERSION,
  DEFAULT_CATEGORIES,
  DEFAULT_CONFIG,
  DEFAULT_LAYERS,
  FAVORITES_STORAGE_KEY,
  HISTORY_STORAGE_KEY,
  LEGACY_STAGED_STORAGE_KEY,
  WORKSPACE_STORAGE_KEY,
  addHistoryEntry,
  buildBackup,
  cleanWeight,
  cloneWorkspace,
  computeConceptCoverage,
  createFavorite,
  emptyFavorites,
  emptyHistory,
  formatPromptEntries,
  loadFromStorageSafe,
  mergeFavoriteIntoWorkspace,
  mergeFavorites,
  mergeHistory,
  mergeWorkspaces,
  migrateLegacyStagedTags,
  newWorkspace,
  normalizeBackup,
  normalizeFavorites,
  normalizeHistory,
  normalizeWorkspace,
  removeFromStorageSafe,
  restoreFavoriteToWorkspace,
  sanitizeRestoredConfig,
  saveToStorageSafe,
  utcNowIso,
} from '../lib/workspace.js'

const MAX_UNDO_STACK = 40

export function createSearchStore() {
  const bootstrapped = ref(false)
  const bootstrapError = ref('')
  const platform = ref('local')
  const nsfwAllowed = ref(true)
  const appVersion = ref('dev')
  const announcementVersion = ref('')
  const uiText = ref({})
  const presets = ref({
    精确查词: { top_k: 10, limit: 10, use_segmentation: false },
    概念扩展: { top_k: 100, limit: 80, use_segmentation: true },
    描述查词: { top_k: 20, limit: 20, use_segmentation: false },
    完整场景: { top_k: 5, limit: 80, use_segmentation: true },
  })
  const constants = ref({
    sponsor_image_url: 'https://akizukipic.oss-cn-beijing.aliyuncs.com/img/202501120027592.png',
    sponsor_toolchain_url: 'http://intro.sakizuki.site/index.html',
    sponsor_notice_text: '喜欢的话，可以请作者喝杯咖啡',
    sponsor_title: '谢谢你愿意支持',
    artist_rec_limit: 64,
    artist_rec_page_size: 8,
    related_rec_page_size: 10,
    group_render_tag_limit: 80,
  })

  const status = reactive({
    ready: false,
    busy: false,
    startup_status: '正在连接服务…',
    online_sessions: 0,
    total_searches: 0,
    total_visits: 0,
    load: { active: 0, waiting: 0, capacity: 1 },
  })

  const themeMode = ref('light')
  const config = reactive({ ...DEFAULT_CONFIG })
  const workspace = ref(newWorkspace('sdxl'))
  const history = ref(emptyHistory())
  const favorites = ref(emptyFavorites())

  const undoStack = ref([])
  const redoStack = ref([])

  // 检索态
  const query = ref('')
  const searching = ref(false)
  const searchError = ref('')
  const lastSearchQuery = ref('')
  const lastSearchTimeMs = ref(0)
  const lastSearchTs = ref(0)
  const sessionSelectionReported = ref(false)
  const sessionCopyReported = ref(false)

  const results = ref([])
  const keywords = ref([])
  const segments = ref([])
  const activeSourceFilter = ref('')

  // 推荐态
  const recLoading = ref(false)
  const relatedList = ref([])
  const groupList = ref([])
  const artistList = ref([])
  const recSeedTags = ref([])
  const relatedDirty = ref(false)
  const groupDirty = ref(false)
  const searchGeneration = ref(0)

  // 标签附加元数据缓存（wiki / cn_name）
  const tagMetaCache = reactive({})

  // Toast 队列
  const toasts = ref([])
  let toastSeq = 0
  function notify(message, type = 'info', duration = 2600) {
    const id = ++toastSeq
    toasts.value.push({ id, message, type })
    if (duration > 0) {
      window.setTimeout(() => {
        toasts.value = toasts.value.filter((t) => t.id !== id)
      }, duration)
    }
  }

  // ── 持久化 ───────────────────────────────────────────────────────────────

  function persistConfig() {
    saveToStorageSafe(CONFIG_STORAGE_KEY, {
      ...config,
      version: CONFIG_VERSION,
      search_query: query.value,
      prompt_format: workspace.value.prompt_format,
    })
  }

  function persistWorkspace() {
    saveToStorageSafe(WORKSPACE_STORAGE_KEY, workspace.value)
  }

  function persistHistory() {
    saveToStorageSafe(HISTORY_STORAGE_KEY, history.value)
  }

  function persistFavorites() {
    saveToStorageSafe(FAVORITES_STORAGE_KEY, favorites.value)
  }

  function restoreFromBrowserStorage() {
    // 1. Config
    const rawCfg = loadFromStorageSafe(CONFIG_STORAGE_KEY)
    if (rawCfg) {
      try {
        const parsed = JSON.parse(rawCfg)
        const safe = sanitizeRestoredConfig(parsed, presets.value)
        Object.assign(config, safe)
        if (!nsfwAllowed.value) config.show_nsfw = false
        if (safe.search_query) query.value = safe.search_query
      } catch {
        // ignore corrupted config
      }
    }

    // 2. Workspace (or migrate legacy staged tags)
    const rawWs = loadFromStorageSafe(WORKSPACE_STORAGE_KEY)
    if (rawWs) {
      try {
        workspace.value = normalizeWorkspace(rawWs)
      } catch {
        workspace.value = newWorkspace(config.prompt_format)
      }
    } else {
      const legacy = loadFromStorageSafe(LEGACY_STAGED_STORAGE_KEY)
      if (legacy) {
        try {
          workspace.value = migrateLegacyStagedTags(legacy)
          persistWorkspace()
        } catch {
          workspace.value = newWorkspace(config.prompt_format)
        }
      } else {
        workspace.value = newWorkspace(config.prompt_format)
      }
    }
    config.prompt_format = workspace.value.prompt_format

    // 3. History
    const rawHist = loadFromStorageSafe(HISTORY_STORAGE_KEY)
    if (rawHist) {
      try {
        history.value = normalizeHistory(rawHist)
      } catch {
        history.value = emptyHistory()
      }
    }

    // 4. Favorites
    const rawFav = loadFromStorageSafe(FAVORITES_STORAGE_KEY)
    if (rawFav) {
      try {
        favorites.value = normalizeFavorites(rawFav)
      } catch {
        favorites.value = emptyFavorites()
      }
    }
  }

  // ── 派生状态 ─────────────────────────────────────────────────────────────

  const selectedMap = computed(() => {
    const map = new Map()
    for (const item of workspace.value.selected) {
      map.set(item.tag, item)
    }
    return map
  })

  const selectedTagSet = computed(() => new Set(workspace.value.selected.map((i) => i.tag)))

  const knownArtistSet = computed(() => {
    const set = new Set()
    for (const item of workspace.value.selected) {
      if (ARTIST_SELECTION_ORIGINS.has(item.origin)) set.add(item.tag)
    }
    for (const row of results.value) {
      if (row.category === 'Artist' || row.layer === 'artist') set.add(row.tag)
    }
    for (const art of artistList.value) {
      set.add(art.artist)
    }
    return set
  })

  const pendingItems = computed(() =>
    (workspace.value.dismissed || []).filter(
      (item) => item && typeof item === 'object' && item.kind === 'prompt_import_pending'
    )
  )

  const formattedSelectedPrompt = computed(() =>
    formatPromptEntries(workspace.value.selected, workspace.value.prompt_format, knownArtistSet.value)
  )

  const conceptCoverage = computed(() => {
    const terms = keywords.value.length ? keywords.value : segments.value
    return computeConceptCoverage(terms, results.value, Array.from(selectedTagSet.value))
  })

  const filteredResults = computed(() => {
    const effectiveNsfw = nsfwAllowed.value && config.show_nsfw
    const base = activeSourceFilter.value
      ? results.value.filter((r) => r.source === activeSourceFilter.value)
      : results.value
    return base.map((r) => ({
      ...r,
      _nsfw_blocked: r.nsfw === '1' && !effectiveNsfw,
    }))
  })

  const showAnnouncement = computed(() => {
    const help = uiText.value?.help
    if (!help || (!help.update_title && !help.update_summary)) return false
    if (!announcementVersion.value) return false
    return config.dismissed_announcement_version !== announcementVersion.value
  })

  // ── 撤销 / 恢复 ──────────────────────────────────────────────────────────

  function pushUndo() {
    undoStack.value.push(cloneWorkspace(workspace.value))
    if (undoStack.value.length > MAX_UNDO_STACK) undoStack.value.shift()
    redoStack.value = []
  }

  function undo() {
    if (!undoStack.value.length) return
    redoStack.value.push(cloneWorkspace(workspace.value))
    workspace.value = undoStack.value.pop()
    config.prompt_format = workspace.value.prompt_format
    persistWorkspace()
    persistConfig()
    scheduleRecommendations()
  }

  function redo() {
    if (!redoStack.value.length) return
    undoStack.value.push(cloneWorkspace(workspace.value))
    workspace.value = redoStack.value.pop()
    config.prompt_format = workspace.value.prompt_format
    persistWorkspace()
    persistConfig()
    scheduleRecommendations()
  }

  // ── 工作区操作 ───────────────────────────────────────────────────────────

  function recordFirstSelectionTelemetry() {
    if (lastSearchTs.value > 0 && !sessionSelectionReported.value) {
      sessionSelectionReported.value = true
      apiTelemetry('ui_search_with_selection_session')
      apiTelemetry('search_to_first_selection', performance.now() - lastSearchTs.value)
    }
  }

  function toggleTag(
    tag,
    { cn_name = '', origin = 'semantic_search', source = '', wiki = '', refreshScopes = null } = {}
  ) {
    const clean = String(tag || '').trim()
    if (!clean) return
    pushUndo()
    const idx = workspace.value.selected.findIndex((i) => i.tag === clean)
    const added = idx < 0
    if (!added) {
      workspace.value.selected.splice(idx, 1)
    } else {
      workspace.value.selected.push({
        tag: clean,
        cn_name: cn_name || tagMetaCache[clean]?.cn_name || '',
        weight: 1.0,
        origin,
        source,
        added_at: utcNowIso(),
      })
      if (wiki || cn_name) {
        tagMetaCache[clean] = {
          cn_name: cn_name || tagMetaCache[clean]?.cn_name || '',
          wiki: wiki || tagMetaCache[clean]?.wiki || '',
        }
      }
      recordFirstSelectionTelemetry()
    }
    workspace.value.updated_at = utcNowIso()
    persistWorkspace()

    // 遵循原版推荐稳定性策略：
    // - 勾选「关联推荐」时不自动刷新关联推荐，仅更新擅长画师并标记待手动刷新
    // - 勾选「同类标签」时不打乱当前标签组列表，仅刷新关联+画师并标记组待刷新
    // - 勾选「推荐画师」不触发推荐列表重排
    let targetScopes = refreshScopes
    if (targetScopes === null) {
      if (origin === 'related_recommendation') {
        targetScopes = ['artist']
        if (workspace.value.selected.length) {
          relatedDirty.value = true
          groupDirty.value = true
        }
      } else if (origin === 'tag_group') {
        targetScopes = ['related', 'artist']
        if (workspace.value.selected.length) {
          groupDirty.value = true
        }
      } else if (origin === 'artist_recommendation' || origin === 'artist_search') {
        targetScopes = []
      } else {
        targetScopes = ['related', 'group', 'artist']
      }
    }

    if (!workspace.value.selected.length) {
      relatedList.value = []
      groupList.value = []
      artistList.value = []
      recSeedTags.value = []
      relatedDirty.value = false
      groupDirty.value = false
      return
    }
    if (targetScopes.length) {
      scheduleRecommendations({ scopes: targetScopes })
    }
  }

  function removeTag(tag) {
    const idx = workspace.value.selected.findIndex((i) => i.tag === tag)
    if (idx < 0) return
    pushUndo()
    workspace.value.selected.splice(idx, 1)
    workspace.value.updated_at = utcNowIso()
    persistWorkspace()
    scheduleRecommendations()
  }

  function adjustWeight(tag, delta) {
    const item = workspace.value.selected.find((i) => i.tag === tag)
    if (!item) return
    const next = cleanWeight(item.weight + delta)
    if (next === item.weight) return
    pushUndo()
    const target = workspace.value.selected.find((i) => i.tag === tag)
    if (target) {
      target.weight = next
      workspace.value.updated_at = utcNowIso()
      persistWorkspace()
    }
  }

  function setPromptFormat(fmt) {
    if (!['sdxl', 'nai', 'anima'].includes(fmt)) return
    if (workspace.value.prompt_format === fmt) return
    pushUndo()
    workspace.value.prompt_format = fmt
    workspace.value.updated_at = utcNowIso()
    config.prompt_format = fmt
    persistWorkspace()
    persistConfig()
  }

  function clearSelected() {
    if (!workspace.value.selected.length && !pendingItems.value.length) return
    pushUndo()
    workspace.value.selected = []
    workspace.value.dismissed = (workspace.value.dismissed || []).filter(
      (i) => !(i && typeof i === 'object' && i.kind === 'prompt_import_pending')
    )
    workspace.value.updated_at = utcNowIso()
    persistWorkspace()
    relatedList.value = []
    groupList.value = []
    artistList.value = []
    recSeedTags.value = []
    relatedDirty.value = false
    groupDirty.value = false
    notify('已清空当前工作区标签', 'info')
  }

  function dismissPending(pendingItem) {
    pushUndo()
    workspace.value.dismissed = (workspace.value.dismissed || []).filter((item) => item !== pendingItem)
    workspace.value.updated_at = utcNowIso()
    persistWorkspace()
  }

  function resolvePendingCandidate(pendingItem, candidateTag) {
    pushUndo()
    workspace.value.dismissed = (workspace.value.dismissed || []).filter((item) => item !== pendingItem)
    if (!selectedTagSet.value.has(candidateTag)) {
      workspace.value.selected.push({
        tag: candidateTag,
        cn_name: tagMetaCache[candidateTag]?.cn_name || '',
        weight: cleanWeight(pendingItem.weight ?? 1.0),
        origin: pendingItem.is_artist ? 'prompt_import_artist' : 'prompt_import',
        source: pendingItem.original || '',
        added_at: utcNowIso(),
      })
    }
    workspace.value.updated_at = utcNowIso()
    persistWorkspace()
    hydrateMissingMetadata([candidateTag])
    scheduleRecommendations()
  }

  // ── 剪贴板复制 ───────────────────────────────────────────────────────────

  async function copyText(text, telemetryEvent = null, successMsg = '已复制到剪贴板') {
    if (!text) {
      notify('当前没有可复制的内容', 'warning')
      return false
    }
    try {
      await navigator.clipboard.writeText(text)
    } catch {
      const ta = document.createElement('textarea')
      ta.value = text
      ta.style.position = 'fixed'
      ta.style.opacity = '0'
      document.body.appendChild(ta)
      ta.select()
      document.execCommand('copy')
      document.body.removeChild(ta)
    }
    notify(successMsg, 'success')
    if (telemetryEvent) {
      apiTelemetry(telemetryEvent).then((res) => {
        if (res && typeof res.total_searches === 'number') {
          status.total_searches = res.total_searches
          status.total_visits = res.total_visits
        }
      })
      if (lastSearchTs.value > 0 && !sessionCopyReported.value) {
        sessionCopyReported.value = true
        apiTelemetry('search_to_first_copy', performance.now() - lastSearchTs.value)
      }
    }
    return true
  }

  function copySelected() {
    const count = workspace.value.selected.length
    return copyText(
      formattedSelectedPrompt.value,
      'ui_copy_selected',
      `已复制 ${count} 个已选标签 (${workspace.value.prompt_format.toUpperCase()})`
    )
  }

  function copyAllResults() {
    const effectiveNsfw = nsfwAllowed.value && config.show_nsfw
    const visible = filteredResults.value.filter((r) => !(r.nsfw === '1' && !effectiveNsfw))
    const entries = visible.map((r) => ({
      tag: r.tag,
      weight: 1.0,
      origin: r.category === 'Artist' || r.layer === 'artist' ? 'artist_search' : 'semantic_search',
    }))
    const text = formatPromptEntries(entries, workspace.value.prompt_format, knownArtistSet.value)
    return copyText(text, 'ui_copy_all', `已复制当前列表全部 ${entries.length} 个标签`)
  }

  // ── 搜索与推荐 ───────────────────────────────────────────────────────────

  function currentSearchSettings() {
    return {
      top_k: config.top_k,
      limit: config.limit,
      popularity_weight: config.popularity_weight,
      show_nsfw: Boolean(nsfwAllowed.value && config.show_nsfw),
      use_segmentation: config.use_segmentation,
      search_mode: config.search_mode,
      target_layers: DEFAULT_LAYERS.filter((l) => config.selected_layers[l]),
      target_categories: DEFAULT_CATEGORIES.filter((c) => config.selected_cats[c]),
      group_mode: config.group_mode,
      max_per_group: config.max_per_group,
    }
  }

  function applySearchModePreset(mode) {
    config.search_mode = mode
    const preset = presets.value[mode]
    if (preset) {
      config.top_k = preset.top_k
      config.limit = preset.limit
      config.use_segmentation = preset.use_segmentation
    }
    persistConfig()
  }

  function markCustomMode() {
    if (config.search_mode !== '自定义') {
      const preset = presets.value[config.search_mode]
      if (
        !preset ||
        config.top_k !== preset.top_k ||
        config.limit !== preset.limit ||
        config.use_segmentation !== preset.use_segmentation
      ) {
        config.search_mode = '自定义'
      }
    }
    persistConfig()
  }

  let searchAbort = null

  async function performSearch(overrideQuery = null) {
    const q = String(overrideQuery !== null ? overrideQuery : query.value).trim()
    if (!q) {
      notify('请输入要搜索的描述或标签', 'warning')
      return
    }
    if (overrideQuery !== null) query.value = q
    if (!status.ready) {
      notify(status.startup_status || '引擎正在初始化，请稍候…', 'info')
      return
    }

    if (searchAbort) searchAbort.abort()
    searchAbort = new AbortController()

    const nowMs = performance.now()
    if (lastSearchTs.value > 0 && nowMs - lastSearchTs.value < 60_000) {
      apiTelemetry('ui_repeat_search_60s')
    }

    searching.value = true
    searchError.value = ''
    activeSourceFilter.value = ''
    const settings = currentSearchSettings()
    persistConfig()

    try {
      const data = await apiSearch({ query: q, ...settings }, searchAbort.signal)
      results.value = data.results || []
      keywords.value = data.keywords || []
      segments.value = data.segments || []
      searchGeneration.value += 1
      lastSearchQuery.value = q
      lastSearchTimeMs.value = data.took_ms || 0
      lastSearchTs.value = performance.now()
      sessionSelectionReported.value = false
      sessionCopyReported.value = false

      if (typeof data.total_searches === 'number') status.total_searches = data.total_searches
      if (typeof data.total_visits === 'number') status.total_visits = data.total_visits

      // 写入元数据缓存
      for (const row of results.value) {
        tagMetaCache[row.tag] = { cn_name: row.cn_name || '', wiki: row.wiki || '' }
      }

      // 记录到工作区查询列表 & 历史记录
      const searchedAt = utcNowIso()
      workspace.value.queries = [
        ...workspace.value.queries,
        { query: q, searched_at: searchedAt, settings },
      ].slice(-100)
      workspace.value.updated_at = searchedAt
      persistWorkspace()

      history.value = addHistoryEntry(history.value, q, settings, workspace.value, searchedAt)
      persistHistory()
    } catch (err) {
      if (err.name === 'AbortError') return
      if (err.status === 503) {
        status.ready = false
        searchError.value = '引擎仍在启动中，请稍候片刻再试。'
      } else {
        searchError.value = err.message || '搜索失败，请稍后重试'
      }
      notify(searchError.value, 'error')
    } finally {
      searching.value = false
    }
  }

  let recTimer = null
  let recAbort = null
  let pendingScopes = new Set()

  function scheduleRecommendations(options = {}) {
    const isBool = typeof options === 'boolean'
    const immediate = isBool ? options : Boolean(options?.immediate)
    const requestedScopes =
      !isBool && Array.isArray(options?.scopes) && options.scopes.length
        ? options.scopes
        : ['related', 'group', 'artist']

    for (const s of requestedScopes) pendingScopes.add(s)

    if (recTimer) window.clearTimeout(recTimer)
    const run = async () => {
      const scopes = Array.from(pendingScopes)
      pendingScopes = new Set()
      const tags = workspace.value.selected.map((i) => i.tag)
      if (!tags.length || !status.ready) {
        relatedList.value = []
        groupList.value = []
        artistList.value = []
        recSeedTags.value = []
        relatedDirty.value = false
        groupDirty.value = false
        return
      }
      if (!scopes.length) return
      if (recAbort) recAbort.abort()
      recAbort = new AbortController()
      recLoading.value = true
      try {
        const data = await apiRecommendations(
          {
            tags,
            artist_tags: Array.from(knownArtistSet.value),
            show_nsfw: Boolean(nsfwAllowed.value && config.show_nsfw),
            scopes,
            related_limit: 50,
            artist_limit: constants.value.artist_rec_limit || 64,
          },
          recAbort.signal
        )
        const returnedScopes = new Set(data.scopes || scopes)
        recSeedTags.value = data.seed_tags || []
        if (returnedScopes.has('related')) {
          relatedList.value = data.related || []
          relatedDirty.value = false
          for (const r of relatedList.value) {
            tagMetaCache[r.tag] = { cn_name: r.cn_name || '', wiki: r.wiki || '' }
          }
        }
        if (returnedScopes.has('group')) {
          groupList.value = data.groups || []
          groupDirty.value = false
          for (const g of groupList.value) {
            for (const t of g.tags || []) {
              tagMetaCache[t.tag] = { cn_name: t.cn_name || '', wiki: t.wiki || '' }
            }
          }
        }
        if (returnedScopes.has('artist')) {
          artistList.value = data.artists || []
        }
      } catch (err) {
        if (err.name === 'AbortError') return
      } finally {
        recLoading.value = false
      }
    }
    if (immediate) run()
    else recTimer = window.setTimeout(run, 160)
  }

  function manualRefreshRecommendations(scopes = ['related', 'group', 'artist']) {
    if (!workspace.value.selected.length) {
      relatedList.value = []
      groupList.value = []
      artistList.value = []
      relatedDirty.value = false
      groupDirty.value = false
      return
    }
    scheduleRecommendations({ scopes, immediate: true })
    notify('已根据当前已选标签刷新推荐', 'info', 1600)
  }

  async function hydrateMissingMetadata(tags) {
    const missing = (tags || []).filter((t) => t && !tagMetaCache[t])
    if (!missing.length || !status.ready) return
    try {
      const data = await apiWorkspaceMetadata(missing.slice(0, 500))
      for (const [k, v] of Object.entries(data.metadata || {})) {
        tagMetaCache[k] = v
      }
    } catch {
      // ignore
    }
  }

  // ── 历史记录操作 ─────────────────────────────────────────────────────────

  function historyReplaySearch(entry) {
    const s = entry.settings || {}
    if (typeof s.top_k === 'number') config.top_k = s.top_k
    if (typeof s.limit === 'number') config.limit = s.limit
    if (typeof s.popularity_weight === 'number') config.popularity_weight = s.popularity_weight
    if (typeof s.use_segmentation === 'boolean') config.use_segmentation = s.use_segmentation
    if (typeof s.show_nsfw === 'boolean' && nsfwAllowed.value) config.show_nsfw = s.show_nsfw
    if (typeof s.search_mode === 'string') config.search_mode = s.search_mode
    if (Array.isArray(s.target_layers)) {
      for (const l of DEFAULT_LAYERS) config.selected_layers[l] = s.target_layers.includes(l)
    }
    if (Array.isArray(s.target_categories)) {
      for (const c of DEFAULT_CATEGORIES) config.selected_cats[c] = s.target_categories.includes(c)
    }
    if (typeof s.group_mode === 'string') config.group_mode = s.group_mode
    if (typeof s.max_per_group === 'number') config.max_per_group = s.max_per_group
    persistConfig()
    performSearch(entry.query)
  }

  function historyRestoreWorkspace(entry) {
    if (!entry?.workspace) return
    pushUndo()
    workspace.value = cloneWorkspace(entry.workspace)
    config.prompt_format = workspace.value.prompt_format
    persistWorkspace()
    persistConfig()
    hydrateMissingMetadata(workspace.value.selected.map((i) => i.tag))
    scheduleRecommendations(true)
    notify(`已恢复历史工作区（${workspace.value.selected.length} 个标签）`, 'success')
  }

  function historyAppendSearch(entry) {
    performSearch(entry.query)
  }

  function deleteHistoryItem(historyId) {
    history.value = {
      ...history.value,
      items: history.value.items.filter((i) => i.history_id !== historyId),
    }
    persistHistory()
  }

  function clearHistory() {
    history.value = emptyHistory()
    persistHistory()
    notify('已清空搜索历史', 'info')
  }

  // ── 收藏面板操作 ─────────────────────────────────────────────────────────

  function saveCurrentAsFavorite(name, notes = '') {
    if (!workspace.value.selected.length) {
      notify('当前工作区没有已选标签，无法保存收藏', 'warning')
      return false
    }
    const cleanName = String(name || '').trim()
    if (!cleanName) {
      notify('请输入收藏名称', 'warning')
      return false
    }
    const fav = createFavorite(cleanName, workspace.value, {
      notes,
      sourceQuery: lastSearchQuery.value || query.value,
    })
    favorites.value = {
      ...favorites.value,
      items: [fav, ...favorites.value.items].slice(0, 200),
    }
    persistFavorites()
    notify(`已保存收藏「${cleanName}」`, 'success')
    return true
  }

  function updateFavoriteMeta(favoriteId, { name, notes }) {
    const cleanName = String(name || '').trim()
    if (!cleanName) {
      notify('收藏名称不能为空', 'warning')
      return false
    }
    const now = utcNowIso()
    favorites.value = {
      ...favorites.value,
      items: favorites.value.items.map((item) =>
        item.favorite_id === favoriteId
          ? { ...item, name: cleanName, notes: String(notes || '').trim(), updated_at: now }
          : item
      ),
    }
    persistFavorites()
    notify('收藏信息已更新', 'success')
    return true
  }

  function deleteFavorite(favoriteId) {
    favorites.value = {
      ...favorites.value,
      items: favorites.value.items.filter((i) => i.favorite_id !== favoriteId),
    }
    persistFavorites()
    notify('已删除收藏', 'info')
  }

  function restoreFavorite(fav) {
    pushUndo()
    workspace.value = restoreFavoriteToWorkspace(fav)
    config.prompt_format = workspace.value.prompt_format
    persistWorkspace()
    persistConfig()
    hydrateMissingMetadata(workspace.value.selected.map((i) => i.tag))
    scheduleRecommendations(true)
    notify(`已恢复收藏「${fav.name}」（${workspace.value.selected.length} 个标签）`, 'success')
  }

  function mergeFavorite(fav) {
    pushUndo()
    const { workspace: nextWs, added } = mergeFavoriteIntoWorkspace(workspace.value, fav)
    workspace.value = nextWs
    persistWorkspace()
    hydrateMissingMetadata(workspace.value.selected.map((i) => i.tag))
    scheduleRecommendations(true)
    notify(`已合并收藏「${fav.name}」，新增 ${added} 个标签（同名保留原权重）`, 'success')
  }

  function copyFavorite(fav) {
    const text = formatPromptEntries(fav.selected, fav.prompt_format || 'sdxl')
    return copyText(text, 'ui_copy_selected', `已复制收藏「${fav.name}」`)
  }

  // ── Prompt 导入 ──────────────────────────────────────────────────────────

  async function previewPromptImport(text) {
    return apiImportPrompt({
      text,
      show_nsfw: Boolean(nsfwAllowed.value && config.show_nsfw),
    })
  }

  function applyPromptImport(importResult) {
    const existing = new Set(workspace.value.selected.map((i) => i.tag))
    const existingPendingKeys = new Set(
      pendingItems.value.map((p) => `${p.normalized}|${Boolean(p.is_artist)}|${p.reason}|${p.alias_target || ''}`)
    )

    const newSelected = []
    for (const item of importResult.items || []) {
      if (existing.has(item.tag)) continue
      existing.add(item.tag)
      newSelected.push({
        tag: item.tag,
        cn_name: item.cn_name || '',
        weight: cleanWeight(item.weight ?? 1.0),
        origin: item.is_artist ? 'prompt_import_artist' : 'prompt_import',
        source: item.original || '',
        added_at: utcNowIso(),
      })
      if (item.cn_name || item.wiki) {
        tagMetaCache[item.tag] = { cn_name: item.cn_name || '', wiki: item.wiki || '' }
      }
    }

    const newPending = []
    for (const p of importResult.pending || []) {
      const key = `${p.normalized}|${Boolean(p.is_artist)}|${p.reason}|${p.alias_target || ''}`
      if (existingPendingKeys.has(key)) continue
      existingPendingKeys.add(key)
      newPending.push(p)
    }

    if (!newSelected.length && !newPending.length) {
      notify('没有新增可导入的标签（均已存在）', 'info')
      return { added: 0, pending: 0 }
    }

    pushUndo()
    workspace.value.selected.push(...newSelected)
    workspace.value.dismissed = [...(workspace.value.dismissed || []), ...newPending].slice(-2000)
    workspace.value.updated_at = utcNowIso()
    persistWorkspace()
    scheduleRecommendations(true)
    notify(
      `已导入 ${newSelected.length} 个标签${newPending.length ? `，${newPending.length} 项进入待确认` : ''}`,
      'success'
    )
    return { added: newSelected.length, pending: newPending.length }
  }

  // ── 备份 / 迁移 & 清空本地数据 ───────────────────────────────────────────

  function exportBackupJson() {
    const payload = buildBackup({
      config: { ...config, search_query: query.value, prompt_format: workspace.value.prompt_format },
      workspace: workspace.value,
      history: history.value,
      favorites: favorites.value,
    })
    return JSON.stringify(payload, null, 2)
  }

  function parseBackupFile(rawText) {
    return normalizeBackup(rawText)
  }

  function applyBackup(parsedBackup, mode = 'merge') {
    pushUndo()
    if (mode === 'replace') {
      const safeCfg = sanitizeRestoredConfig(parsedBackup.config, presets.value)
      Object.assign(config, safeCfg)
      if (!nsfwAllowed.value) config.show_nsfw = false
      if (safeCfg.search_query) query.value = safeCfg.search_query
      workspace.value = cloneWorkspace(parsedBackup.workspace)
      history.value = normalizeHistory(parsedBackup.history)
      favorites.value = normalizeFavorites(parsedBackup.favorites)
    } else {
      workspace.value = mergeWorkspaces(workspace.value, parsedBackup.workspace)
      history.value = mergeHistory(history.value, parsedBackup.history)
      favorites.value = mergeFavorites(favorites.value, parsedBackup.favorites)
    }
    config.prompt_format = workspace.value.prompt_format
    persistConfig()
    persistWorkspace()
    persistHistory()
    persistFavorites()
    hydrateMissingMetadata(workspace.value.selected.map((i) => i.tag))
    scheduleRecommendations(true)
    notify(mode === 'replace' ? '已用备份替换本地数据' : '已合并备份到本地数据', 'success')
  }

  function clearAllLocalData() {
    removeFromStorageSafe(CONFIG_STORAGE_KEY)
    removeFromStorageSafe(WORKSPACE_STORAGE_KEY)
    removeFromStorageSafe(HISTORY_STORAGE_KEY)
    removeFromStorageSafe(FAVORITES_STORAGE_KEY)
    removeFromStorageSafe(LEGACY_STAGED_STORAGE_KEY)
    Object.assign(config, DEFAULT_CONFIG)
    workspace.value = newWorkspace('sdxl')
    history.value = emptyHistory()
    favorites.value = emptyFavorites()
    undoStack.value = []
    redoStack.value = []
    relatedList.value = []
    groupList.value = []
    artistList.value = []
    notify('已清除全部浏览器本地数据', 'info')
  }

  // ── 反馈与公告 ───────────────────────────────────────────────────────────

  function dismissAnnouncement() {
    config.dismissed_announcement_version = announcementVersion.value
    persistConfig()
  }

  async function submitSearchFeedback(details) {
    await apiFeedback({
      feedback_type: 'search_bad_case',
      query: lastSearchQuery.value || query.value,
      details,
      search_settings: currentSearchSettings(),
    })
    notify('感谢反馈！已记录本次搜索问题', 'success')
  }

  async function submitTranslationFeedback(row, suggested, details) {
    await apiFeedback({
      feedback_type: 'translation_error',
      query: lastSearchQuery.value || query.value,
      details,
      search_settings: currentSearchSettings(),
      tag: row.tag,
      current_cn_name: row.cn_name || '',
      suggested_cn_name: suggested,
      category: row.category || '',
    })
    notify(`感谢纠错！已提交 ${row.tag} 的翻译反馈`, 'success')
  }

  // ── 主题切换 ─────────────────────────────────────────────────────────────

  function toggleTheme() {
    themeMode.value = themeMode.value === 'dark' ? 'light' : 'dark'
    applyThemeMode(themeMode.value)
  }

  // ── 初始化与状态轮询 ─────────────────────────────────────────────────────

  let statusTimer = null
  const clientId =
    typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
      ? `next-${crypto.randomUUID()}`
      : `next-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`

  function onPageHide() {
    notifyPresenceLeave(clientId)
  }

  async function init() {
    try {
      window.addEventListener('pagehide', onPageHide)
      const data = await fetchBootstrap(clientId)
      platform.value = data.platform || 'local'
      nsfwAllowed.value = Boolean(data.nsfw_allowed)
      appVersion.value = data.app_version || 'dev'
      announcementVersion.value = data.announcement_version || ''
      uiText.value = data.ui_text || {}
      if (data.presets) presets.value = data.presets
      if (data.constants) constants.value = { ...constants.value, ...data.constants }
      if (data.status) Object.assign(status, data.status)
      if (data.theme) {
        injectThemePalette(data.theme)
        themeMode.value = resolveInitialThemeMode(data.theme.default || 'light')
        applyThemeMode(themeMode.value)
      }
      restoreFromBrowserStorage()
      bootstrapped.value = true

      // 上报一次访问
      apiTelemetry('ui_visit').then((res) => {
        if (res && typeof res.total_visits === 'number') {
          status.total_visits = res.total_visits
          status.total_searches = res.total_searches
        }
      })

      if (status.ready && workspace.value.selected.length) {
        hydrateMissingMetadata(workspace.value.selected.map((i) => i.tag))
        scheduleRecommendations(true)
      }

      // 状态轮询（未就绪时 2.5s，就绪后 15s 维持在线心跳与服务状态刷新）
      const poll = async () => {
        try {
          const s = await fetchStatus(clientId)
          const becameReady = !status.ready && s.ready
          Object.assign(status, s)
          if (becameReady && workspace.value.selected.length) {
            hydrateMissingMetadata(workspace.value.selected.map((i) => i.tag))
            scheduleRecommendations(true)
          }
        } catch {
          // ignore transient poll errors
        }
        statusTimer = window.setTimeout(poll, status.ready ? 15_000 : 2_500)
      }
      statusTimer = window.setTimeout(poll, status.ready ? 15_000 : 2_500)
    } catch (err) {
      bootstrapError.value = err.message || '初始化失败'
    }
  }

  function destroy() {
    window.removeEventListener('pagehide', onPageHide)
    notifyPresenceLeave(clientId)
    if (statusTimer) window.clearTimeout(statusTimer)
    if (recTimer) window.clearTimeout(recTimer)
    if (searchAbort) searchAbort.abort()
    if (recAbort) recAbort.abort()
  }

  return {
    bootstrapped,
    bootstrapError,
    platform,
    nsfwAllowed,
    appVersion,
    announcementVersion,
    uiText,
    presets,
    constants,
    status,
    themeMode,
    config,
    workspace,
    history,
    favorites,
    undoStack,
    redoStack,
    query,
    searching,
    searchError,
    lastSearchQuery,
    lastSearchTimeMs,
    results,
    keywords,
    segments,
    activeSourceFilter,
    recLoading,
    relatedList,
    groupList,
    artistList,
    recSeedTags,
    relatedDirty,
    groupDirty,
    searchGeneration,
    tagMetaCache,
    toasts,
    selectedMap,
    selectedTagSet,
    knownArtistSet,
    pendingItems,
    formattedSelectedPrompt,
    conceptCoverage,
    filteredResults,
    showAnnouncement,
    notify,
    persistConfig,
    toggleTheme,
    applySearchModePreset,
    markCustomMode,
    performSearch,
    scheduleRecommendations,
    manualRefreshRecommendations,
    toggleTag,
    removeTag,
    adjustWeight,
    setPromptFormat,
    clearSelected,
    dismissPending,
    resolvePendingCandidate,
    undo,
    redo,
    copySelected,
    copyAllResults,
    copyText,
    historyReplaySearch,
    historyRestoreWorkspace,
    historyAppendSearch,
    deleteHistoryItem,
    clearHistory,
    saveCurrentAsFavorite,
    updateFavoriteMeta,
    deleteFavorite,
    restoreFavorite,
    mergeFavorite,
    copyFavorite,
    previewPromptImport,
    applyPromptImport,
    exportBackupJson,
    parseBackupFile,
    applyBackup,
    clearAllLocalData,
    dismissAnnouncement,
    submitSearchFeedback,
    submitTranslationFeedback,
    init,
    destroy,
  }
}
