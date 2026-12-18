<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import {
  BookOpen,
  FileCode2,
  Info,
  Coffee,
  Moon,
  Sun,
  X,
  ArrowLeftRight,
  Sparkles,
} from 'lucide-vue-next'
import { createSearchStore } from './composables/useSearchStore.js'
import SearchCard from './components/SearchCard.vue'
import WorkspaceDock from './components/WorkspaceDock.vue'
import ResultsPanel from './components/ResultsPanel.vue'
import RecommendationsPanel from './components/RecommendationsPanel.vue'
import WorkspaceModals from './components/WorkspaceModals.vue'
import InfoAndFeedbackModals from './components/InfoAndFeedbackModals.vue'

const store = createSearchStore()

const workspaceModal = ref('')
const infoModal = ref('')
const feedbackRow = ref(null)

// 悬浮 Wiki 气泡（实时跟随鼠标）
const wikiTipRef = ref(null)
const wikiTip = reactive({
  visible: false,
  title: '',
  cnName: '',
  wiki: '',
  x: 0,
  y: 0,
})
let lastPointerX = 0
let lastPointerY = 0

function positionWiki(clientX, clientY) {
  const vw = window.innerWidth
  const vh = window.innerHeight
  const el = wikiTipRef.value
  const tipW = el?.offsetWidth || 340
  const tipH = el?.offsetHeight || 110
  const gapX = 14
  const gapY = 16
  const margin = 12

  let x = clientX + gapX
  if (x + tipW > vw - margin) {
    x = clientX - tipW - gapX
  }
  x = Math.max(margin, Math.min(x, vw - tipW - margin))

  let y = clientY + gapY
  if (y + tipH > vh - margin) {
    y = clientY - tipH - gapY
  }
  y = Math.max(margin, Math.min(y, vh - tipH - margin))

  wikiTip.x = Math.round(x)
  wikiTip.y = Math.round(y)
}

function showWiki({ event, title, cnName, wiki }) {
  if (!wiki) return
  lastPointerX = typeof event?.clientX === 'number' ? event.clientX : lastPointerX || 20
  lastPointerY = typeof event?.clientY === 'number' ? event.clientY : lastPointerY || 20
  wikiTip.title = title
  wikiTip.cnName = cnName || ''
  wikiTip.wiki = wiki
  positionWiki(lastPointerX, lastPointerY)
  wikiTip.visible = true
  nextTick(() => {
    if (wikiTip.visible) positionWiki(lastPointerX, lastPointerY)
  })
}

function hideWiki() {
  wikiTip.visible = false
}

function onGlobalMouseMove(e) {
  lastPointerX = e.clientX
  lastPointerY = e.clientY
  if (wikiTip.visible) {
    positionWiki(e.clientX, e.clientY)
  }
}

const serviceStatusState = computed(() => {
  if (!store.status.ready) return 'loading'
  return store.status.busy ? 'busy' : 'ready'
})

const serviceStatusLabel = computed(() => {
  if (!store.status.ready) {
    return store.status.startup_status || '正在启动服务…'
  }
  const parts = [
    store.status.busy ? '服务繁忙' : '服务可用',
    `${Number(store.status.online_sessions || 0)} 个在线页面`,
  ]
  const active = Number(store.status.load?.active || 0)
  const waiting = Number(store.status.load?.waiting || 0)
  if (active > 0) parts.push(`正在处理 ${active} 个任务`)
  if (waiting > 0) parts.push(`等待 ${waiting} 个`)
  return parts.join(' · ')
})

function openTranslationFeedback(row) {
  feedbackRow.value = row
  infoModal.value = 'translation-feedback'
}

function onGlobalKeydown(e) {
  if (e.key === 'Escape') {
    workspaceModal.value = ''
    infoModal.value = ''
    hideWiki()
    return
  }
  const tag = e.target?.tagName
  const editing = tag === 'INPUT' || tag === 'TEXTAREA' || e.target?.isContentEditable
  if (!editing && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey) {
    e.preventDefault()
    store.undo()
  } else if (
    !editing &&
    (e.ctrlKey || e.metaKey) &&
    (e.key.toLowerCase() === 'y' || (e.shiftKey && e.key.toLowerCase() === 'z'))
  ) {
    e.preventDefault()
    store.redo()
  }
}

onMounted(() => {
  store.init()
  window.addEventListener('keydown', onGlobalKeydown)
  window.addEventListener('mousemove', onGlobalMouseMove, { passive: true })
  window.addEventListener('scroll', hideWiki, { passive: true, capture: true })
  window.addEventListener('blur', hideWiki)
})

onBeforeUnmount(() => {
  store.destroy()
  window.removeEventListener('keydown', onGlobalKeydown)
  window.removeEventListener('mousemove', onGlobalMouseMove)
  window.removeEventListener('scroll', hideWiki, { capture: true })
  window.removeEventListener('blur', hideWiki)
})
</script>

<template>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand-group">
        <h1 class="brand-mark">
          <svg
            class="brand-emblem"
            viewBox="0 0 28 28"
            fill="none"
            aria-hidden="true"
          >
            <rect x="2" y="2" width="11" height="11" rx="2" fill="var(--blue)" />
            <rect x="15" y="2" width="11" height="11" rx="2" fill="var(--green)" />
            <rect x="2" y="15" width="11" height="11" rx="2" fill="var(--purple)" />
            <rect x="15" y="15" width="11" height="11" rx="2" fill="var(--pink)" />
          </svg>
          <span>DanbooruSearch</span>
        </h1>
        <span
          class="status-indicator"
          :class="serviceStatusState"
          :title="serviceStatusLabel"
        >
          <span class="status-dot" />
          <span>{{ serviceStatusLabel }}</span>
        </span>
      </div>

      <nav class="nav-actions" aria-label="主导航">
        <button type="button" class="btn btn-ghost btn-sm" @click="infoModal = 'tutorial'">
          <BookOpen :size="15" />
          <span class="hide-sm">教程</span>
        </button>
        <button type="button" class="btn btn-ghost btn-sm" @click="infoModal = 'docs'">
          <FileCode2 :size="15" />
          <span class="hide-sm">文档与集成</span>
        </button>
        <button type="button" class="btn btn-ghost btn-sm" @click="infoModal = 'notice'">
          <Info :size="15" />
          <span class="hide-sm">注意事项</span>
        </button>
        <button type="button" class="btn btn-ghost btn-sm" @click="infoModal = 'sponsor'">
          <Coffee :size="15" />
          <span class="hide-sm">支持作者</span>
        </button>
        <span class="nav-divider hide-sm" aria-hidden="true" />
        <a href="/" class="btn btn-sm" style="text-decoration: none;" title="切换回经典版界面，已选标签、历史与收藏会自动同步">
          <ArrowLeftRight :size="14" />
          <span class="hide-sm">经典版</span>
        </a>
        <button
          type="button"
          class="btn btn-sm btn-icon"
          :title="store.themeMode.value === 'dark' ? '切换到浅色主题' : '切换到深色主题'"
          @click="store.toggleTheme()"
        >
          <Sun v-if="store.themeMode.value === 'dark'" :size="16" />
          <Moon v-else :size="16" />
        </button>
      </nav>
    </div>
  </header>

  <main class="page-shell">
    <!-- 初始化报错提示 -->
    <div v-if="store.bootstrapError.value" class="announcement-bar" style="background: var(--danger-bg); border-color: var(--danger-border); color: var(--danger-text);">
      <span>页面加载遇到问题：{{ store.bootstrapError.value }}</span>
      <button type="button" class="btn btn-sm" @click="store.init()">重新加载</button>
    </div>

    <!-- 可关闭更新公告 -->
    <Transition name="panel-slide">
      <div v-if="store.showAnnouncement.value" class="announcement-bar">
        <div class="announcement-main">
          <Sparkles :size="15" />
          <strong>{{ store.uiText.value?.help?.update_title }}</strong>
          <span>{{ store.uiText.value?.help?.update_summary }}</span>
        </div>
        <div class="announcement-actions">
          <button type="button" class="btn btn-sm" @click="infoModal = 'update'">
            {{ store.uiText.value?.help?.update_detail_label || '查看详情' }}
          </button>
          <button type="button" class="btn btn-ghost btn-sm btn-icon" title="关闭公告" @click="store.dismissAnnouncement()">
            <X :size="14" />
          </button>
        </div>
      </div>
    </Transition>

    <!-- 搜索核心区 -->
    <SearchCard :store="store" />

    <!-- 已选工作区 -->
    <WorkspaceDock
      :store="store"
      @open-favorites="workspaceModal = 'favorites'"
      @open-save-favorite="workspaceModal = 'save-favorite'"
      @open-history="workspaceModal = 'history'"
      @open-import="workspaceModal = 'import'"
      @open-backup="workspaceModal = 'backup'"
      @show-wiki="showWiki"
      @hide-wiki="hideWiki"
    />

    <!-- 双栏主体：左侧结果表 + 右侧推荐 -->
    <div class="main-grid">
      <ResultsPanel
        :store="store"
        @open-search-feedback="infoModal = 'search-feedback'"
        @open-translation-feedback="openTranslationFeedback"
        @show-wiki="showWiki"
        @hide-wiki="hideWiki"
      />

      <RecommendationsPanel
        :store="store"
        @show-wiki="showWiki"
        @hide-wiki="hideWiki"
      />
    </div>

    <!-- 页脚 -->
    <footer class="site-footer">
      <div style="display: flex; align-items: center; gap: 14px; flex-wrap: wrap;">
        <span>累计搜索 <strong style="font-family: var(--font-mono);">{{ store.status.total_searches.toLocaleString() }}</strong> 次</span>
        <span>累计访问 <strong style="font-family: var(--font-mono);">{{ store.status.total_visits.toLocaleString() }}</strong> 次</span>
        <span style="font-family: var(--font-mono); opacity: 0.8;">ver {{ store.appVersion.value }}</span>
      </div>
      <div style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
        <button type="button" class="btn btn-ghost btn-sm" style="height: auto; padding: 2px 6px;" @click="infoModal = 'sponsor'">
          {{ store.constants.value.sponsor_notice_text }}
        </button>
        <a href="/api/docs" target="_blank" rel="noopener noreferrer">API 文档</a>
        <a href="/">返回经典版</a>
      </div>
    </footer>
  </main>

  <!-- 弹窗组 -->
  <WorkspaceModals
    :store="store"
    :active-modal="workspaceModal"
    @close="workspaceModal = ''"
  />
  <InfoAndFeedbackModals
    :store="store"
    :active-modal="infoModal"
    :feedback-row="feedbackRow"
    @close="infoModal = ''"
  />

  <!-- 悬浮 Wiki 释义卡片 -->
  <Transition name="tip-fade">
    <div
      v-if="wikiTip.visible"
      ref="wikiTipRef"
      class="wiki-floating-tip"
      :style="{ left: `${wikiTip.x}px`, top: `${wikiTip.y}px` }"
    >
      <div style="font-family: var(--font-mono); font-weight: 700; margin-bottom: 3px;">
        {{ wikiTip.title }}
        <span v-if="wikiTip.cnName" style="font-family: var(--font-sans); font-weight: 400; opacity: 0.85; margin-left: 6px;">
          {{ wikiTip.cnName.split(',')[0] }}
        </span>
      </div>
      <div style="white-space: pre-line; opacity: 0.95;">{{ wikiTip.wiki }}</div>
    </div>
  </Transition>

  <!-- Toast 通知栈 -->
  <TransitionGroup name="toast-motion" tag="div" class="toast-stack" aria-live="polite">
    <div v-for="t in store.toasts.value" :key="t.id" class="toast-item" :class="t.type">
      {{ t.message }}
    </div>
  </TransitionGroup>
</template>
