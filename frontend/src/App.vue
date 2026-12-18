<script setup>
import { onBeforeUnmount, onMounted, reactive, ref } from 'vue'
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

// 悬浮 Wiki 气泡
const wikiTip = reactive({
  visible: false,
  title: '',
  cnName: '',
  wiki: '',
  x: 0,
  y: 0,
})

function showWiki({ event, title, cnName, wiki }) {
  if (!wiki) return
  const rect = event?.currentTarget?.getBoundingClientRect?.()
  const vw = window.innerWidth
  const vh = window.innerHeight
  const tipW = 360
  let x = rect ? rect.left + 16 : (event?.clientX || 20) + 14
  let y = rect ? rect.bottom + 8 : (event?.clientY || 20) + 14
  if (x + tipW > vw - 16) x = Math.max(12, vw - tipW - 16)
  if (y + 180 > vh - 16 && rect) y = Math.max(12, rect.top - 150)
  wikiTip.title = title
  wikiTip.cnName = cnName || ''
  wikiTip.wiki = wiki
  wikiTip.x = x
  wikiTip.y = y
  wikiTip.visible = true
}

function hideWiki() {
  wikiTip.visible = false
}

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
})

onBeforeUnmount(() => {
  store.destroy()
  window.removeEventListener('keydown', onGlobalKeydown)
})
</script>

<template>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand-group">
        <h1 class="brand-mark">
          <span class="brand-glyph" aria-hidden="true">D</span>
          <span>DanbooruSearch</span>
        </h1>
        <span class="brand-tag">NEXT</span>
        <span class="status-indicator" :class="store.status.ready ? 'ready' : 'loading'">
          <span class="status-dot" />
          <span>{{ store.status.ready ? '引擎就绪' : store.status.startup_status }}</span>
        </span>
      </div>

      <nav class="nav-actions" aria-label="主导航">
        <button type="button" class="btn btn-ghost btn-sm" @click="infoModal = 'tutorial'">
          <BookOpen :size="14" />
          <span class="hide-sm">教程</span>
        </button>
        <button type="button" class="btn btn-ghost btn-sm" @click="infoModal = 'docs'">
          <FileCode2 :size="14" />
          <span class="hide-sm">文档与集成</span>
        </button>
        <button type="button" class="btn btn-ghost btn-sm" @click="infoModal = 'notice'">
          <Info :size="14" />
          <span class="hide-sm">注意事项</span>
        </button>
        <button type="button" class="btn btn-ghost btn-sm" @click="infoModal = 'sponsor'">
          <Coffee :size="14" />
          <span class="hide-sm">支持作者</span>
        </button>
        <span class="nav-divider hide-sm" aria-hidden="true" />
        <a href="/" class="btn btn-sm" style="text-decoration: none;" title="切换回 NiceGUI 经典版界面（本地数据完全互通）">
          <ArrowLeftRight :size="13" />
          <span class="hide-sm">经典版</span>
        </a>
        <button
          type="button"
          class="btn btn-sm btn-icon"
          :title="store.themeMode.value === 'dark' ? '切换到浅色主题' : '切换到深色主题'"
          @click="store.toggleTheme()"
        >
          <Sun v-if="store.themeMode.value === 'dark'" :size="14" />
          <Moon v-else :size="14" />
        </button>
      </nav>
    </div>
  </header>

  <main class="page-shell">
    <!-- 初始化报错提示 -->
    <div v-if="store.bootstrapError.value" class="announcement-bar" style="background: var(--danger-bg); border-color: var(--danger-border); color: var(--danger-text);">
      <span>服务配置加载失败：{{ store.bootstrapError.value }}</span>
      <button type="button" class="btn btn-sm" @click="store.init()">重试</button>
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
