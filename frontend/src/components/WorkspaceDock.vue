<script setup>
import { ref } from 'vue'
import {
  Copy,
  Undo2,
  Redo2,
  Star,
  History,
  FileUp,
  HardDriveDownload,
  Trash2,
  X,
  Eye,
  EyeOff,
  AlertCircle,
  BookmarkPlus,
} from 'lucide-vue-next'
import {
  cnShortName,
  isArtistOrigin,
  pendingReasonLabel,
  selectedTagReason,
} from '../lib/workspace.js'

const props = defineProps({
  store: { type: Object, required: true },
})

const emit = defineEmits([
  'open-favorites',
  'open-save-favorite',
  'open-history',
  'open-import',
  'open-backup',
  'show-wiki',
  'hide-wiki',
])

const showPreview = ref(true)
const formats = [
  { id: 'sdxl', label: 'SDXL' },
  { id: 'nai', label: 'NAI' },
  { id: 'anima', label: 'Anima' },
]

function chipClass(item) {
  const isArt = isArtistOrigin(item.origin) || props.store.knownArtistSet.value.has(item.tag)
  if (isArt) return 'artist'
  if (item.weight > 1.0) return 'boosted'
  if (item.weight < 1.0) return 'reduced'
  return ''
}

function onChipEnter(e, item) {
  const meta = props.store.tagMetaCache[item.tag] || {}
  const reason = selectedTagReason(item.origin, item.source)
  const wiki = meta.wiki || ''
  const cn = item.cn_name || meta.cn_name || ''
  emit('show-wiki', {
    event: e,
    title: item.tag,
    cnName: cn,
    wiki: wiki ? `${reason}\n\n${wiki}` : reason,
  })
}
</script>

<template>
  <section class="workspace-section" aria-label="已选标签工作区">
    <div class="workspace-header">
      <div class="workspace-title-row">
        <h2 class="section-heading">
          已选工作区
          <span class="meta-num">{{ store.workspace.value.selected.length }}</span>
        </h2>
        <span
          v-if="store.workspace.value.title"
          style="font-size: 12px; color: var(--muted);"
        >
          · {{ store.workspace.value.title }}
        </span>
      </div>

      <div class="workspace-toolbar">
        <div class="segmented" role="group" aria-label="Prompt 复制格式">
          <button
            v-for="f in formats"
            :key="f.id"
            type="button"
            :class="{ active: store.workspace.value.prompt_format === f.id }"
            @click="store.setPromptFormat(f.id)"
          >
            {{ f.label }}
          </button>
        </div>

        <button
          type="button"
          class="btn btn-primary btn-sm"
          :disabled="!store.workspace.value.selected.length"
          @click="store.copySelected()"
        >
          <Copy :size="13" />
          <span>复制选中</span>
        </button>

        <button
          type="button"
          class="btn btn-sm btn-icon"
          title="撤销 (Ctrl+Z)"
          :disabled="!store.undoStack.value.length"
          @click="store.undo()"
        >
          <Undo2 :size="14" />
        </button>
        <button
          type="button"
          class="btn btn-sm btn-icon"
          title="恢复 (Ctrl+Y)"
          :disabled="!store.redoStack.value.length"
          @click="store.redo()"
        >
          <Redo2 :size="14" />
        </button>

        <button
          type="button"
          class="btn btn-sm"
          :disabled="!store.workspace.value.selected.length"
          title="将当前已选标签保存为收藏"
          @click="emit('open-save-favorite')"
        >
          <BookmarkPlus :size="13" />
          <span>存收藏</span>
        </button>

        <button
          type="button"
          class="btn btn-sm btn-accent"
          title="打开我的收藏面板"
          @click="emit('open-favorites')"
        >
          <Star :size="13" />
          <span>收藏</span>
          <span class="meta-num">{{ store.favorites.value.items.length }}</span>
        </button>

        <button
          type="button"
          class="btn btn-sm"
          title="查看搜索历史"
          @click="emit('open-history')"
        >
          <History :size="13" />
          <span>历史</span>
          <span class="meta-num">{{ store.history.value.items.length }}</span>
        </button>

        <button type="button" class="btn btn-sm" @click="emit('open-import')">
          <FileUp :size="13" />
          <span>导入 Prompt</span>
        </button>

        <button type="button" class="btn btn-sm" @click="emit('open-backup')">
          <HardDriveDownload :size="13" />
          <span>备份</span>
        </button>

        <button
          type="button"
          class="btn btn-sm btn-icon"
          title="切换实时 Prompt 预览"
          @click="showPreview = !showPreview"
        >
          <EyeOff v-if="showPreview" :size="14" />
          <Eye v-else :size="14" />
        </button>

        <button
          type="button"
          class="btn btn-sm btn-danger"
          :disabled="!store.workspace.value.selected.length && !store.pendingItems.value.length"
          title="清空当前已选标签（不会删除历史和收藏）"
          @click="store.clearSelected()"
        >
          <Trash2 :size="13" />
          <span>清空</span>
        </button>
      </div>
    </div>

    <div class="chip-flow">
      <span
        v-if="!store.workspace.value.selected.length"
        style="font-size: 13px; color: var(--muted);"
      >
        在下方勾选搜索结果、关联推荐或画师标签，即可自动汇入此处并实时调整权重（数据默认保存在本机浏览器）。
      </span>

      <TransitionGroup v-else name="chip-motion" tag="div" style="display: contents;">
        <span
          v-for="item in store.workspace.value.selected"
          :key="item.tag"
          class="weight-chip"
          :class="chipClass(item)"
          @mouseenter="onChipEnter($event, item)"
          @mouseleave="emit('hide-wiki')"
        >
          <button
            type="button"
            class="chip-btn"
            title="降低权重 (-0.1)"
            @click="store.adjustWeight(item.tag, -0.1)"
          >
            −
          </button>
          <span class="chip-tag-text">
            {{ store.workspace.value.prompt_format === 'anima' && (isArtistOrigin(item.origin) || store.knownArtistSet.value.has(item.tag)) ? '@' + item.tag : item.tag }}
          </span>
          <span v-if="cnShortName(item.cn_name)" class="chip-cn-text">
            {{ cnShortName(item.cn_name) }}
          </span>
          <span v-if="item.weight !== 1.0" class="chip-weight">{{ item.weight.toFixed(1) }}</span>
          <button
            type="button"
            class="chip-btn"
            title="提高权重 (+0.1)"
            @click="store.adjustWeight(item.tag, 0.1)"
          >
            +
          </button>
          <button
            type="button"
            class="chip-btn"
            title="移除此标签"
            @click="store.removeTag(item.tag)"
          >
            <X :size="11" />
          </button>
        </span>
      </TransitionGroup>
    </div>

    <Transition name="panel-slide">
      <div v-if="showPreview && store.workspace.value.selected.length" class="prompt-preview-bar">
        <span>{{ store.formattedSelectedPrompt.value }}</span>
      </div>
    </Transition>

    <Transition name="panel-slide">
      <div v-if="store.pendingItems.value.length" class="pending-box">
      <div style="display: flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 700; color: var(--warning-text); margin-bottom: 4px;">
        <AlertCircle :size="14" />
        <span>导入待确认（{{ store.pendingItems.value.length }} 项，不会进入最终 Prompt）</span>
      </div>
      <div
        v-for="(p, idx) in store.pendingItems.value"
        :key="`${p.normalized}-${idx}`"
        class="pending-item"
      >
        <div>
          <strong style="font-family: var(--font-mono);">{{ p.original }}</strong>
          <span style="color: var(--muted); margin-left: 8px;">{{ pendingReasonLabel(p.reason) }}</span>
          <span v-if="p.alias_target" style="color: var(--info-text); margin-left: 6px;">
            → {{ p.alias_target }}
          </span>
        </div>
        <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap;">
          <button
            v-for="cand in (p.candidates || []).slice(0, 4)"
            :key="cand"
            type="button"
            class="btn btn-sm btn-accent"
            @click="store.resolvePendingCandidate(p, cand)"
          >
            采用 {{ cand }}
          </button>
          <button
            type="button"
            class="btn btn-sm btn-ghost"
            @click="store.dismissPending(p)"
          >
            忽略
          </button>
        </div>
      </div>
    </div>
    </Transition>
  </section>
</template>
