<script setup>
import { computed, ref, watch } from 'vue'
import {
  X,
  Star,
  Copy,
  RotateCcw,
  GitMerge,
  Pencil,
  Trash2,
  Search,
  Plus,
  Download,
  Upload,
  Check,
  AlertTriangle,
  History,
  FileUp,
  HardDriveDownload,
} from 'lucide-vue-next'
import {
  formatHistorySettings,
  formatHistoryTime,
  formatPromptEntries,
  pendingReasonLabel,
} from '../lib/workspace.js'

const props = defineProps({
  store: { type: Object, required: true },
  activeModal: { type: String, default: '' }, // 'favorites' | 'save-favorite' | 'history' | 'import' | 'backup' | ''
})

const emit = defineEmits(['close'])

// ── 收藏状态 ────────────────────────────────────────────────────────────────
const favKeyword = ref('')
const favName = ref('')
const favNotes = ref('')
const editingFavId = ref('')
const editFavName = ref('')
const editFavNotes = ref('')

const filteredFavorites = computed(() => {
  const kw = favKeyword.value.trim().toLowerCase()
  const items = props.store.favorites.value.items || []
  if (!kw) return items
  return items.filter(
    (f) =>
      f.name.toLowerCase().includes(kw) ||
      (f.notes || '').toLowerCase().includes(kw) ||
      (f.source_query || '').toLowerCase().includes(kw) ||
      (f.selected || []).some((t) => t.tag.toLowerCase().includes(kw) || (t.cn_name || '').toLowerCase().includes(kw))
  )
})

function onSaveFavorite() {
  if (props.store.saveCurrentAsFavorite(favName.value, favNotes.value)) {
    favName.value = ''
    favNotes.value = ''
    if (props.activeModal === 'save-favorite') emit('close')
  }
}

function startEditFav(fav) {
  editingFavId.value = fav.favorite_id
  editFavName.value = fav.name
  editFavNotes.value = fav.notes || ''
}

function saveEditFav(favId) {
  if (props.store.updateFavoriteMeta(favId, { name: editFavName.value, notes: editFavNotes.value })) {
    editingFavId.value = ''
  }
}

// ── 历史状态 ────────────────────────────────────────────────────────────────
const histKeyword = ref('')
const filteredHistory = computed(() => {
  const kw = histKeyword.value.trim().toLowerCase()
  const items = props.store.history.value.items || []
  if (!kw) return items
  return items.filter((h) => h.query.toLowerCase().includes(kw))
})

// ── Prompt 导入状态 ─────────────────────────────────────────────────────────
const importText = ref('')
const importLoading = ref(false)
const importError = ref('')
const importPreview = ref(null)

async function runImportPreview() {
  const txt = importText.value.trim()
  if (!txt) {
    importError.value = '请先粘贴需要导入的 Prompt 文本'
    return
  }
  importLoading.value = true
  importError.value = ''
  importPreview.value = null
  try {
    importPreview.value = await props.store.previewPromptImport(txt)
  } catch (err) {
    importError.value = err.message || '解析失败'
  } finally {
    importLoading.value = false
  }
}

function confirmImport() {
  if (!importPreview.value) return
  props.store.applyPromptImport(importPreview.value)
  importText.value = ''
  importPreview.value = null
  emit('close')
}

// ── 备份与迁移状态 ──────────────────────────────────────────────────────────
const backupError = ref('')
const backupParsed = ref(null)
const confirmClearAll = ref(false)

function downloadBackup() {
  const json = props.store.exportBackupJson()
  const blob = new Blob([json], { type: 'application/json;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')
  a.href = url
  a.download = `danboorusearch-backup-${stamp}.json`
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  URL.revokeObjectURL(url)
  props.store.notify('已导出完整 JSON 备份', 'success')
}

function onBackupFileChange(e) {
  backupError.value = ''
  backupParsed.value = null
  const file = e.target?.files?.[0]
  if (!file) return
  const reader = new FileReader()
  reader.onload = () => {
    try {
      backupParsed.value = props.store.parseBackupFile(String(reader.result || ''))
    } catch (err) {
      backupError.value = err.message || '备份文件格式无效'
    }
  }
  reader.readAsText(file, 'utf-8')
}

function confirmBackupImport(mode) {
  if (!backupParsed.value) return
  props.store.applyBackup(backupParsed.value, mode)
  backupParsed.value = null
  emit('close')
}

function executeClearAll() {
  props.store.clearAllLocalData()
  confirmClearAll.value = false
  emit('close')
}

watch(
  () => props.activeModal,
  (val) => {
    if (val === 'save-favorite') {
      favName.value = props.store.workspace.value.title || props.store.lastSearchQuery.value.slice(0, 30) || ''
      favNotes.value = ''
    }
    if (val === 'import') {
      importError.value = ''
      importPreview.value = null
    }
    if (val === 'backup') {
      backupError.value = ''
      backupParsed.value = null
      confirmClearAll.value = false
    }
  }
)
</script>

<template>
  <Transition name="modal-fade">
    <div v-if="activeModal" class="modal-backdrop" @click.self="emit('close')">
    <!-- 1. 快捷保存收藏 -->
    <div v-if="activeModal === 'save-favorite'" class="modal-card modal-sm" role="dialog" aria-modal="true" aria-label="保存收藏">
      <div class="modal-header">
        <div>
          <h3 class="modal-title">保存当前工作区为收藏</h3>
          <p class="modal-subtitle">
            包含 {{ store.workspace.value.selected.length }} 个已选标签、权重与 {{ store.workspace.value.prompt_format.toUpperCase() }} 格式
          </p>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')">
          <X :size="16" />
        </button>
      </div>
      <div class="modal-body" style="display: flex; flex-direction: column; gap: 12px;">
        <div>
          <label style="display: block; font-size: 12px; font-weight: 600; margin-bottom: 4px;">收藏名称 *</label>
          <input
            v-model="favName"
            class="field-input"
            placeholder="例如：雨夜水手服底词、常用厚涂画师串"
            @keydown.enter="onSaveFavorite"
          />
        </div>
        <div>
          <label style="display: block; font-size: 12px; font-weight: 600; margin-bottom: 4px;">备注（可选）</label>
          <textarea v-model="favNotes" class="field-textarea" rows="3" placeholder="记录适用模型、搭配思路等" />
        </div>
      </div>
      <div class="modal-footer">
        <button type="button" class="btn" @click="emit('close')">取消</button>
        <button type="button" class="btn btn-primary" @click="onSaveFavorite">
          <Star :size="14" />
          <span>保存收藏</span>
        </button>
      </div>
    </div>

    <!-- 2. 收藏面板 -->
    <div v-else-if="activeModal === 'favorites'" class="modal-card modal-lg" role="dialog" aria-modal="true" aria-label="我的收藏">
      <div class="modal-header">
        <div>
          <h3 class="modal-title" style="display: flex; align-items: center; gap: 8px;">
            <Star :size="16" style="color: var(--primary);" />
            <span>我的收藏</span>
            <span class="meta-num">{{ store.favorites.value.items.length }}</span>
          </h3>
          <p class="modal-subtitle">全部保存在当前浏览器，支持一键复制、恢复覆盖或合并到当前工作区。</p>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')">
          <X :size="16" />
        </button>
      </div>

      <div class="modal-body">
        <!-- 顶部筛选与快捷保存 -->
        <div style="display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px;">
          <input
            v-model="favKeyword"
            class="field-input"
            style="flex: 1; min-width: 200px;"
            placeholder="按名称、标签或备注筛选收藏…"
          />
          <div
            v-if="store.workspace.value.selected.length"
            style="display: flex; gap: 6px; align-items: center;"
          >
            <input
              v-model="favName"
              class="field-input"
              style="width: 190px;"
              placeholder="输入名称快速收藏当前已选…"
              @keydown.enter="onSaveFavorite"
            />
            <button type="button" class="btn btn-primary btn-sm" @click="onSaveFavorite">
              <Plus :size="13" />
              <span>存当前 ({{ store.workspace.value.selected.length }})</span>
            </button>
          </div>
        </div>

        <div v-if="!filteredFavorites.length" class="empty-state">
          <Star :size="28" style="opacity: 0.4;" />
          <div>{{ store.favorites.value.items.length ? '没有匹配关键词的收藏' : '还没有保存任何收藏' }}</div>
        </div>

        <div v-else class="flat-list">
          <div v-for="fav in filteredFavorites" :key="fav.favorite_id" class="flat-list-row">
            <template v-if="editingFavId === fav.favorite_id">
              <div style="display: flex; flex-direction: column; gap: 8px;">
                <input v-model="editFavName" class="field-input" placeholder="收藏名称" />
                <input v-model="editFavNotes" class="field-input" placeholder="备注（可选）" />
                <div style="display: flex; gap: 6px; justify-content: flex-end;">
                  <button type="button" class="btn btn-sm" @click="editingFavId = ''">取消</button>
                  <button type="button" class="btn btn-sm btn-primary" @click="saveEditFav(fav.favorite_id)">
                    <Check :size="13" />
                    <span>保存修改</span>
                  </button>
                </div>
              </div>
            </template>

            <template v-else>
              <div style="display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; flex-wrap: wrap;">
                <div>
                  <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
                    <strong style="font-size: 14px; color: var(--section-heading);">{{ fav.name }}</strong>
                    <span class="fmt-tag">{{ (fav.prompt_format || 'sdxl').toUpperCase() }}</span>
                    <span style="font-size: 12px; color: var(--muted);">{{ fav.selected.length }} 个标签</span>
                    <span style="font-size: 11px; color: var(--subtle); font-family: var(--font-mono);">
                      {{ formatHistoryTime(fav.updated_at) }}
                    </span>
                  </div>
                  <div v-if="fav.notes" style="font-size: 12px; color: var(--muted); margin-top: 3px;">
                    {{ fav.notes }}
                  </div>
                </div>

                <div style="display: flex; gap: 5px; flex-wrap: wrap;">
                  <button type="button" class="btn btn-sm btn-primary" @click="store.copyFavorite(fav)">
                    <Copy :size="12" />
                    <span>复制</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm btn-accent"
                    title="用此收藏替换当前工作区"
                    @click="store.restoreFavorite(fav); emit('close')"
                  >
                    <RotateCcw :size="12" />
                    <span>恢复</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm"
                    title="合并到当前工作区，同名标签保留原权重"
                    @click="store.mergeFavorite(fav); emit('close')"
                  >
                    <GitMerge :size="12" />
                    <span>合并</span>
                  </button>
                  <button type="button" class="btn btn-sm btn-icon" title="编辑名称与备注" @click="startEditFav(fav)">
                    <Pencil :size="12" />
                  </button>
                  <button type="button" class="btn btn-sm btn-icon btn-danger" title="删除" @click="store.deleteFavorite(fav.favorite_id)">
                    <Trash2 :size="12" />
                  </button>
                </div>
              </div>

              <div class="code-snippet">
                {{ formatPromptEntries(fav.selected, fav.prompt_format || 'sdxl') }}
              </div>
            </template>
          </div>
        </div>
      </div>
    </div>

    <!-- 3. 历史记录面板 -->
    <div v-else-if="activeModal === 'history'" class="modal-card modal-lg" role="dialog" aria-modal="true" aria-label="搜索历史">
      <div class="modal-header">
        <div>
          <h3 class="modal-title" style="display: flex; align-items: center; gap: 8px;">
            <History :size="16" style="color: var(--primary);" />
            <span>搜索历史</span>
            <span class="meta-num">{{ store.history.value.items.length }}</span>
          </h3>
          <p class="modal-subtitle">每次搜索自动记录查询、参数与工作区快照（最多保留 100 条）。</p>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')">
          <X :size="16" />
        </button>
      </div>

      <div class="modal-body">
        <div style="display: flex; gap: 8px; margin-bottom: 14px;">
          <input v-model="histKeyword" class="field-input" style="flex: 1;" placeholder="筛选历史查询内容…" />
          <button
            v-if="store.history.value.items.length"
            type="button"
            class="btn btn-sm btn-danger"
            @click="store.clearHistory()"
          >
            <Trash2 :size="13" />
            <span>清空历史</span>
          </button>
        </div>

        <div v-if="!filteredHistory.length" class="empty-state">
          <History :size="28" style="opacity: 0.4;" />
          <div>暂无搜索历史记录</div>
        </div>

        <div v-else class="flat-list">
          <div v-for="entry in filteredHistory" :key="entry.history_id" class="flat-list-row">
            <div style="display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap;">
              <div style="min-width: 0; flex: 1;">
                <div style="font-weight: 600; color: var(--section-heading); word-break: break-word;">
                  {{ entry.query }}
                </div>
                <div style="font-size: 12px; color: var(--muted); margin-top: 3px; display: flex; gap: 10px; flex-wrap: wrap;">
                  <span style="font-family: var(--font-mono);">{{ formatHistoryTime(entry.searched_at) }}</span>
                  <span>{{ formatHistorySettings(entry.settings, store.presets.value) }}</span>
                  <span>快照已选 {{ entry.workspace?.selected?.length || 0 }} 词</span>
                </div>
              </div>

              <div style="display: flex; gap: 5px; flex-wrap: wrap; align-items: flex-start;">
                <button
                  type="button"
                  class="btn btn-sm btn-primary"
                  title="恢复原查询与参数并立即搜索"
                  @click="store.historyReplaySearch(entry); emit('close')"
                >
                  <Search :size="12" />
                  <span>重新搜索</span>
                </button>
                <button
                  type="button"
                  class="btn btn-sm btn-accent"
                  title="恢复当时的已选标签、权重与格式"
                  @click="store.historyRestoreWorkspace(entry); emit('close')"
                >
                  <RotateCcw :size="12" />
                  <span>恢复工作区</span>
                </button>
                <button
                  type="button"
                  class="btn btn-sm"
                  title="保留当前工作区并用当前参数追加查询"
                  @click="store.historyAppendSearch(entry); emit('close')"
                >
                  <Plus :size="12" />
                  <span>追加查询</span>
                </button>
                <button
                  type="button"
                  class="btn btn-sm btn-icon btn-danger"
                  title="删除记录"
                  @click="store.deleteHistoryItem(entry.history_id)"
                >
                  <Trash2 :size="12" />
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- 4. Prompt 导入弹窗 -->
    <div v-else-if="activeModal === 'import'" class="modal-card modal-lg" role="dialog" aria-modal="true" aria-label="导入 Prompt">
      <div class="modal-header">
        <div>
          <h3 class="modal-title" style="display: flex; align-items: center; gap: 8px;">
            <FileUp :size="17" style="color: var(--primary);" />
            <span>导入 Prompt</span>
          </h3>
          <p class="modal-subtitle">
            {{ store.uiText.value?.dialogs?.prompt_import_description || '支持逗号/换行分隔、权重语法及 @artist，自动执行 Danbooru Alias 规范化。' }}
          </p>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')">
          <X :size="16" />
        </button>
      </div>

      <div class="modal-body" style="display: flex; flex-direction: column; gap: 12px;">
        <textarea
          v-model="importText"
          class="field-textarea"
          rows="5"
          style="font-family: var(--font-mono);"
          placeholder="粘贴 Prompt，例如：1girl, (white_serafuku:1.2), 1.3::rain::, @mika_pikazo"
        />
        <div style="display: flex; gap: 8px; align-items: center;">
          <button type="button" class="btn btn-accent" :disabled="importLoading || !importText.trim()" @click="runImportPreview">
            {{ importLoading ? '正在解析与校验…' : '解析并预览' }}
          </button>
          <span v-if="importError" style="font-size: 12px; color: var(--danger-text);">{{ importError }}</span>
        </div>

        <div v-if="importPreview" class="flat-list-row" style="border-top: 1px solid var(--cell-border); gap: 10px;">
          <div style="display: flex; gap: 12px; flex-wrap: wrap; font-size: 13px;">
            <span>共解析 <strong>{{ importPreview.parsed_count }}</strong> 项</span>
            <span style="color: var(--success-text);">可导入 <strong>{{ importPreview.items.length }}</strong> 项</span>
            <span style="color: var(--info-text);">Alias/纠错 <strong>{{ importPreview.corrections.length }}</strong> 项</span>
            <span style="color: var(--warning-text);">待确认 <strong>{{ importPreview.pending.length }}</strong> 项</span>
            <span style="color: var(--muted);">重复合并 {{ importPreview.duplicate_count }} 项</span>
          </div>

          <div v-if="importPreview.corrections.length" style="font-size: 12px;">
            <div style="font-weight: 600; margin-bottom: 4px; color: var(--info-text);">自动规范化 / Alias 替换：</div>
            <div style="display: flex; flex-wrap: wrap; gap: 6px;">
              <span v-for="(c, i) in importPreview.corrections" :key="i" class="alias-pill">
                {{ c.original }} → {{ c.canonical }}
              </span>
            </div>
          </div>

          <div v-if="importPreview.pending.length" style="font-size: 12px;">
            <div style="font-weight: 600; margin-bottom: 4px; color: var(--warning-text);">以下内容将进入待确认区：</div>
            <div v-for="(p, i) in importPreview.pending.slice(0, 12)" :key="i" style="color: var(--muted);">
              · <code>{{ p.original }}</code> — {{ pendingReasonLabel(p.reason) }}
            </div>
          </div>
        </div>
      </div>

      <div class="modal-footer">
        <button type="button" class="btn" @click="emit('close')">取消</button>
        <button type="button" class="btn btn-primary" :disabled="!importPreview" @click="confirmImport">
          <Check :size="14" />
          <span>确认导入工作区</span>
        </button>
      </div>
    </div>

    <!-- 5. 备份与迁移弹窗 -->
    <div v-else-if="activeModal === 'backup'" class="modal-card" role="dialog" aria-modal="true" aria-label="备份与迁移">
      <div class="modal-header">
        <div>
          <h3 class="modal-title" style="display: flex; align-items: center; gap: 8px;">
            <HardDriveDownload :size="17" style="color: var(--primary);" />
            <span>备份、迁移与本地数据</span>
          </h3>
          <p class="modal-subtitle">
            {{ store.uiText.value?.dialogs?.backup_description || '导出包含当前配置、工作区、历史和收藏的完整 JSON 文件，与经典版 100% 互通。' }}
          </p>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')">
          <X :size="16" />
        </button>
      </div>

      <div class="modal-body flat-list" style="padding-top: 4px;">
        <div class="flat-list-row">
          <div style="font-weight: 600; color: var(--section-heading);">导出完整备份</div>
          <div style="font-size: 12px; color: var(--muted);">
            当前包含：工作区 {{ store.workspace.value.selected.length }} 词 · 历史 {{ store.history.value.items.length }} 条 · 收藏 {{ store.favorites.value.items.length }} 条
          </div>
          <div>
            <button type="button" class="btn btn-primary btn-sm" @click="downloadBackup">
              <Download :size="13" />
              <span>下载 JSON 备份文件</span>
            </button>
          </div>
        </div>

        <div class="flat-list-row">
          <div style="font-weight: 600; color: var(--section-heading);">从 JSON 文件恢复</div>
          <input type="file" accept=".json,application/json" style="font-size: 12px;" @change="onBackupFileChange" />
          <div v-if="backupError" style="font-size: 12px; color: var(--danger-text);">{{ backupError }}</div>
          <div v-if="backupParsed" style="display: flex; flex-direction: column; gap: 8px; font-size: 12px;">
            <div style="color: var(--success-text);">
              校验通过：工作区 {{ backupParsed.workspace.selected.length }} 词 · 历史 {{ backupParsed.history.items.length }} 条 · 收藏 {{ backupParsed.favorites.items.length }} 条
            </div>
            <div style="display: flex; gap: 8px;">
              <button type="button" class="btn btn-sm btn-primary" @click="confirmBackupImport('merge')">
                <Upload :size="12" />
                <span>合并导入（推荐）</span>
              </button>
              <button type="button" class="btn btn-sm btn-danger" @click="confirmBackupImport('replace')">
                替换全部本地数据
              </button>
            </div>
          </div>
        </div>

        <div class="flat-list-row" style="border-bottom: none;">
          <div style="display: flex; align-items: center; gap: 6px; font-weight: 600; color: var(--danger-text);">
            <AlertTriangle :size="15" />
            <span>危险操作：清除全部浏览器本地数据</span>
          </div>
          <div style="font-size: 12px; color: var(--muted);">
            将永久删除本机保存的配置、工作区、搜索历史与全部收藏（建议先下载备份）。
          </div>
          <div>
            <button v-if="!confirmClearAll" type="button" class="btn btn-sm btn-danger" @click="confirmClearAll = true">
              清空全部本地数据
            </button>
            <div v-else style="display: flex; gap: 8px; align-items: center;">
              <button type="button" class="btn btn-sm btn-danger" @click="executeClearAll">
                确认永久清空
              </button>
              <button type="button" class="btn btn-sm" @click="confirmClearAll = false">取消</button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
  </Transition>
</template>
