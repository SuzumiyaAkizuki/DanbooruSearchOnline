<script setup>
import { computed, ref, watch } from 'vue'
import { X, ExternalLink, Heart, Send } from 'lucide-vue-next'
import { renderMarkdown } from '../lib/markdown.js'

const props = defineProps({
  store: { type: Object, required: true },
  activeModal: { type: String, default: '' }, // 'tutorial' | 'docs' | 'notice' | 'update' | 'sponsor' | 'search-feedback' | 'translation-feedback'
  feedbackRow: { type: Object, default: null },
})

const emit = defineEmits(['close'])

const searchFbDetails = ref('')
const transSuggested = ref('')
const transDetails = ref('')
const submitting = ref(false)

watch(
  () => props.activeModal,
  () => {
    searchFbDetails.value = ''
    transSuggested.value = ''
    transDetails.value = ''
    submitting.value = false
  }
)

const tutorialHtml = computed(() => renderMarkdown(props.store.uiText.value?.tutorial?.body_markdown || ''))
const docsCopyrightHtml = computed(() => renderMarkdown(props.store.uiText.value?.documentation?.copyright_markdown || ''))
const noticeHtml = computed(() => renderMarkdown(props.store.uiText.value?.notice?.body_markdown || ''))
const updateHtml = computed(() => renderMarkdown(props.store.uiText.value?.help?.update_markdown || ''))

async function onSubmitSearchFeedback() {
  submitting.value = true
  try {
    await props.store.submitSearchFeedback(searchFbDetails.value)
    emit('close')
  } catch (err) {
    props.store.notify(err.message || '提交失败', 'error')
  } finally {
    submitting.value = false
  }
}

async function onSubmitTranslationFeedback() {
  if (!props.feedbackRow) return
  submitting.value = true
  try {
    await props.store.submitTranslationFeedback(props.feedbackRow, transSuggested.value, transDetails.value)
    emit('close')
  } catch (err) {
    props.store.notify(err.message || '提交失败', 'error')
  } finally {
    submitting.value = false
  }
}
</script>

<template>
  <Transition name="modal-fade">
    <div v-if="activeModal" class="modal-backdrop" @click.self="emit('close')">
    <!-- 使用教程 -->
    <div v-if="activeModal === 'tutorial'" class="modal-card modal-lg" role="dialog" aria-modal="true" aria-label="使用教程">
      <div class="modal-header">
        <div>
          <h3 class="modal-title">{{ store.uiText.value?.tutorial?.title || '使用教程' }}</h3>
          <p class="modal-subtitle">{{ store.uiText.value?.tutorial?.subtitle }}</p>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')"><X :size="16" /></button>
      </div>
      <div class="modal-body md-content" v-html="tutorialHtml" />
    </div>

    <!-- 文档与集成 -->
    <div v-else-if="activeModal === 'docs'" class="modal-card modal-lg" role="dialog" aria-modal="true" aria-label="文档与集成">
      <div class="modal-header">
        <div>
          <h3 class="modal-title">{{ store.uiText.value?.documentation?.title || '文档与集成' }}</h3>
          <p class="modal-subtitle">{{ store.uiText.value?.documentation?.subtitle }}</p>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')"><X :size="16" /></button>
      </div>
      <div class="modal-body" style="display: flex; flex-direction: column; gap: 14px;">
        <div style="display: flex; flex-wrap: wrap; gap: 8px;">
          <a
            v-for="link in store.uiText.value?.documentation?.links || []"
            :key="link.label"
            :href="link.url"
            target="_blank"
            rel="noopener noreferrer"
            class="btn btn-sm btn-accent"
            style="text-decoration: none;"
          >
            <span>{{ link.label }}</span>
            <ExternalLink :size="12" />
          </a>
        </div>
        <div class="md-content" v-html="docsCopyrightHtml" />
      </div>
    </div>

    <!-- 注意事项 -->
    <div v-else-if="activeModal === 'notice'" class="modal-card" role="dialog" aria-modal="true" aria-label="注意事项">
      <div class="modal-header">
        <div>
          <h3 class="modal-title">{{ store.uiText.value?.notice?.title || '注意事项' }}</h3>
          <p class="modal-subtitle">{{ store.uiText.value?.notice?.subtitle }}</p>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')"><X :size="16" /></button>
      </div>
      <div class="modal-body md-content" v-html="noticeHtml" />
    </div>

    <!-- 最近更新详情 -->
    <div v-else-if="activeModal === 'update'" class="modal-card" role="dialog" aria-modal="true" aria-label="最近更新">
      <div class="modal-header">
        <div>
          <h3 class="modal-title">{{ store.uiText.value?.help?.update_title || '最近更新' }}</h3>
          <p class="modal-subtitle">{{ store.uiText.value?.help?.update_summary }}</p>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')"><X :size="16" /></button>
      </div>
      <div class="modal-body md-content" v-html="updateHtml" />
    </div>

    <!-- 支持作者 -->
    <div v-else-if="activeModal === 'sponsor'" class="modal-card modal-sm" role="dialog" aria-modal="true" aria-label="支持作者">
      <div class="modal-header">
        <h3 class="modal-title" style="display: flex; align-items: center; gap: 6px;">
          <Heart :size="16" style="color: var(--pink);" />
          <span>{{ store.constants.value.sponsor_title || '谢谢你愿意支持' }}</span>
        </h3>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')"><X :size="16" /></button>
      </div>
      <div class="modal-body" style="text-align: center; display: flex; flex-direction: column; align-items: center; gap: 12px;">
        <p style="margin: 0; font-size: 13px; color: var(--muted); text-align: left;">
          {{ store.uiText.value?.sponsor?.body }}
        </p>
        <img
          :src="store.constants.value.sponsor_image_url"
          alt="赞赏码"
          style="width: 220px; max-width: 100%; border-radius: 10px; border: 1px solid var(--cell-border);"
        />
        <a
          :href="store.constants.value.sponsor_toolchain_url"
          target="_blank"
          rel="noopener noreferrer"
          class="btn btn-sm btn-accent"
          style="text-decoration: none;"
        >
          <span>{{ store.uiText.value?.sponsor?.toolchain_prompt || '查看更多工具链' }}</span>
          <ExternalLink :size="12" />
        </a>
      </div>
    </div>

    <!-- 搜索问题反馈 -->
    <div v-else-if="activeModal === 'search-feedback'" class="modal-card modal-sm" role="dialog" aria-modal="true" aria-label="提交搜索问题反馈">
      <div class="modal-header">
        <div>
          <h3 class="modal-title">提交搜索问题反馈</h3>
          <p class="modal-subtitle">当前查询：{{ store.lastSearchQuery.value || store.query.value }}</p>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')"><X :size="16" /></button>
      </div>
      <div class="modal-body" style="display: flex; flex-direction: column; gap: 10px;">
        <textarea
          v-model="searchFbDetails"
          class="field-textarea"
          rows="4"
          placeholder="可选：说明期望搜到什么标签，或哪里匹配不准确"
        />
        <p style="margin: 0; font-size: 11.5px; color: var(--muted);">
          {{ store.uiText.value?.dialogs?.search_feedback_privacy }}
        </p>
      </div>
      <div class="modal-footer">
        <button type="button" class="btn" @click="emit('close')">取消</button>
        <button type="button" class="btn btn-primary" :disabled="submitting" @click="onSubmitSearchFeedback">
          <Send :size="13" />
          <span>{{ submitting ? '提交中…' : '提交反馈' }}</span>
        </button>
      </div>
    </div>

    <!-- 翻译错误反馈 -->
    <div v-else-if="activeModal === 'translation-feedback' && feedbackRow" class="modal-card modal-sm" role="dialog" aria-modal="true" aria-label="反馈词条翻译有误">
      <div class="modal-header">
        <div>
          <h3 class="modal-title">反馈词条翻译有误</h3>
          <p class="modal-subtitle" style="font-family: var(--font-mono);">{{ feedbackRow.tag }}</p>
        </div>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')"><X :size="16" /></button>
      </div>
      <div class="modal-body" style="display: flex; flex-direction: column; gap: 10px;">
        <div style="font-size: 12px; color: var(--muted);">
          当前中文含义：<strong>{{ feedbackRow.cn_name || '（空）' }}</strong>
        </div>
        <div>
          <label style="display: block; font-size: 12px; font-weight: 600; margin-bottom: 4px;">建议更准确的中文译名</label>
          <input v-model="transSuggested" class="field-input" placeholder="例如：洛琪希、袜子、双手叉腰" />
        </div>
        <div>
          <label style="display: block; font-size: 12px; font-weight: 600; margin-bottom: 4px;">补充说明（可选）</label>
          <textarea v-model="transDetails" class="field-textarea" rows="3" placeholder="可选：补充语境或错误原因" />
        </div>
        <p style="margin: 0; font-size: 11.5px; color: var(--muted);">
          {{ store.uiText.value?.dialogs?.translation_feedback_privacy }}
        </p>
      </div>
      <div class="modal-footer">
        <button type="button" class="btn" @click="emit('close')">取消</button>
        <button type="button" class="btn btn-primary" :disabled="submitting" @click="onSubmitTranslationFeedback">
          <Send :size="13" />
          <span>{{ submitting ? '提交中…' : '提交纠错' }}</span>
        </button>
      </div>
    </div>
  </div>
  </Transition>
</template>
