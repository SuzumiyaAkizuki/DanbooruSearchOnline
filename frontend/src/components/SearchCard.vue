<script setup>
import { ref } from 'vue'
import {
  Search,
  SlidersHorizontal,
  X,
  Sparkles,
  ShieldAlert,
  ChevronDown,
  ChevronUp,
  Loader2,
} from 'lucide-vue-next'
import { DEFAULT_CATEGORIES, DEFAULT_LAYERS } from '../lib/workspace.js'

const props = defineProps({
  store: { type: Object, required: true },
})

const showAdvanced = ref(false)
const modeOrder = ['完整场景', '精确查词', '概念扩展', '描述查词', '自定义']
const layerLabels = {
  英文: '英文标签',
  中文扩展词: '中文别名',
  释义: '词条释义',
  中文核心词: '中文主词',
  artist: '画师名',
}
const catLabels = {
  General: '通用',
  Character: '角色',
  Copyright: '作品',
}
const groupModeLabels = {
  off: '默认',
  diverse: '同类去重',
  expand: '补充同类',
}

function onKeydown(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    props.store.performSearch()
  }
}

function toggleLayer(layer) {
  props.store.config.selected_layers[layer] = !props.store.config.selected_layers[layer]
  const anyOn = DEFAULT_LAYERS.some((l) => props.store.config.selected_layers[l])
  if (!anyOn) props.store.config.selected_layers[layer] = true
  props.store.persistConfig()
}

function toggleCat(cat) {
  props.store.config.selected_cats[cat] = !props.store.config.selected_cats[cat]
  const anyOn = DEFAULT_CATEGORIES.some((c) => props.store.config.selected_cats[c])
  if (!anyOn) props.store.config.selected_cats[cat] = true
  props.store.persistConfig()
}

function onNsfwChange() {
  props.store.persistConfig()
  if (props.store.workspace.value.selected.length) {
    props.store.scheduleRecommendations(true)
  }
}
</script>

<template>
  <section class="surface-box search-section" aria-label="标签搜索">
    <div class="search-stage-head">
      <h2 class="search-stage-title">描述想要的画面，找到准确的标签与画师</h2>
      <div class="palette-marks" aria-hidden="true">
        <i class="pm-general" />
        <i class="pm-character" />
        <i class="pm-copyright" />
        <i class="pm-artist" />
      </div>
    </div>

    <div class="search-input-row">
      <div class="search-textarea-wrap">
        <textarea
          v-model="store.query.value"
          class="search-textarea"
          rows="3"
          placeholder="描述人物、服饰、场景或画风，中英文都可以；多个想法可用空格或逗号隔开，按 Enter 搜索"
          @keydown="onKeydown"
        />
        <button
          v-if="store.query.value"
          type="button"
          class="search-clear-btn"
          title="清空输入"
          @click="store.query.value = ''"
        >
          <X :size="16" />
        </button>
      </div>
      <button
        type="button"
        class="btn btn-primary search-submit-btn"
        :disabled="store.searching.value || !store.status.ready"
        @click="store.performSearch()"
      >
        <Loader2 v-if="store.searching.value" :size="18" class="spin" />
        <Search v-else :size="18" />
        <span>{{ store.searching.value ? '搜索中…' : '开始搜索' }}</span>
      </button>
    </div>

    <div class="search-controls-bar">
      <div class="mode-tabs" role="tablist" aria-label="搜索模式">
        <button
          v-for="mode in modeOrder"
          :key="mode"
          type="button"
          class="mode-tab"
          :class="{ active: store.config.search_mode === mode }"
          @click="mode === '自定义' ? (store.config.search_mode = '自定义', store.persistConfig()) : store.applySearchModePreset(mode)"
        >
          {{ mode }}
        </button>
      </div>

      <div class="quick-toggles">
        <label class="toggle-label" title="自动将长句子拆成多个画面要素分别查找">
          <input
            v-model="store.config.use_segmentation"
            type="checkbox"
            @change="store.markCustomMode()"
          />
          <Sparkles :size="15" />
          <span>智能分词</span>
        </label>

        <label
          class="toggle-label"
          :class="{ disabled: !store.nsfwAllowed.value }"
          :title="store.nsfwAllowed.value ? '关闭时自动遮挡成人向标签，开启后立即显示' : '当前平台已禁用 NSFW 显示'"
        >
          <input
            v-model="store.config.show_nsfw"
            type="checkbox"
            :disabled="!store.nsfwAllowed.value"
            @change="onNsfwChange"
          />
          <ShieldAlert :size="15" />
          <span>显示 NSFW</span>
        </label>

        <button
          type="button"
          class="btn btn-sm"
          :class="{ 'btn-accent': showAdvanced }"
          @click="showAdvanced = !showAdvanced"
        >
          <SlidersHorizontal :size="14" />
          <span>高级设置</span>
          <ChevronUp v-if="showAdvanced" :size="14" />
          <ChevronDown v-else :size="14" />
        </button>
      </div>
    </div>

    <Transition name="panel-slide">
      <div v-if="showAdvanced" class="advanced-panel">
      <div class="adv-field">
        <div class="adv-label">
          <span>每个词条返回数量</span>
          <span class="adv-value">{{ store.config.top_k }}</span>
        </div>
        <input
          v-model.number="store.config.top_k"
          class="adv-range"
          type="range"
          min="1"
          max="200"
          step="1"
          @input="store.markCustomMode()"
        />
      </div>

      <div class="adv-field">
        <div class="adv-label">
          <span>总结果上限</span>
          <span class="adv-value">{{ store.config.limit }}</span>
        </div>
        <input
          v-model.number="store.config.limit"
          class="adv-range"
          type="range"
          min="10"
          max="300"
          step="5"
          @input="store.markCustomMode()"
        />
      </div>

      <div class="adv-field">
        <div class="adv-label">
          <span>热门优先程度</span>
          <span class="adv-value">{{ store.config.popularity_weight.toFixed(2) }}</span>
        </div>
        <input
          v-model.number="store.config.popularity_weight"
          class="adv-range"
          type="range"
          min="0"
          max="1"
          step="0.05"
          @input="store.persistConfig()"
        />
      </div>

      <div class="adv-field">
        <div class="adv-label">
          <span>同类结果整理</span>
          <span class="adv-value">{{ groupModeLabels[store.config.group_mode] || store.config.group_mode }}</span>
        </div>
        <div style="display: flex; gap: 8px; align-items: center;">
          <select
            v-model="store.config.group_mode"
            class="field-select"
            @change="store.persistConfig()"
          >
            <option value="off">默认</option>
            <option value="diverse">同类去重，结果更多样</option>
            <option value="expand">自动补充同类标签</option>
          </select>
          <input
            v-if="store.config.group_mode === 'diverse'"
            v-model.number="store.config.max_per_group"
            type="number"
            min="1"
            max="10"
            class="field-input"
            style="width: 72px;"
            title="每组最多保留条数"
            @change="store.persistConfig()"
          />
        </div>
      </div>

      <div class="adv-field">
        <div class="adv-label"><span>匹配范围</span></div>
        <div class="adv-checks">
          <label v-for="layer in DEFAULT_LAYERS" :key="layer" class="toggle-label" style="font-size: 13.5px;">
            <input
              type="checkbox"
              :checked="store.config.selected_layers[layer]"
              @change="toggleLayer(layer)"
            />
            <span>{{ layerLabels[layer] || layer }}</span>
          </label>
        </div>
      </div>

      <div class="adv-field">
        <div class="adv-label"><span>标签类型</span></div>
        <div class="adv-checks">
          <label v-for="cat in DEFAULT_CATEGORIES" :key="cat" class="toggle-label" style="font-size: 13.5px;">
            <input
              type="checkbox"
              :checked="store.config.selected_cats[cat]"
              @change="toggleCat(cat)"
            />
            <span>{{ catLabels[cat] || cat }}</span>
          </label>
        </div>
      </div>

      <div class="adv-field">
        <div class="adv-label"><span>列表附加信息</span></div>
        <div class="adv-checks">
          <label class="toggle-label" style="font-size: 13.5px;">
            <input v-model="store.config.sw_semantic" type="checkbox" @change="store.persistConfig()" />
            <span>语义相关度</span>
          </label>
          <label class="toggle-label" style="font-size: 13.5px;">
            <input v-model="store.config.sw_layer" type="checkbox" @change="store.persistConfig()" />
            <span>命中方式</span>
          </label>
          <label class="toggle-label" style="font-size: 13.5px;">
            <input v-model="store.config.sw_source" type="checkbox" @change="store.persistConfig()" />
            <span>对应输入</span>
          </label>
        </div>
      </div>
    </div>
    </Transition>
  </section>
</template>

<style scoped>
.spin {
  animation: spin 1s linear infinite;
}
@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}
</style>
