<script setup>
import { computed, ref, watch } from 'vue'
import {
  Copy,
  MessageSquareWarning,
  Flag,
  ExternalLink,
  ArrowUpDown,
  ChevronLeft,
  ChevronRight,
  SearchX,
} from 'lucide-vue-next'
import { danbooruWikiUrl } from '../lib/workspace.js'

const props = defineProps({
  store: { type: Object, required: true },
})

const emit = defineEmits([
  'open-search-feedback',
  'open-translation-feedback',
  'show-wiki',
  'hide-wiki',
])

const sortKey = ref('')
const sortDir = ref('desc')
const currentPage = ref(1)

watch(
  () => [props.store.filteredResults.value.length, props.store.activeSourceFilter.value, props.store.config.rows_per_page],
  () => {
    currentPage.value = 1
  }
)

function toggleSort(key) {
  if (sortKey.value === key) {
    if (sortDir.value === 'desc') sortDir.value = 'asc'
    else sortKey.value = ''
  } else {
    sortKey.value = key
    sortDir.value = key === 'tag' ? 'asc' : 'desc'
  }
}

const sortedRows = computed(() => {
  const rows = [...props.store.filteredResults.value]
  if (!sortKey.value) return rows
  const key = sortKey.value
  const dir = sortDir.value === 'asc' ? 1 : -1
  return rows.sort((a, b) => {
    const va = a[key]
    const vb = b[key]
    if (typeof va === 'number' && typeof vb === 'number') return (va - vb) * dir
    return String(va ?? '').localeCompare(String(vb ?? '')) * dir
  })
})

const totalPages = computed(() => {
  const perPage = props.store.config.rows_per_page
  if (!perPage || perPage <= 0) return 1
  return Math.max(1, Math.ceil(sortedRows.value.length / perPage))
})

const pagedRows = computed(() => {
  const perPage = props.store.config.rows_per_page
  if (!perPage || perPage <= 0) return sortedRows.value
  const start = (currentPage.value - 1) * perPage
  return sortedRows.value.slice(start, start + perPage)
})

function onConceptClick(cov) {
  if (cov.status === 'uncovered') {
    props.store.performSearch(cov.segment)
    return
  }
  if (props.store.activeSourceFilter.value === cov.segment) {
    props.store.activeSourceFilter.value = ''
  } else {
    props.store.activeSourceFilter.value = cov.segment
  }
}

function onRowToggle(row) {
  if (row._nsfw_blocked) return
  const isArt = row.category === 'Artist' || row.layer === 'artist'
  props.store.toggleTag(row.tag, {
    cn_name: row.cn_name,
    origin: isArt ? 'artist_search' : 'semantic_search',
    source: row.source || props.store.lastSearchQuery.value,
    wiki: row.wiki || '',
  })
}

function scoreTierClass(score) {
  const n = Number(score || 0)
  if (n >= 0.65) return 'high'
  if (n >= 0.5) return 'mid'
  return 'low'
}

function rowCategoryClass(row) {
  if (row.layer === 'artist' || row.category === 'Artist') return 'row-cat-Artist'
  if (row.category === 'General') return 'row-cat-General'
  if (row.category === 'Character') return 'row-cat-Character'
  if (row.category === 'Copyright') return 'row-cat-Copyright'
  return ''
}

function onRowHover(e, row) {
  if (row._nsfw_blocked) return
  const wiki = row.wiki || (row.artist_top_tags?.length ? `常见标签：${row.artist_top_tags.slice(0, 8).join('、')}` : '')
  if (!wiki) return
  emit('show-wiki', {
    event: e,
    title: row.tag,
    cnName: row.cn_name,
    wiki,
  })
}
</script>

<template>
  <section class="surface-box" aria-label="搜索结果">
    <!-- 查询理解 / 概念覆盖 -->
    <Transition name="panel-slide">
      <div v-if="store.conceptCoverage.value.length" class="coverage-bar">
        <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;">
          <span class="section-heading" style="font-size: 13px;">查询理解与概念覆盖</span>
          <span style="font-size: 11px; color: var(--muted);">
            绿=已选 · 黄=有候选未选（点击筛选） · 红=未覆盖（点击补搜）
          </span>
        </div>
        <div class="coverage-chips">
          <button
            type="button"
            class="cov-chip all"
            :class="{ active: !store.activeSourceFilter.value }"
            @click="store.activeSourceFilter.value = ''"
          >
            全部结果 ({{ store.results.value.length }})
          </button>
          <button
            v-for="cov in store.conceptCoverage.value"
            :key="cov.segment"
            type="button"
            class="cov-chip"
            :class="[cov.status, { active: store.activeSourceFilter.value === cov.segment }]"
            :title="cov.status === 'uncovered' ? '当前未覆盖，点击沿用参数补充搜索（保留已选）' : `命中 ${cov.candidates.length} 个候选，已选 ${cov.selectedCandidates.length} 个`"
            @click="onConceptClick(cov)"
          >
            <span>{{ cov.segment }}</span>
            <span v-if="cov.status !== 'uncovered'" style="opacity: 0.8;">
              {{ cov.selectedCandidates.length }}/{{ cov.candidates.length }}
            </span>
            <span v-else>+ 补搜</span>
          </button>
        </div>
      </div>
    </Transition>

    <!-- 结果表顶栏 -->
    <div class="panel-header">
      <div style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
        <h2 class="section-heading">
          搜索结果
          <span class="meta-num">{{ sortedRows.length }}</span>
        </h2>
        <span v-if="store.lastSearchTimeMs.value > 0" style="font-size: 12px; color: var(--muted); font-family: var(--font-mono);">
          {{ store.lastSearchTimeMs.value }} ms
        </span>
        <div class="cat-legend hide-sm" aria-label="行底色分类图例">
          <span class="cat-legend-item"><i class="cat-swatch general" />通用</span>
          <span class="cat-legend-item"><i class="cat-swatch character" />角色</span>
          <span class="cat-legend-item"><i class="cat-swatch copyright" />作品</span>
          <span class="cat-legend-item"><i class="cat-swatch artist" />画师</span>
        </div>
      </div>

      <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap;">
        <button
          type="button"
          class="btn btn-sm"
          :disabled="!sortedRows.length"
          @click="store.copyAllResults()"
        >
          <Copy :size="13" />
          <span>复制全部</span>
        </button>
        <button
          type="button"
          class="btn btn-sm"
          :disabled="!(store.lastSearchQuery.value || store.query.value).trim()"
          title="检索效果不理想？提交反馈帮助改进引擎"
          @click="emit('open-search-feedback')"
        >
          <MessageSquareWarning :size="13" />
          <span>没搜到？</span>
        </button>
      </div>
    </div>

    <!-- 空态 -->
    <div v-if="!sortedRows.length" class="empty-state">
      <SearchX :size="32" style="opacity: 0.45;" />
      <div style="font-weight: 600; color: var(--section-heading);">
        {{ store.lastSearchQuery.value ? '没有找到符合当前筛选条件的标签' : '输入一段中文或英文描述开始搜索' }}
      </div>
      <div style="font-size: 12px;">
        {{ store.lastSearchQuery.value ? '尝试放宽类别/检索层、调高 Top K，或点击右上角「没搜到？」反馈。' : '例如：「白色水手服的少女在雨中奔跑」「命运石之门的助手」「赛博朋克 霓虹灯 雨夜」' }}
      </div>
    </div>

    <!-- 表格主体 -->
    <template v-else>
      <div :key="`${store.searchGeneration.value}-${store.activeSourceFilter.value}-${currentPage}`" class="table-wrap motion-content-reveal">
        <table class="result-table">
          <thead>
            <tr>
              <th style="width: 36px; text-align: center;">选</th>
              <th class="sortable" @click="toggleSort('tag')">
                匹配标签 <ArrowUpDown :size="11" style="vertical-align: -1px;" />
              </th>
              <th>含义</th>
              <th class="sortable hide-sm" style="width: 66px; text-align: center;" @click="toggleSort('nsfw')">
                分级
              </th>
              <th class="sortable" style="width: 78px;" @click="toggleSort('final_score')">
                综合分 <ArrowUpDown :size="11" style="vertical-align: -1px;" />
              </th>
              <th v-if="store.config.sw_semantic" class="sortable hide-sm" style="width: 72px;" @click="toggleSort('semantic_score')">
                语义分
              </th>
              <th class="sortable hide-sm" style="width: 78px;" @click="toggleSort('count')">
                热度 <ArrowUpDown :size="11" style="vertical-align: -1px;" />
              </th>
              <th v-if="store.config.sw_layer" class="hide-sm">匹配层</th>
              <th v-if="store.config.sw_source" class="hide-sm">匹配来源</th>
              <th class="hide-sm">推荐原因</th>
              <th style="width: 34px;"></th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="row in pagedRows"
              :key="`${row.category}-${row.tag}`"
              :class="[
                rowCategoryClass(row),
                {
                  'is-selected': store.selectedTagSet.value.has(row.tag),
                  'is-blocked': row._nsfw_blocked,
                },
              ]"
              @mouseenter="onRowHover($event, row)"
              @mouseleave="emit('hide-wiki')"
            >
              <td style="text-align: center;">
                <input
                  type="checkbox"
                  :checked="store.selectedTagSet.value.has(row.tag)"
                  :disabled="row._nsfw_blocked"
                  style="accent-color: var(--primary); width: 15px; height: 15px; cursor: pointer;"
                  @change="onRowToggle(row)"
                />
              </td>

              <td :class="{ 'nsfw-blur': row._nsfw_blocked }">
                <div class="tag-cell">
                  <div class="tag-line">
                    <a
                      :href="danbooruWikiUrl(row.tag)"
                      target="_blank"
                      rel="noopener noreferrer"
                      class="tag-link"
                      @click.stop
                    >
                      <span>{{ row.tag }}</span>
                      <ExternalLink :size="11" style="opacity: 0.65;" />
                    </a>
                    <span v-if="row.alias_from" class="alias-pill" :title="`由废弃标签 ${row.alias_from} 规范化`">
                      Alias
                    </span>
                  </div>
                  <div v-if="row.artist_top_tags?.length" class="artist-tags-wrap">
                    <span v-for="t in row.artist_top_tags.slice(0, 4)" :key="t" class="mini-tag">
                      {{ t }}
                    </span>
                  </div>
                </div>
              </td>

              <td :class="{ 'nsfw-blur': row._nsfw_blocked }" style="max-width: 240px;">
                {{ row.cn_name }}
              </td>

              <td class="hide-sm" style="text-align: center;">
                <span v-if="row.nsfw === '1'" class="nsfw-label adult">NSFW</span>
                <span v-else class="nsfw-label safe">SFW</span>
              </td>

              <td>
                <span class="score-num" :class="scoreTierClass(row.final_score)">
                  {{ Number(row.final_score || 0).toFixed(3) }}
                </span>
              </td>

              <td v-if="store.config.sw_semantic" class="num-cell hide-sm">
                {{ Number(row.semantic_score || 0).toFixed(3) }}
              </td>

              <td class="num-cell hide-sm">
                {{ Number(row.count || 0).toLocaleString() }}
              </td>

              <td v-if="store.config.sw_layer" class="hide-sm" style="font-size: 12px; color: var(--muted);">
                {{ row.layer }}
              </td>

              <td v-if="store.config.sw_source" class="hide-sm" style="font-size: 12px; color: var(--muted);">
                {{ row.source }}
              </td>

              <td class="reason-cell hide-sm">
                {{ row.reason }}
              </td>

              <td style="text-align: center;">
                <button
                  v-if="!row._nsfw_blocked && row.category !== 'Artist'"
                  type="button"
                  class="btn btn-ghost btn-sm btn-icon row-action-btn"
                  title="反馈此词条中文翻译有误"
                  @click.stop="emit('open-translation-feedback', row)"
                >
                  <Flag :size="13" />
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- 分页 -->
      <div class="pagination-bar">
        <div style="display: flex; align-items: center; gap: 8px;">
          <span>每页</span>
          <select
            v-model.number="store.config.rows_per_page"
            class="field-select"
            style="width: auto; padding: 3px 8px; height: 28px;"
            @change="store.persistConfig()"
          >
            <option :value="10">10</option>
            <option :value="15">15</option>
            <option :value="25">25</option>
            <option :value="50">50</option>
            <option :value="0">全部</option>
          </select>
          <span>条 · 共 {{ sortedRows.length }} 条</span>
        </div>

        <div v-if="totalPages > 1" style="display: flex; align-items: center; gap: 6px;">
          <button
            type="button"
            class="btn btn-sm btn-icon"
            :disabled="currentPage <= 1"
            @click="currentPage--"
          >
            <ChevronLeft :size="14" />
          </button>
          <span style="font-family: var(--font-mono);">{{ currentPage }} / {{ totalPages }}</span>
          <button
            type="button"
            class="btn btn-sm btn-icon"
            :disabled="currentPage >= totalPages"
            @click="currentPage++"
          >
            <ChevronRight :size="14" />
          </button>
        </div>
      </div>
    </template>
  </section>
</template>
