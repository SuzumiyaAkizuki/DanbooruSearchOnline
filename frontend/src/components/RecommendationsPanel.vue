<script setup>
import { computed, reactive, ref, watch } from 'vue'
import {
  RefreshCw,
  ChevronLeft,
  ChevronRight,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Palette,
  Network,
  Layers,
} from 'lucide-vue-next'
import { cnShortName, danbooruWikiUrl } from '../lib/workspace.js'

const props = defineProps({
  store: { type: Object, required: true },
})

const emit = defineEmits(['show-wiki', 'hide-wiki'])

const activeTab = ref('related')
const relatedPage = ref(1)
const relatedDir = ref('page-next')
const artistPage = ref(1)
const artistDir = ref('page-next')
const expandedGroups = reactive({})
const groupVisibleLimits = reactive({})

watch(
  () => props.store.relatedList.value,
  () => {
    relatedPage.value = 1
  }
)
watch(
  () => props.store.artistList.value,
  () => {
    artistPage.value = 1
  }
)

const relatedPageSize = computed(() => props.store.constants.value.related_rec_page_size || 10)
const artistPageSize = computed(() => props.store.constants.value.artist_rec_page_size || 8)
const defaultGroupLimit = computed(() => props.store.constants.value.group_render_tag_limit || 80)

const relatedTotalPages = computed(() =>
  Math.max(1, Math.ceil(props.store.relatedList.value.length / relatedPageSize.value))
)
const pagedRelated = computed(() => {
  const start = (relatedPage.value - 1) * relatedPageSize.value
  return props.store.relatedList.value.slice(start, start + relatedPageSize.value)
})

const artistTotalPages = computed(() =>
  Math.max(1, Math.ceil(props.store.artistList.value.length / artistPageSize.value))
)
const pagedArtists = computed(() => {
  const start = (artistPage.value - 1) * artistPageSize.value
  return props.store.artistList.value.slice(start, start + artistPageSize.value)
})

const isCurrentTabDirty = computed(() => {
  if (activeTab.value === 'related') return props.store.relatedDirty.value
  if (activeTab.value === 'groups') return props.store.groupDirty.value
  return false
})

function stepRelatedPage(delta) {
  const next = relatedPage.value + delta
  if (next < 1 || next > relatedTotalPages.value) return
  relatedDir.value = delta > 0 ? 'page-next' : 'page-prev'
  relatedPage.value = next
}

function stepArtistPage(delta) {
  const next = artistPage.value + delta
  if (next < 1 || next > artistTotalPages.value) return
  artistDir.value = delta > 0 ? 'page-next' : 'page-prev'
  artistPage.value = next
}

function rowCatClass(cat) {
  if (cat === 'General') return 'row-cat-General'
  if (cat === 'Character') return 'row-cat-Character'
  if (cat === 'Copyright') return 'row-cat-Copyright'
  if (cat === 'Artist') return 'row-cat-Artist'
  return ''
}

function toggleRelated(item) {
  props.store.toggleTag(item.tag, {
    cn_name: item.cn_name,
    origin: 'related_recommendation',
    source: (item.sources || []).slice(0, 3).join('、'),
    wiki: item.wiki || '',
  })
}

function toggleArtist(item) {
  props.store.toggleTag(item.artist, {
    cn_name: '画师标签',
    origin: 'artist_recommendation',
    source: (item.sources || []).slice(0, 3).join('、'),
    wiki: item.top_tags?.length ? `常见标签：${item.top_tags.join('、')}` : '',
  })
}

function toggleGroupTag(group, t) {
  props.store.toggleTag(t.tag, {
    cn_name: t.cn_name,
    origin: 'tag_group',
    source: group.group_cn_name || group.group,
    wiki: t.wiki || '',
  })
}

function toggleGroupExpand(groupName) {
  expandedGroups[groupName] = !expandedGroups[groupName]
}

function visibleTagsForGroup(group) {
  const limit = groupVisibleLimits[group.group] || defaultGroupLimit.value
  return (group.tags || []).slice(0, limit)
}

function formatCompactCount(count) {
  const n = Number(count || 0)
  if (n <= 0) return ''
  if (n >= 10000) return `${Math.round(n / 1000)}k`
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`
  return String(n)
}

function showMoreGroupTags(group) {
  const cur = groupVisibleLimits[group.group] || defaultGroupLimit.value
  groupVisibleLimits[group.group] = cur + defaultGroupLimit.value
}

function onManualRefresh() {
  if (activeTab.value === 'groups') {
    props.store.manualRefreshRecommendations(['group'])
  } else {
    props.store.manualRefreshRecommendations(['related', 'artist', 'group'])
  }
}
</script>

<template>
  <aside class="surface-box" aria-label="共现与画师推荐">
    <div class="rec-tabs">
      <button
        type="button"
        class="rec-tab"
        :class="{ active: activeTab === 'related' }"
        @click="activeTab = 'related'"
      >
        <Network :size="13" />
        <span>关联推荐</span>
        <span class="meta-num">{{ store.relatedList.value.length }}</span>
      </button>

      <button
        type="button"
        class="rec-tab"
        :class="{ active: activeTab === 'artists' }"
        @click="activeTab = 'artists'"
      >
        <Palette :size="13" />
        <span>擅长画师</span>
        <span class="meta-num">{{ store.artistList.value.length }}</span>
      </button>

      <button
        type="button"
        class="rec-tab"
        :class="{ active: activeTab === 'groups' }"
        @click="activeTab = 'groups'"
      >
        <Layers :size="13" />
        <span>同类标签</span>
        <span class="meta-num">{{ store.groupList.value.length }}</span>
      </button>
    </div>

    <!-- 手动刷新提示工具栏（勾选关联推荐后列表保持稳定，由用户主动决定何时刷新） -->
    <div v-if="store.workspace.value.selected.length" class="rec-toolbar">
      <span v-if="activeTab === 'related'">
        {{ store.relatedDirty.value ? '已选标签有变更，当前列表已保持稳定' : '勾选关联标签不会打乱列表，需更新请手动刷新' }}
      </span>
      <span v-else-if="activeTab === 'artists'">
        根据当前已选视觉标签实时推荐画师
      </span>
      <span v-else>
        {{ store.groupDirty.value ? '已选标签有变更，可点击刷新同类标签' : '基于已选标签的 Tag Group 扩展' }}
      </span>

      <button
        type="button"
        class="btn btn-sm"
        :class="{ 'refresh-btn-dirty': isCurrentTabDirty }"
        :disabled="store.recLoading.value"
        title="根据当前最新已选标签手动刷新推荐"
        @click="onManualRefresh"
      >
        <span v-if="isCurrentTabDirty && !store.recLoading.value" class="dirty-dot" />
        <RefreshCw :size="12" :class="{ spin: store.recLoading.value }" />
        <span>{{ isCurrentTabDirty ? '根据已选刷新' : '刷新推荐' }}</span>
      </button>
    </div>

    <!-- 未选标签提示 -->
    <div v-if="!store.workspace.value.selected.length" class="empty-state">
      <Network :size="28" style="opacity: 0.4;" />
      <div style="font-weight: 600; color: var(--section-heading);">勾选任意标签自动触发推荐</div>
      <div style="font-size: 12px;">
        基于 Danbooru 共现矩阵补充常见搭配标签、同类标签组与擅长画师。
      </div>
    </div>

    <Transition v-else name="tab-fade" mode="out-in">
      <!-- Tab 1: 关联推荐 -->
      <div v-if="activeTab === 'related'" key="tab-related">
        <div v-if="!store.relatedList.value.length" class="empty-state">
          <div>{{ store.recLoading.value ? '正在计算共现推荐…' : '暂无共现关联标签' }}</div>
        </div>
        <template v-else>
          <Transition :name="relatedDir" mode="out-in">
            <div :key="`rel-p-${relatedPage}`" class="rec-list">
              <div
                v-for="item in pagedRelated"
                :key="item.tag"
                class="rec-item"
                :class="[rowCatClass(item.category), { 'is-selected': store.selectedTagSet.value.has(item.tag) }]"
                @click="toggleRelated(item)"
                @mouseenter="item.wiki && emit('show-wiki', { event: $event, title: item.tag, cnName: item.cn_name, wiki: item.wiki })"
                @mouseleave="emit('hide-wiki')"
              >
                <input
                  type="checkbox"
                  :checked="store.selectedTagSet.value.has(item.tag)"
                  style="margin-top: 3px; accent-color: var(--primary); cursor: pointer;"
                  @click.stop
                  @change="toggleRelated(item)"
                />
                <div class="rec-body">
                  <div class="rec-top">
                    <span class="tag-line">
                      <a
                        :href="danbooruWikiUrl(item.tag)"
                        target="_blank"
                        rel="noopener noreferrer"
                        class="tag-link"
                        @click.stop
                      >
                        {{ item.tag }}
                      </a>
                    </span>
                    <span class="num-cell" style="color: var(--green); font-weight: 700;">
                      +{{ Math.round((item.cooc_score || 0) * 100) }}%
                    </span>
                  </div>
                  <div class="rec-sub">
                    <span v-if="item.cn_name" style="color: var(--text);">{{ cnShortName(item.cn_name) }}</span>
                    <span>共现 {{ Number(item.cooc_count || 0).toLocaleString() }}</span>
                  </div>
                  <div style="font-size: 11px; color: var(--subtle); margin-top: 2px;">
                    {{ item.reason }}
                  </div>
                </div>
              </div>
            </div>
          </Transition>

          <div v-if="relatedTotalPages > 1" class="pagination-bar">
            <span>共 {{ store.relatedList.value.length }} 条</span>
            <div style="display: flex; align-items: center; gap: 6px;">
              <button type="button" class="btn btn-sm btn-icon" :disabled="relatedPage <= 1" @click="stepRelatedPage(-1)">
                <ChevronLeft :size="14" />
              </button>
              <span style="font-family: var(--font-mono);">{{ relatedPage }} / {{ relatedTotalPages }}</span>
              <button type="button" class="btn btn-sm btn-icon" :disabled="relatedPage >= relatedTotalPages" @click="stepRelatedPage(1)">
                <ChevronRight :size="14" />
              </button>
            </div>
          </div>
        </template>
      </div>

      <!-- Tab 2: 推荐擅长画师 -->
      <div v-else-if="activeTab === 'artists'" key="tab-artists">
        <div v-if="!store.artistList.value.length" class="empty-state">
          <div>{{ store.recLoading.value ? '正在匹配擅长画师…' : '当前已选标签暂无画师推荐' }}</div>
        </div>
        <template v-else>
          <Transition :name="artistDir" mode="out-in">
            <div :key="`art-p-${artistPage}`" class="rec-list">
              <div
                v-for="item in pagedArtists"
                :key="item.artist"
                class="rec-item"
                :class="{ 'is-selected': store.selectedTagSet.value.has(item.artist) }"
                @click="toggleArtist(item)"
              >
                <input
                  type="checkbox"
                  :checked="store.selectedTagSet.value.has(item.artist)"
                  style="margin-top: 3px; accent-color: var(--pink); cursor: pointer;"
                  @click.stop
                  @change="toggleArtist(item)"
                />
                <div class="rec-body">
                  <div class="rec-top">
                    <a
                      :href="danbooruWikiUrl(item.artist)"
                      target="_blank"
                      rel="noopener noreferrer"
                      class="tag-link"
                      style="color: var(--pink);"
                      @click.stop
                    >
                      <span>{{ store.workspace.value.prompt_format === 'anima' ? '@' + item.artist : item.artist }}</span>
                      <ExternalLink :size="11" style="opacity: 0.6;" />
                    </a>
                    <span class="num-cell" style="color: var(--pink); font-weight: 700;">
                      {{ Number(item.score || 0).toFixed(2) }}
                    </span>
                  </div>
                  <div class="rec-sub">
                    <span>作品 {{ Number(item.post_count || 0).toLocaleString() }}</span>
                    <span>共现 {{ Number(item.cooc_count || 0).toLocaleString() }}</span>
                    <span>命中 {{ item.hit_count }} 词</span>
                  </div>
                  <div v-if="item.top_tags?.length" class="artist-tags-wrap">
                    <span v-for="t in item.top_tags.slice(0, 6)" :key="t" class="mini-tag">
                      {{ t }}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </Transition>

          <div v-if="artistTotalPages > 1" class="pagination-bar">
            <span>共 {{ store.artistList.value.length }} 位画师</span>
            <div style="display: flex; align-items: center; gap: 6px;">
              <button type="button" class="btn btn-sm btn-icon" :disabled="artistPage <= 1" @click="stepArtistPage(-1)">
                <ChevronLeft :size="14" />
              </button>
              <span style="font-family: var(--font-mono);">{{ artistPage }} / {{ artistTotalPages }}</span>
              <button type="button" class="btn btn-sm btn-icon" :disabled="artistPage >= artistTotalPages" @click="stepArtistPage(1)">
                <ChevronRight :size="14" />
              </button>
            </div>
          </div>
        </template>
      </div>

      <!-- Tab 3: 同类标签（Tag Groups） -->
      <div v-else key="tab-groups">
        <div v-if="!store.groupList.value.length" class="empty-state">
          <div>{{ store.recLoading.value ? '正在查找同类标签组…' : '当前已选标签暂无匹配的标签组' }}</div>
        </div>
        <div v-else>
          <div v-for="group in store.groupList.value" :key="group.group" class="group-block">
            <button type="button" class="group-header" @click="toggleGroupExpand(group.group)">
              <span>
                {{ group.group_cn_name || group.group }}
                <span style="font-size: 11px; color: var(--muted); font-weight: 400; margin-left: 6px;">
                  ({{ (group.tags || []).length }} 词 · 命中 {{ (group.sources || []).join('、') }})
                </span>
              </span>
              <ChevronUp v-if="expandedGroups[group.group]" :size="15" />
              <ChevronDown v-else :size="15" />
            </button>

            <Transition name="panel-slide">
              <div v-if="expandedGroups[group.group]" class="group-tags-grid">
                <div
                  v-for="t in visibleTagsForGroup(group)"
                  :key="t.tag"
                  class="group-matrix-row"
                  :class="[rowCatClass(t.category), { selected: store.selectedTagSet.value.has(t.tag) }]"
                  @click="toggleGroupTag(group, t)"
                  @mouseenter="t.wiki && emit('show-wiki', { event: $event, title: t.tag, cnName: t.cn_name, wiki: t.wiki })"
                  @mouseleave="emit('hide-wiki')"
                >
                  <input
                    type="checkbox"
                    :checked="store.selectedTagSet.value.has(t.tag)"
                    style="accent-color: var(--primary); cursor: pointer; flex-shrink: 0;"
                    @click.stop
                    @change="toggleGroupTag(group, t)"
                  />
                  <div class="group-matrix-body">
                    <a
                      :href="danbooruWikiUrl(t.tag)"
                      target="_blank"
                      rel="noopener noreferrer"
                      class="tag-link group-matrix-link"
                      :title="t.tag"
                      @click.stop
                    >
                      {{ t.tag }}
                    </a>
                    <span v-if="cnShortName(t.cn_name)" class="group-matrix-cn">
                      {{ cnShortName(t.cn_name) }}
                    </span>
                  </div>
                  <span v-if="t.post_count > 0" class="group-matrix-count">
                    {{ formatCompactCount(t.post_count) }}
                  </span>
                </div>

                <button
                  v-if="(group.tags || []).length > visibleTagsForGroup(group).length"
                  type="button"
                  class="btn btn-sm btn-ghost group-load-more"
                  @click="showMoreGroupTags(group)"
                >
                  加载更多（剩余 {{ (group.tags || []).length - visibleTagsForGroup(group).length }} 个）
                </button>
              </div>
            </Transition>
          </div>
        </div>
      </div>
    </Transition>
  </aside>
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
