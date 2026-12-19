<template>
  <div class="hardcase-card card">
    <div class="card-body">
      <div class="section-head">
        <div class="section-main">
          <span class="section-num">HC</span>
          <h5 class="section-title">难例回流 · 误标注回写训练集</h5>
        </div>
        <button class="btn btn-sm btn-outline-primary" @click="loadAll">刷新</button>
      </div>

      <p class="hc-intro">
        每张识别都留下了原图。核对模型的原始预测，选对类别写回训练集——只进 train，不动测试集，重复样本自动去重。
      </p>

      <div v-if="message" class="hc-message" :class="{ bad: messageBad }">{{ message }}</div>

      <!-- 统计条 -->
      <div class="hc-stats">
        <article><span>待处理</span><strong>{{ summary.pending ?? '—' }}</strong></article>
        <article><span>判定为误判</span><strong class="warn">{{ summary.misclassified ?? '—' }}</strong></article>
        <article><span>已写回</span><strong class="ok">{{ summary.backfilled ?? '—' }}</strong></article>
        <article><span>已忽略</span><strong>{{ summary.skipped ?? '—' }}</strong></article>
        <article><span>带原图记录</span><strong>{{ summary.total ?? '—' }}</strong></article>
      </div>

      <!-- 数据集概览 -->
      <div class="hc-datasets">
        <span class="hc-datasets-title">训练集现状</span>
        <span v-for="ds in datasets" :key="ds.key" class="hc-ds-pill">
          {{ ds.name }} · {{ sumCounts(ds) }} 张 / {{ ds.classes.length }} 类
        </span>
      </div>

      <!-- 筛选 -->
      <div class="hc-filters">
        <button
          v-for="tab in statusTabs"
          :key="tab.key"
          class="hc-filter"
          :class="{ active: activeStatus === tab.key }"
          @click="switchStatus(tab.key)"
        >{{ tab.label }}<em>{{ statusCount(tab.key) }}</em></button>
        <label class="hc-only-mis">
          <input type="checkbox" v-model="onlyMisclassified" @change="loadCases">
          仅看误判
        </label>
      </div>

      <div v-if="!items.length" class="text-center text-muted py-4">
        当前筛选下没有难例记录
      </div>

      <!-- 难例列表 -->
      <div class="hc-list">
        <div v-for="item in items" :key="item.id" class="hc-row" :class="{ done: item.review_status === 'backfilled' }">
          <div class="hc-thumb-cell">
            <img
              v-if="thumbUrls[item.id]"
              :src="thumbUrls[item.id]"
              class="hc-thumb"
              :alt="`${item.gesture_name} 原图`"
              @click="openPreview(item)"
            >
            <span v-else class="hc-thumb-ph">—</span>
          </div>

          <div class="hc-info">
            <div class="hc-info-line">
              <span class="hc-id">#{{ item.id }}</span>
              <span class="hc-badge" :class="item.is_misclassified ? 'bad' : 'ok'">
                {{ item.is_misclassified ? '误判' : '预测一致' }}
              </span>
              <span v-if="item.review_status === 'backfilled'" class="hc-badge done">已写回</span>
              <span v-else-if="item.review_status === 'skipped'" class="hc-badge skip">已忽略</span>
            </div>
            <div class="hc-predict">
              模型预测 <b>{{ item.predicted_label || item.gesture_name }}</b>
              <span class="hc-sep">→</span>
              当前类别 <b>{{ item.gesture_name }}</b>
              <span class="hc-conf">{{ (item.confidence * 100).toFixed(1) }}%</span>
            </div>
            <div class="hc-meta">{{ item.username || '历史记录' }} · {{ item.model_key || '—' }} · {{ formatTime(item.created_at) }}</div>
          </div>

          <div class="hc-actions">
            <select v-model="selectedLabels[item.id]" class="form-select form-select-sm hc-select" :disabled="busyId === item.id">
              <option v-for="label in labels" :key="label" :value="label">{{ label }}</option>
            </select>
            <button class="btn btn-sm btn-primary" :disabled="busyId === item.id" @click="backfill(item)">写回训练集</button>
            <button v-if="item.review_status === 'backfilled'" class="btn btn-sm btn-outline-secondary" :disabled="busyId === item.id" @click="undo(item)">撤销</button>
            <button v-else class="btn btn-sm btn-outline-secondary" :disabled="busyId === item.id" @click="skip(item)">忽略</button>
          </div>
        </div>
      </div>
    </div>

    <!-- 大图预览 -->
    <div v-if="preview" class="modal-backdrop-custom" @click.self="preview = null"></div>
    <div v-if="preview" class="modal d-block" tabindex="-1" role="dialog">
      <div class="modal-dialog modal-dialog-centered modal-lg"><div class="modal-content">
        <div class="modal-header"><h5 class="modal-title">原图 · {{ preview.gesture_name }}</h5><button class="btn-close" @click="preview = null"></button></div>
        <div class="modal-body text-center">
          <img :src="preview.url" class="hc-preview-img" alt="难例原图">
          <div class="text-muted small mt-2">模型预测 {{ preview.predicted_label || preview.gesture_name }} · 置信度 {{ (preview.confidence * 100).toFixed(1) }}%</div>
        </div>
      </div></div>
    </div>
  </div>
</template>

<script setup>
import { onMounted, onBeforeUnmount, reactive, ref } from 'vue'
import api from '../api'

const summary = ref({})
const datasets = ref([])
const labels = ref([])
const items = ref([])
const activeStatus = ref('pending')
const onlyMisclassified = ref(false)
const message = ref('')
const messageBad = ref(false)
const busyId = ref(null)
const preview = ref(null)

const statusTabs = [
  { key: 'pending', label: '待处理' },
  { key: 'backfilled', label: '已写回' },
  { key: 'skipped', label: '已忽略' },
  { key: 'all', label: '全部' },
]

const thumbUrls = reactive({})
const previewUrls = reactive({})
const selectedLabels = reactive({})
let objectUrls = []

const releaseUrls = () => {
  objectUrls.forEach((url) => URL.revokeObjectURL(url))
  objectUrls = []
  Object.keys(thumbUrls).forEach((key) => delete thumbUrls[key])
  Object.keys(previewUrls).forEach((key) => delete previewUrls[key])
}

const showMessage = (text, bad = false) => {
  message.value = text
  messageBad.value = bad
  setTimeout(() => { message.value = '' }, 3200)
}
const errorText = (error) => error.response?.data?.detail || '操作失败，请重试'
const statusCount = (key) => key === 'all' ? (summary.value.total ?? 0) : (summary.value[key] ?? 0)
const sumCounts = (ds) => (ds.classes || []).reduce((sum, c) => sum + c.count, 0)

const loadThumb = async (record) => {
  if (!record.image_path || thumbUrls[record.id]) return
  try {
    const response = await api.get(`/records/${record.id}/image`, { responseType: 'blob' })
    const url = URL.createObjectURL(response.data)
    objectUrls.push(url)
    thumbUrls[record.id] = url
  } catch (error) {
    console.error(`难例 ${record.id} 原图加载失败:`, error)
  }
}

const loadCases = async () => {
  try {
    const params = { limit: 200 }
    if (activeStatus.value !== 'all') params.status = activeStatus.value
    if (onlyMisclassified.value) params.misclassified = 1
    const { data } = await api.get('/admin/hard-cases', { params })
    summary.value = data.summary
    datasets.value = data.datasets
    labels.value = data.labels
    items.value = data.items
    releaseUrls()
    data.items.forEach(loadThumb)
    data.items.forEach((item) => {
      if (selectedLabels[item.id] === undefined) {
        selectedLabels[item.id] = item.gesture_name
      }
    })
  } catch (error) {
    showMessage(errorText(error), true)
  }
}

const loadAll = () => loadCases()

const switchStatus = (key) => {
  activeStatus.value = key
  loadCases()
}

const ensurePreviewUrl = async (item) => {
  if (!previewUrls[item.id]) {
    const response = await api.get(`/records/${item.id}/image`, { responseType: 'blob' })
    const url = URL.createObjectURL(response.data)
    objectUrls.push(url)
    previewUrls[item.id] = url
  }
  preview.value = { ...item, url: previewUrls[item.id] }
}

const openPreview = (item) => ensurePreviewUrl(item).catch((error) => showMessage(errorText(error), true))

const backfill = async (item) => {
  const label = selectedLabels[item.id] || item.gesture_name
  busyId.value = item.id
  try {
    const { data } = await api.post(`/admin/hard-cases/${item.id}/backfill`, { label })
    showMessage(data.status === 'duplicate'
      ? `${label}：${data.detail}`
      : `已把 #${item.id} 写回训练集（${label}）`)
    await loadCases()
  } catch (error) {
    showMessage(errorText(error), true)
  } finally {
    busyId.value = null
  }
}

const undo = async (item) => {
  busyId.value = item.id
  try {
    const { data } = await api.post(`/admin/hard-cases/${item.id}/undo`)
    showMessage(data.message)
    await loadCases()
  } catch (error) {
    showMessage(errorText(error), true)
  } finally {
    busyId.value = null
  }
}

const skip = async (item) => {
  busyId.value = item.id
  try {
    await api.post(`/admin/hard-cases/${item.id}/skip`, {})
    showMessage(`已忽略 #${item.id}`)
    await loadCases()
  } catch (error) {
    showMessage(errorText(error), true)
  } finally {
    busyId.value = null
  }
}

const formatTime = (value) => (value ? value.replace('T', ' ').slice(0, 19) : '—')

onMounted(loadCases)
onBeforeUnmount(() => { releaseUrls(); preview.value = null })
</script>

<style scoped>
.hc-intro { color: var(--cool); font-size: 13px; margin: 0 0 16px; line-height: 1.7; }
.hc-message { border: 1px solid var(--line); border-left: 3px solid var(--ok); border-radius: 8px; padding: 8px 14px; font-size: 13px; margin-bottom: 14px; }
.hc-message.bad { border-left-color: var(--alert); }
.hc-stats { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-bottom: 14px; }
.hc-stats article { border: 1px solid var(--line-soft); border-radius: 10px; padding: 10px 12px; display: flex; flex-direction: column; gap: 4px; }
.hc-stats span { color: var(--cool); font-size: 12px; }
.hc-stats strong { font-size: 20px; font-weight: 500; }
.hc-stats strong.ok { color: var(--ok); }
.hc-stats strong.warn { color: var(--alert); }
.hc-datasets { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 14px; }
.hc-datasets-title { color: var(--cool); font-size: 12px; }
.hc-ds-pill { border: 1px solid var(--line); border-radius: 999px; padding: 3px 12px; font-size: 12px; color: var(--silver); }
.hc-filters { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; border-bottom: 1px solid var(--line); padding-bottom: 10px; margin-bottom: 6px; }
.hc-filter { border: 1px solid transparent; border-radius: 999px; padding: 5px 14px; background: transparent; color: var(--cool); font-size: 13px; cursor: pointer; }
.hc-filter.active { border-color: var(--line); color: var(--ink); }
.hc-filter em { font-style: normal; color: var(--cool); margin-left: 6px; font-size: 11px; }
.hc-only-mis { margin-left: auto; color: var(--cool); font-size: 12px; display: flex; align-items: center; gap: 6px; }
.hc-list { display: flex; flex-direction: column; }
.hc-row { display: flex; gap: 14px; align-items: center; padding: 12px 4px; border-bottom: 1px solid var(--line-soft); }
.hc-row.done { opacity: .72; }
.hc-thumb-cell { flex: 0 0 72px; }
.hc-thumb { width: 72px; height: 52px; object-fit: cover; border: 1px solid var(--line); border-radius: 6px; cursor: zoom-in; }
.hc-thumb-ph { display: block; width: 72px; height: 52px; line-height: 52px; text-align: center; color: var(--cool); border: 1px solid var(--line-soft); border-radius: 6px; }
.hc-info { flex: 1 1 auto; min-width: 0; }
.hc-info-line { display: flex; align-items: center; gap: 8px; margin-bottom: 5px; }
.hc-id { color: var(--cool); font-size: 12px; }
.hc-badge { border: 1px solid var(--line); border-radius: 999px; padding: 2px 9px; font-size: 11px; }
.hc-badge.bad { color: var(--alert); border-color: var(--alert); }
.hc-badge.ok { color: var(--ok); border-color: var(--ok); }
.hc-badge.done { color: var(--ok); }
.hc-badge.skip { color: var(--cool); }
.hc-predict { font-size: 13px; color: var(--silver); }
.hc-predict b { font-weight: 500; color: var(--ink); }
.hc-sep { color: var(--cool); margin: 0 6px; }
.hc-conf { color: var(--ok); margin-left: 8px; }
.hc-meta { color: var(--cool); font-size: 11px; margin-top: 4px; }
.hc-actions { flex: 0 0 auto; display: flex; gap: 6px; align-items: center; }
.hc-select { width: 110px; }
.hc-preview-img { display: inline-block; max-width: 100%; max-height: 60vh; object-fit: contain; border: 1px solid var(--line); border-radius: 8px; background: rgba(0,0,0,.25); }
@media (max-width: 900px) {
  .hc-stats { grid-template-columns: repeat(3, 1fr); }
  .hc-row { flex-wrap: wrap; }
  .hc-actions { width: 100%; }
}
</style>
