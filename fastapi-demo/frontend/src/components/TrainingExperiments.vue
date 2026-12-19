<template>
  <div class="exp-board">
    <p class="exp-intro">自动扫描所有模型权重里的训练元数据——保存一次权重就生成一条实验记录，无需手工登记。混淆矩阵在同一测试集上现算，可跨版本对比。</p>

    <div v-if="message" class="exp-message" :class="{ bad: messageIsError }">{{ message }}</div>

    <div class="exp-stats">
      <article><span>实验总数</span><strong>{{ summary.total ?? '—' }}</strong><small>{{ summary.with_metrics ?? 0 }} 个带指标</small></article>
      <article><span>最佳准确率</span><strong class="ok">{{ pct(summary.best_accuracy) }}</strong><small>{{ shortName(summary.best_name) }}</small></article>
      <article><span>最近手势提升</span><strong :class="gainClass">{{ gainText }}</strong><small>最近两次手势实验</small></article>
      <article><span>权重总体积</span><strong>{{ summary.total_size_mb ?? '—' }}<em>MB</em></strong><small>{{ activeModels.length }} 个模型已启用</small></article>
      <article><span>最近训练</span><strong class="small">{{ summary.latest_trained_at || '—' }}</strong><small>按权重文件时间</small></article>
    </div>

    <div class="exp-toolbar">
      <button class="exp-filter" :class="{ on: family === 'all' }" @click="family = 'all'">全部 <em>{{ rows.length }}</em></button>
      <button v-for="item in families" :key="item.key" class="exp-filter" :class="{ on: family === item.key }" @click="family = item.key">
        {{ item.name }} <em>{{ item.count }}</em>
      </button>
      <span class="exp-spacer"></span>
      <button class="exp-action" :disabled="loading" @click="load">{{ loading ? '扫描中…' : '刷新' }}</button>
    </div>

    <div class="exp-table-wrap">
      <table class="exp-table">
        <thead>
          <tr>
            <th class="chk-col"></th>
            <th>模型 / 实验</th>
            <th>体系</th>
            <th class="metric-col">主指标</th>
            <th>验证 / 测试 / TTA</th>
            <th>Epoch</th>
            <th>体积</th>
            <th>训练时间</th>
            <th class="act-col">操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in filteredRows" :key="row.id" :class="{ picked: isPicked(row.id) }">
            <td><input type="checkbox" :checked="isPicked(row.id)" @change="togglePick(row.id)"></td>
            <td>
              <div class="file-name">{{ row.file }}</div>
              <div class="file-meta">
                <span v-if="row.is_active" class="badge active">当前启用 · {{ modelLabel(row.active_key) }}</span>
                <span v-else class="badge">实验版本</span>
                <span v-if="row.arch" class="arch">{{ row.arch.toUpperCase() }}</span>
              </div>
            </td>
            <td><span class="family">{{ row.family_name }}</span><small>{{ row.num_classes }} 类 · {{ row.img_size }}px</small></td>
            <td>
              <div class="primary">{{ pct(row.primary_accuracy) }}</div>
              <div class="bar"><i :style="{ width: barWidth(row.primary_accuracy) }"></i></div>
              <small>{{ row.primary_source }}</small>
            </td>
            <td class="nums">
              <span v-if="row.val_accuracy !== null">val {{ pct(row.val_accuracy) }}</span>
              <span v-if="row.test_accuracy !== null">test {{ pct(row.test_accuracy) }}</span>
              <span v-if="row.tta_accuracy !== null">tta {{ pct(row.tta_accuracy) }}</span>
              <span v-if="row.macro_accuracy !== null">macro {{ pct(row.macro_accuracy) }}</span>
              <span v-if="row.val_accuracy === null && row.test_accuracy === null && row.macro_accuracy === null" class="muted">—</span>
            </td>
            <td>{{ row.epochs || '—' }}</td>
            <td class="muted">{{ row.size_mb }} MB</td>
            <td class="muted">{{ row.trained_at }}</td>
            <td>
              <div class="row-actions">
                <button class="exp-mini" :disabled="!row.has_history || busyId === row.id" @click="openCurve(row)">曲线</button>
                <button class="exp-mini" :disabled="busyId === row.id" @click="openConfusion(row)">混淆矩阵</button>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
      <div v-if="!filteredRows.length" class="exp-empty">没有符合条件的实验记录</div>
    </div>

    <section v-if="pickedRows.length" class="compare-panel">
      <div class="compare-head">
        <h3>横向对比 <em>{{ pickedRows.length }} 个实验</em></h3>
        <button class="exp-action ghost" @click="picked = []">清空选择</button>
      </div>
      <div class="compare-table-wrap">
        <table class="compare-table">
          <thead><tr><th>指标</th><th v-for="row in pickedRows" :key="row.id">{{ shortName(row.file) }}</th></tr></thead>
          <tbody>
            <tr v-for="metric in compareMetrics" :key="metric.key">
              <td>{{ metric.label }}</td>
              <td v-for="row in pickedRows" :key="row.id" :class="{ best: isBest(metric, row) }">{{ metric.format(row[metric.key]) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div v-if="curveSeries.length > 0" class="chart-box">
        <div class="chart-title">训练曲线对比 <span>验证 / 测试准确率</span></div>
        <div v-html="curveSvg(curveSeries)"></div>
        <div class="legend">
          <span v-for="(series, index) in curveSeries" :key="series.name"><i :style="{ background: seriesColors[index % seriesColors.length] }"></i>{{ series.name }}</span>
        </div>
      </div>
      <div v-else class="exp-hint">所选实验未保存逐 epoch 曲线（仅部分训练脚本记录）——仍可通过上表对比最终指标。</div>
    </section>

    <!-- 曲线弹窗 -->
    <div v-if="curveModal" class="exp-backdrop" @click.self="curveModal = null">
      <div class="exp-modal wide">
        <div class="modal-head"><h3>训练曲线 · {{ curveModal.file }}</h3><button class="modal-close" @click="curveModal = null">×</button></div>
        <p class="modal-sub">{{ curveModal.points.length }} 个 epoch · 实线为训练集，虚线为测试集</p>
        <div v-html="curveSvg([{ name: curveModal.file, points: curveModal.points, dual: true }])"></div>
        <div class="legend"><span><i class="solid-key"></i>训练集准确率</span><span><i class="dash-key"></i>测试集准确率</span></div>
      </div>
    </div>

    <!-- 混淆矩阵弹窗 -->
    <div v-if="confusionModal" class="exp-backdrop" @click.self="confusionModal = null">
      <div class="exp-modal">
        <div class="modal-head"><h3>混淆矩阵 · {{ confusionModal.file }}</h3><button class="modal-close" @click="confusionModal = null">×</button></div>
        <template v-if="confusionModal.data?.available">
          <p class="modal-sub">统一测试集 {{ confusionModal.data.dataset }} · {{ confusionModal.data.total }} 张 · 整体准确率 {{ pct(confusionModal.data.accuracy) }}</p>
          <div class="matrix-wrap">
            <table class="matrix">
              <thead><tr><th>真实 \ 预测</th><th v-for="name in confusionModal.data.classes" :key="name">{{ name }}</th><th>召回</th></tr></thead>
              <tbody>
                <tr v-for="(row, index) in confusionModal.data.matrix" :key="index">
                  <th>{{ confusionModal.data.classes[index] }}</th>
                  <td v-for="(value, col) in row" :key="col" :class="{ diag: index === col }" :style="cellStyle(value, confusionModal.data.matrix)">{{ value }}</td>
                  <td class="recall">{{ pct(confusionModal.data.per_class_accuracy[index]) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p class="modal-note">{{ confusionModal.data.note }}</p>
        </template>
        <p v-else class="modal-sub">暂不可评估：{{ confusionModal.data?.reason }}</p>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import api from '../api'

const rows = ref([])
const summary = ref({})
const families = ref([])
const activeModels = ref([])
const family = ref('all')
const picked = ref([])
const loading = ref(false)
const busyId = ref('')
const message = ref('')
const messageIsError = ref(false)
const curveModal = ref(null)
const confusionModal = ref(null)

const seriesColors = ['#9fd8b8', '#d98b7e', '#b9a7d8', '#d8c58b', '#8bbcd8', '#d89bb8']

const compareMetrics = [
  { key: 'primary_accuracy', label: '主指标', format: pct, higher: true },
  { key: 'val_accuracy', label: '验证准确率', format: pct, higher: true },
  { key: 'test_accuracy', label: '测试准确率', format: pct, higher: true },
  { key: 'tta_accuracy', label: 'TTA 准确率', format: pct, higher: true },
  { key: 'macro_accuracy', label: '宏平均', format: pct, higher: true },
  { key: 'epochs', label: 'Epoch', format: value => value ?? '—' },
  { key: 'img_size', label: '输入尺寸', format: value => value ? value + 'px' : '—' },
  { key: 'size_mb', label: '权重体积', format: value => value ? value + ' MB' : '—' },
  { key: 'trained_at', label: '训练时间', format: value => value || '—' },
]

const filteredRows = computed(() => family.value === 'all' ? rows.value : rows.value.filter(row => row.family === family.value))
const pickedRows = computed(() => picked.value.map(id => rows.value.find(row => row.id === id)).filter(Boolean))
const gainText = computed(() => {
  const gain = summary.value.gesture_latest_gain
  return gain === null || gain === undefined ? '—' : (gain > 0 ? '+' : '') + gain.toFixed(2) + '%'
})
const gainClass = computed(() => (summary.value.gesture_latest_gain ?? 0) > 0 ? 'ok' : (summary.value.gesture_latest_gain ?? 0) < 0 ? 'warn' : '')

const pct = value => value === null || value === undefined ? '—' : (value * 100).toFixed(2) + '%'
const shortName = file => file ? String(file).replace('.pth', '').replace('gesture_classification_', '') : '—'
const barWidth = value => value ? Math.max(2, value * 100) + '%' : '0%'
const modelLabel = key => ({ resnet18: 'ResNet18', csl_number: '数字手语', alexnet: 'AlexNet', mobilenetv3: 'MobileNetV3' })[key] || key
const isPicked = id => picked.value.includes(id)
const togglePick = id => { picked.value = isPicked(id) ? picked.value.filter(item => item !== id) : [...picked.value, id].slice(-5) }
const isBest = (metric, row) => {
  if (metric.higher !== true || row[metric.key] === null || row[metric.key] === undefined) return false
  const values = pickedRows.value.map(item => item[metric.key]).filter(value => value !== null && value !== undefined)
  return values.length > 1 && row[metric.key] === Math.max(...values)
}
const showMessage = (text, error = false) => { message.value = text; messageIsError.value = error; setTimeout(() => { message.value = '' }, 3500) }
const errorText = error => error.response?.data?.detail || '操作失败，请重试'

const load = async () => {
  loading.value = true
  try {
    const { data } = await api.get('/admin/experiments')
    rows.value = data.experiments
    summary.value = data.summary
    families.value = data.families
    activeModels.value = data.active_models
    picked.value = picked.value.filter(id => rows.value.some(row => row.id === id))
  } catch (error) { showMessage(errorText(error), true) }
  finally { loading.value = false }
}

const openCurve = async row => {
  busyId.value = row.id
  try {
    const { data } = await api.get(`/admin/experiments/${row.id}/history`)
    if (!data.points.length) { showMessage(data.message || '该实验未保存训练曲线', true); return }
    curveModal.value = { file: row.file, points: data.points }
  } catch (error) { showMessage(errorText(error), true) }
  finally { busyId.value = '' }
}

const openConfusion = async row => {
  busyId.value = row.id
  try {
    const { data } = await api.post(`/admin/experiments/${row.id}/confusion`)
    confusionModal.value = { file: row.file, data }
  } catch (error) { showMessage(errorText(error), true) }
  finally { busyId.value = '' }
}

const curveSvg = series => {
  const width = 660, height = 250
  const left = 44, right = 16, top = 14, bottom = 34
  const plotW = width - left - right, plotH = height - top - bottom
  const allPoints = series.flatMap(item => item.points)
  if (!allPoints.length) return ''
  const maxEpoch = Math.max(...allPoints.map(point => point.epoch), 1)
  const x = epoch => left + (epoch - 1) / Math.max(1, maxEpoch - 1) * plotW
  const y = value => top + (1 - (value ?? 0)) * plotH
  let svg = `<svg viewBox="0 0 ${width} ${height}" style="width:100%;height:auto;font-family:system-ui,sans-serif">`
  for (let tick = 0; tick <= 4; tick++) {
    const value = tick / 4
    const lineY = y(value)
    svg += `<line x1="${left}" y1="${lineY}" x2="${width - right}" y2="${lineY}" stroke="rgba(238,239,242,.10)"/>`
    svg += `<text x="${left - 8}" y="${lineY + 4}" fill="rgba(238,239,242,.55)" font-size="10" text-anchor="end">${(value * 100).toFixed(0)}%</text>`
  }
  svg += `<text x="${left + plotW / 2}" y="${height - 6}" fill="rgba(238,239,242,.55)" font-size="10" text-anchor="middle">Epoch</text>`
  series.forEach((item, index) => {
    const color = seriesColors[index % seriesColors.length]
    const line = key => item.points.filter(point => point[key] !== null && point[key] !== undefined).map((point, i) => `${i ? 'L' : 'M'}${x(point.epoch).toFixed(1)},${y(point[key]).toFixed(1)}`).join(' ')
    svg += `<path d="${line('test_acc')}" fill="none" stroke="${color}" stroke-width="2.4" stroke-dasharray="${item.dual ? '5 4' : '0'}" ${item.dual ? '' : 'opacity=".9"'}/>`
    if (item.dual) svg += `<path d="${line('train_acc')}" fill="none" stroke="${color}" stroke-width="1.8" opacity=".55"/>`
  })
  svg += '</svg>'
  return svg
}

const cellStyle = (value, matrix) => {
  const max = Math.max(...matrix.flat(), 1)
  const alpha = 0.06 + (value / max) * 0.42
  return `background:rgba(159,216,184,${alpha.toFixed(3)})`
}

onMounted(load)
</script>

<style scoped>
.exp-board { font-size: 13px; }
.exp-intro { color: var(--cool); font-size: 13px; margin: 0 0 16px; line-height: 1.7; }
.exp-message { border: 1px solid var(--line); border-left: 3px solid var(--ok); border-radius: 8px; padding: 8px 14px; font-size: 13px; margin-bottom: 14px; }
.exp-message.bad { border-left-color: var(--alert); }
.exp-stats { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-bottom: 16px; }
.exp-stats article { border: 1px solid var(--line-soft); border-radius: 10px; padding: 10px 12px; display: flex; flex-direction: column; gap: 3px; min-width: 0; }
.exp-stats span { color: var(--cool); font-size: 12px; }
.exp-stats strong { font-size: 20px; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.exp-stats strong.ok { color: var(--ok); }
.exp-stats strong.warn { color: var(--alert); }
.exp-stats strong.small { font-size: 14px; }
.exp-stats em { font-size: 12px; font-style: normal; color: var(--cool); margin-left: 2px; }
.exp-stats small { color: var(--cool); font-size: 11px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.exp-toolbar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
.exp-filter { border: 1px solid var(--line); border-radius: 999px; padding: 5px 14px; background: transparent; color: var(--cool); font-size: 12px; cursor: pointer; }
.exp-filter.on { background: rgba(238,239,242,.08); color: var(--ink); border-color: var(--ink); }
.exp-filter em { font-style: normal; opacity: .6; margin-left: 3px; }
.exp-spacer { flex: 1; }
.exp-action { border: 1px solid var(--ink); border-radius: 999px; background: var(--ink); color: var(--dark); padding: 5px 16px; font-size: 12px; cursor: pointer; }
.exp-action.ghost { background: transparent; color: var(--silver); border-color: var(--line); }
.exp-action:disabled { opacity: .45; cursor: default; }
.exp-table-wrap, .compare-table-wrap { overflow-x: auto; border: 1px solid var(--line-soft); border-radius: 12px; }
.exp-table, .compare-table { width: 100%; border-collapse: collapse; font-size: 12px; min-width: 940px; }
.exp-table th, .compare-table th { text-align: left; color: var(--cool); font-weight: 400; padding: 10px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.exp-table td, .compare-table td { padding: 10px 10px; border-bottom: 1px solid var(--line-soft); vertical-align: middle; color: var(--silver); }
.exp-table tr:last-child td, .compare-table tr:last-child td { border-bottom: none; }
.exp-table tr.picked { background: rgba(238,239,242,.035); }
.exp-table .chk-col { width: 28px; }
.exp-table input[type=checkbox] { accent-color: var(--ok); cursor: pointer; }
.file-name { color: var(--ink); font-size: 12px; white-space: nowrap; }
.file-meta { display: flex; align-items: center; gap: 6px; margin-top: 4px; }
.badge { border: 1px solid var(--line); border-radius: 999px; padding: 1px 8px; font-size: 10px; color: var(--cool); }
.badge.active { color: var(--ok); border-color: var(--ok); }
.arch { color: var(--cool); font-size: 10px; }
.family { display: block; white-space: nowrap; }
.exp-table td small, .compare-table small { color: var(--cool); font-size: 10px; }
.muted { color: var(--cool); }
.primary { color: var(--ok); font-size: 14px; }
.bar { height: 3px; background: var(--line-soft); border-radius: 2px; margin: 4px 0 2px; width: 88px; }
.bar i { display: block; height: 100%; background: var(--ok); border-radius: 2px; }
.nums span { display: block; color: var(--cool); font-size: 10px; white-space: nowrap; }
.row-actions { display: flex; gap: 6px; }
.exp-mini { border: 1px solid var(--line); border-radius: 999px; padding: 3px 10px; background: transparent; color: var(--silver); font-size: 11px; cursor: pointer; white-space: nowrap; }
.exp-mini:hover { border-color: var(--ok); color: var(--ok); }
.exp-mini:disabled { opacity: .35; cursor: default; }
.exp-empty { padding: 24px; text-align: center; color: var(--cool); }
.compare-panel { margin-top: 22px; border: 1px solid var(--line-soft); border-radius: 12px; padding: 16px 18px; }
.compare-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }
.compare-head h3 { margin: 0; font-size: 14px; font-weight: 500; }
.compare-head em { color: var(--cool); font-size: 12px; font-style: normal; margin-left: 6px; }
.compare-table { min-width: 640px; }
.compare-table td.best { color: var(--ok); }
.chart-box { margin-top: 16px; border: 1px solid var(--line-soft); border-radius: 10px; padding: 12px 14px; }
.chart-title { font-size: 13px; color: var(--silver); margin-bottom: 8px; }
.chart-title span { color: var(--cool); font-size: 11px; margin-left: 8px; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 8px; color: var(--cool); font-size: 11px; }
.legend span { display: flex; align-items: center; gap: 5px; }
.legend i { display: inline-block; width: 14px; height: 3px; border-radius: 2px; }
.legend .solid-key { background: var(--ok); }
.legend .dash-key { background: repeating-linear-gradient(90deg, var(--ok) 0 5px, transparent 5px 9px); }
.exp-hint { color: var(--cool); font-size: 12px; margin-top: 12px; }
.exp-backdrop { position: fixed; inset: 0; background: rgba(0,0,0,.72); display: flex; align-items: center; justify-content: center; z-index: 99; padding: 20px; }
.exp-modal { background: #262427; border: 1px solid var(--line); border-radius: 14px; padding: 18px 22px 22px; max-width: 760px; width: 100%; max-height: 88vh; overflow: auto; box-shadow: 0 20px 60px rgba(0,0,0,.5); }
.exp-modal.wide { max-width: 840px; }
.modal-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
.modal-head h3 { font-size: 15px; font-weight: 500; margin: 0; }
.modal-close { border: none; background: transparent; color: var(--cool); font-size: 22px; cursor: pointer; line-height: 1; }
.modal-sub { color: var(--cool); font-size: 12px; margin: 0 0 14px; line-height: 1.6; }
.modal-note { color: var(--cool); font-size: 11px; margin: 12px 0 0; }
.matrix-wrap { overflow-x: auto; }
.matrix { border-collapse: collapse; font-size: 11px; width: 100%; }
.matrix th, .matrix td { border: 1px solid var(--line-soft); padding: 6px 8px; text-align: center; white-space: nowrap; }
.matrix thead th { color: var(--cool); font-weight: 400; }
.matrix tbody th { color: var(--silver); font-weight: 400; text-align: left; }
.matrix td.diag { color: var(--ok); }
.matrix td.recall { color: var(--ok); background: rgba(238,239,242,.03); }
</style>
