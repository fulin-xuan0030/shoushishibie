<template>
  <div id="records" class="card">
    <div class="card-body">
      <div class="section-head">
        <div class="section-main">
          <span class="section-num">03</span>
          <h5 class="section-title">识别记录</h5>
        </div>
        <button class="btn btn-sm btn-outline-primary" @click="fetchRecords">刷新</button>
      </div>

      <!-- ========== 记录表格 ========== -->
      <div class="table-responsive">
        <table class="table table-bordered align-middle mb-0">
          <thead>
            <tr>
              <th>ID</th>
              <th v-if="admin">用户 ID</th>
              <th>手势类别</th>
              <th>置信度</th>
              <th>图片名</th>
              <th>原图</th>
              <th>模型</th>
              <th>识别时间</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="record in records" :key="record.id">
              <td>{{ record.id }}</td>
              <td v-if="admin">{{ record.user_id || '历史记录' }}</td>
              <td>{{ record.gesture_name }}</td>
              <td>{{ (record.confidence * 100).toFixed(1) }}%</td>
              <td>{{ record.image_name || '—' }}</td>
              <td>
                <img
                  v-if="thumbUrls[record.id]"
                  :src="thumbUrls[record.id]"
                  class="record-thumb"
                  :alt="`${record.gesture_name} 原图`"
                  @click="openPreview(record)"
                >
                <span v-else-if="record.image_path" class="text-muted thumb-loading">加载中</span>
                <span v-else class="text-muted">—</span>
              </td>
              <td>{{ record.model_key || '—' }}</td>
              <td>{{ formatTime(record.created_at) }}</td>
              <td>
                <button class="btn btn-sm btn-warning me-2" @click="editRecord(record)">修正</button>
                <button class="btn btn-sm btn-danger" @click="deleteRecord(record.id)">删除</button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- ========== 空状态提示 ========== -->
      <div v-if="records.length === 0" class="text-center text-muted py-4">
        暂无识别记录，开启摄像头识别一次试试
      </div>
    </div>

    <!-- ========== 修正弹窗 ========== -->
    <div v-if="showEditModal" class="modal-backdrop-custom" @click.self="closeModal"></div>
    <div v-if="showEditModal" class="modal d-block" tabindex="-1" role="dialog">
      <div class="modal-dialog modal-dialog-centered">
        <div class="modal-content">
          <div class="modal-header">
            <h5 class="modal-title">修正识别结果</h5>
            <button type="button" class="btn-close" @click="closeModal"></button>
          </div>
          <div class="modal-body">
            <form @submit.prevent="saveRecord">
              <div class="mb-3">
                <label class="form-label" for="gesture">手势类别</label>
                <select id="gesture" v-model="formData.gesture_name" class="form-select" required>
                  <option v-for="name in gestureOptions" :key="name" :value="name">
                    {{ name }}
                  </option>
                </select>
              </div>
              <div class="mb-3">
                <label class="form-label" for="confidence">置信度（0~1）</label>
                <input
                  id="confidence"
                  v-model.number="formData.confidence"
                  type="number"
                  class="form-control"
                  min="0"
                  max="1"
                  step="0.01"
                  required
                >
              </div>
              <button type="submit" class="btn btn-primary">保存修改</button>
            </form>
          </div>
        </div>
      </div>
    </div>

    <!-- ========== 原图预览弹窗 ========== -->
    <div v-if="previewRecord" class="modal-backdrop-custom" @click.self="closePreview"></div>
    <div v-if="previewRecord" class="modal d-block" tabindex="-1" role="dialog">
      <div class="modal-dialog modal-dialog-centered modal-lg"><div class="modal-content">
        <div class="modal-header">
          <h5 class="modal-title">识别原图 · {{ previewRecord.gesture_name }}</h5>
          <button type="button" class="btn-close" @click="closePreview"></button>
        </div>
        <div class="modal-body text-center">
          <img :src="previewRecord.url" class="preview-image" :alt="`${previewRecord.gesture_name} 原图`">
          <div class="text-muted small mt-2">
            置信度 {{ (previewRecord.confidence * 100).toFixed(1) }}%
            · 模型 {{ previewRecord.model_key || '—' }}
            · {{ formatTime(previewRecord.created_at) }}
          </div>
        </div>
      </div></div>
    </div>
  </div>
</template>

<script setup>
import { reactive, ref, onMounted, onBeforeUnmount } from 'vue'
import api from '../api'

// 各模型支持的 5 个手势类别，和后端各 checkpoint 里的 class_names 一致
defineProps({ admin: { type: Boolean, default: false } })
const gestureOptions = ['OK', '比心', '拳头', '手掌', '竖大拇指', '石头', '剪刀', '布', '点赞', ...Array.from({ length: 11 }, (_, index) => `数字${index}`)]

const records = ref([])
const showEditModal = ref(false)
const editId = ref(null)
const formData = ref({ gesture_name: '', confidence: 0 })

// 原图缩略图：id -> objectURL；用带 token 的 fetch 拉取，避免 img 直链绕过鉴权
const thumbUrls = reactive({})
const previewRecord = ref(null)
let objectUrls = []

const releaseThumbs = () => {
  objectUrls.forEach((url) => URL.revokeObjectURL(url))
  objectUrls = []
  Object.keys(thumbUrls).forEach((key) => delete thumbUrls[key])
}

const loadThumb = async (record) => {
  if (!record.image_path || thumbUrls[record.id]) return
  try {
    const response = await api.get(`/records/${record.id}/image`, { responseType: 'blob' })
    const url = URL.createObjectURL(response.data)
    objectUrls.push(url)
    thumbUrls[record.id] = url
  } catch (error) {
    console.error(`记录 ${record.id} 原图加载失败:`, error)
  }
}

const openPreview = (record) => {
  const url = thumbUrls[record.id]
  if (!url) return
  previewRecord.value = { ...record, url }
}

const closePreview = () => { previewRecord.value = null }

// 查询全部识别记录，并为带原图的记录加载缩略图
const fetchRecords = async () => {
  try {
    const response = await api.get('/records')
    releaseThumbs()
    records.value = response.data
    response.data.forEach(loadThumb)
  } catch (error) {
    console.error('获取识别记录失败:', error)
  }
}

// 打开修正弹窗并填充当前数据
const editRecord = (record) => {
  editId.value = record.id
  formData.value = {
    gesture_name: record.gesture_name,
    confidence: record.confidence
  }
  showEditModal.value = true
}

// 保存修正（PUT /records/{id}）
const saveRecord = async () => {
  try {
    await api.put(`/records/${editId.value}`, formData.value)
    closeModal()
    fetchRecords()
  } catch (error) {
    console.error('修正失败:', error)
    alert('修正失败，请检查后端服务')
  }
}

// 删除记录（DELETE /records/{id}）
const deleteRecord = async (id) => {
  if (!confirm('确定要删除这条识别记录吗？')) return
  try {
    await api.delete(`/records/${id}`)
    fetchRecords()
  } catch (error) {
    console.error('删除失败:', error)
    alert('删除失败，请检查后端服务')
  }
}

const closeModal = () => {
  showEditModal.value = false
  editId.value = null
  formData.value = { gesture_name: '', confidence: 0 }
}

// 后端返回 2026-12-16T10:29:28，转成 2026-12-16 10:29:28
const formatTime = (value) => (value ? value.replace('T', ' ').slice(0, 19) : '—')

// 暴露给父组件：识别出新记录时调用，实时刷新列表
defineExpose({ fetchRecords })

onMounted(fetchRecords)
onBeforeUnmount(() => { releaseThumbs(); closePreview() })
</script>

<style scoped>
.record-thumb {
  display: block;
  width: 56px;
  height: 40px;
  object-fit: cover;
  border: 1px solid var(--line);
  border-radius: 4px;
  cursor: zoom-in;
  transition: border-color .2s ease, opacity .2s ease;
}
.record-thumb:hover { border-color: var(--ok); opacity: .9; }
.thumb-loading { font-size: .75rem; }
.preview-image {
  display: inline-block;
  max-width: 100%;
  max-height: 62vh;
  object-fit: contain;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: rgba(0, 0, 0, .25);
}
</style>
