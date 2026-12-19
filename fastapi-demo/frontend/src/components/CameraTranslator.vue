<template>
  <div id="sign" class="card">
    <div class="card-body">
      <!-- ========== 区块标题 ========== -->
      <div class="section-head">
        <div class="section-main">
          <span class="section-num">01</span>
          <h5 class="section-title">我的手语 · 实时翻译</h5>
        </div>
        <span class="section-note">{{ statusText }}</span>
      </div>

      <div class="row g-4">
        <!-- ========== 左侧：实时视频流与开关 ========== -->
        <div class="col-lg-6">
          <div class="camera-box" :class="{ 'is-mirror': mirrorEnabled }">
            <video ref="videoRef" autoplay playsinline muted></video>

            <!-- 未开启时的占位（相机图标 + 提示） -->
            <div v-if="!isCameraOn" class="placeholder">
              <svg width="46" height="46" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                <circle cx="12" cy="13" r="4" />
              </svg>
              <span>摄像头未开启</span>
            </div>

            <!-- ========== 实时视频流 HUD ========== -->
            <template v-if="isCameraOn">
              <span class="hud-corner tl"></span>
              <span class="hud-corner tr"></span>
              <span class="hud-corner bl"></span>
              <span class="hud-corner br"></span>

              <div class="hud-live">
                <span class="listening-dot"></span>
                {{ isRecognizing ? '实时识别' : '实时画面' }} · {{ fps }} FPS
              </div>

              <div class="hud-bar">
                <span class="hud-gesture">{{ currentGesture || '等待识别…' }}</span>
                <span class="hud-conf" :class="{ good: currentGesture && currentConfidence >= 0.6 }">
                  {{ confidenceText }}
                </span>
              </div>
            </template>
          </div>

          <div class="d-flex flex-wrap align-items-center gap-2 mt-3">
            <button v-if="!isCameraOn" class="btn btn-primary" @click="startCamera">
              开启摄像头
            </button>
            <button v-else class="btn btn-outline-secondary" @click="stopCamera">
              关闭摄像头
            </button>

            <button
              class="btn"
              :class="isRecognizing ? 'btn-danger' : 'btn-success'"
              :disabled="!isCameraOn"
              @click="toggleRecognizing"
            >
              {{ isRecognizing ? '停止识别' : '开始识别' }}
            </button>

            <div class="form-check form-switch d-flex align-items-center ms-2">
              <input id="speakSwitch" v-model="speakEnabled" class="form-check-input" type="checkbox">
              <label class="form-check-label ms-2" for="speakSwitch">语音播报</label>
            </div>

            <div class="form-check form-switch d-flex align-items-center ms-2">
              <input id="mirrorSwitch" v-model="mirrorEnabled" class="form-check-input" type="checkbox">
              <label class="form-check-label ms-2" for="mirrorSwitch">镜像画面</label>
            </div>
          </div>
        </div>

        <!-- ========== 右侧：翻译文字与语音 ========== -->
        <div class="col-lg-6">
          <div class="d-flex justify-content-between align-items-center mb-2">
            <h5 class="mb-0">实时翻译</h5>
            <div>
              <button class="btn btn-sm btn-outline-primary me-2" :disabled="!sentence" @click="speakSentence">
                播报
              </button>
              <button class="btn btn-sm btn-outline-secondary" :disabled="!sentence" @click="sentence = ''">
                清空
              </button>
            </div>
          </div>

          <div class="translate-box">
            {{ sentence || '识别到的手语会实时转成文字显示在这里……' }}
          </div>

          <div class="d-flex flex-wrap align-items-center gap-2 mt-3">
            <span class="gesture-badge">{{ currentGesture || '等待识别' }}</span>
            <span class="text-muted">置信度：{{ confidenceText }}</span>
            <span class="model-tag">模型：{{ modelName }}</span>
          </div>

          <div v-if="recentGestures.length" class="recent-chips mt-3">
            <span class="recent-label">最近识别</span>
            <span v-for="(item, index) in recentGestures" :key="index" class="recent-chip">{{ item }}</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import api from '../api'

const props = defineProps({
  // 后端可切换的模型：resnet18 / alexnet / mobilenetv3 / csl_number
  model: { type: String, default: 'resnet18' }
})

// 识别出结果后通知父组件刷新记录列表
const emit = defineEmits(['recognized'])

const videoRef = ref(null)
const isCameraOn = ref(false)
const isCameraStarting = ref(false)
const isRecognizing = ref(false)
const speakEnabled = ref(true)
const mirrorEnabled = ref(true)
const sentence = ref('')
const currentGesture = ref('')
const currentConfidence = ref(0)
const statusText = ref('点击「开启摄像头」并授权后即可开始识别')
const recentGestures = ref([])
const fps = ref(0)

// 抓帧间隔、上传画面最大宽度与最低置信度阈值
const INTERVAL = 250
const CAPTURE_MAX_WIDTH = 640
const MIN_CONFIDENCE = 0.6

let stream = null
let timer = null
let isPredicting = false
let lastAppended = ''
let rafId = null
let frameCount = 0
let fpsStamp = 0

const confidenceText = computed(() =>
  currentGesture.value ? (currentConfidence.value * 100).toFixed(1) + '%' : '—'
)

const MODEL_NAMES = {
  resnet18: 'ResNet18',
  alexnet: 'AlexNet',
  mobilenetv3: 'MobileNetV3',
  csl_number: '中国数字手语'
}
const modelName = computed(() => MODEL_NAMES[props.model] || props.model)

// 切换模型时给出提示，后续抓帧会用新模型
watch(() => props.model, () => {
  lastAppended = ''
  statusText.value = '已切换识别模型：' + modelName.value
})

// ==================== 摄像头控制 ====================

const measureFps = () => {
  frameCount += 1
  const now = performance.now()
  if (now - fpsStamp >= 1000) {
    fps.value = Math.round((frameCount * 1000) / (now - fpsStamp))
    frameCount = 0
    fpsStamp = now
  }
  rafId = requestAnimationFrame(measureFps)
}

const cameraErrorMessage = (error) => {
  const messages = {
    NotAllowedError: '摄像头权限被拒绝。请点击地址栏左侧的摄像头/锁图标，将摄像头设为“允许”，然后刷新页面；同时检查 Windows 摄像头隐私设置',
    SecurityError: '浏览器安全策略阻止了摄像头，请使用 localhost 或 HTTPS 地址并检查权限',
    NotFoundError: '未检测到摄像头，请连接设备并确认系统设备管理器中可以正常使用',
    DevicesNotFoundError: '未检测到可用摄像头，请连接设备后重试',
    NotReadableError: '系统无法读取摄像头，可能被相机、微信、腾讯会议或 Zoom 等程序占用，请关闭这些程序后重试',
    AbortError: '摄像头启动被中断，请关闭其他占用摄像头的程序后重试',
    OverconstrainedError: '摄像头不支持请求的画面参数，请更换摄像头或浏览器后重试',
    NotSupportedError: '当前浏览器不支持摄像头调用，请使用最新版 Chrome 或 Edge'
  }
  return messages[error?.name] || error?.message || '请检查浏览器权限和摄像头设备'
}

const requestCameraStream = async () => {
  try {
    return await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: { ideal: 'user' }
      },
      audio: false
    })
  } catch (error) {
    if (error?.name !== 'OverconstrainedError') throw error
    return navigator.mediaDevices.getUserMedia({ video: true, audio: false })
  }
}

const startCamera = async () => {
  if (isCameraStarting.value) return
  if (!window.isSecureContext) {
    statusText.value = '浏览器只允许在 localhost 或 HTTPS 下打开摄像头，请改用 http://localhost:5173，不要使用局域网 IP 的 HTTP 地址'
    return
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    statusText.value = '当前浏览器不支持摄像头调用，请使用最新版 Chrome 或 Edge'
    return
  }

  isCameraStarting.value = true
  statusText.value = '正在请求摄像头权限，请在浏览器提示中点击“允许”'
  try {
    stream = await requestCameraStream()
    const video = videoRef.value
    video.srcObject = stream
    await video.play()
    isCameraOn.value = true
    fpsStamp = performance.now()
    frameCount = 0
    rafId = requestAnimationFrame(measureFps)
    statusText.value = '摄像头已开启，点击「开始识别」'

    const track = stream.getVideoTracks()[0]
    if (track) {
      track.addEventListener('ended', () => {
        if (!isCameraOn.value) return
        stopCamera()
        statusText.value = '摄像头已断开，请重新连接后再试'
      })
    }
  } catch (error) {
    console.error('打开摄像头失败:', error)
    if (stream) {
      stream.getTracks().forEach((track) => track.stop())
      stream = null
    }
    if (videoRef.value) videoRef.value.srcObject = null
    isCameraOn.value = false
    statusText.value = '打开摄像头失败：' + cameraErrorMessage(error)
  } finally {
    isCameraStarting.value = false
  }
}

const stopCamera = () => {
  stopRecognizing()
  if (rafId) {
    cancelAnimationFrame(rafId)
    rafId = null
  }
  if (stream) {
    stream.getTracks().forEach((track) => track.stop())
    stream = null
  }
  if (videoRef.value) videoRef.value.srcObject = null
  isCameraOn.value = false
  fps.value = 0
  statusText.value = '摄像头已关闭'
}

// ==================== 实时识别 ====================

const toggleRecognizing = () => {
  isRecognizing.value ? stopRecognizing() : startRecognizing()
}

const startRecognizing = () => {
  if (!isCameraOn.value) return
  isRecognizing.value = true
  statusText.value = '识别中：每 0.25 秒抓帧，上一帧未完成时自动跳过（' + modelName.value + '）'
  timer = setInterval(captureAndPredict, INTERVAL)
  captureAndPredict()
}

const stopRecognizing = () => {
  isRecognizing.value = false
  if (timer) {
    clearInterval(timer)
    timer = null
  }
  if (isCameraOn.value) statusText.value = '已停止识别'
}

// 抓当前帧 → 缩小并编码 JPEG → POST /predict?model=xxx
const captureAndPredict = () => {
  const video = videoRef.value
  if (isPredicting || !isRecognizing || !video || !video.videoWidth) return
  isPredicting = true

  const canvas = document.createElement('canvas')
  const scale = Math.min(1, CAPTURE_MAX_WIDTH / video.videoWidth)
  canvas.width = Math.round(video.videoWidth * scale)
  canvas.height = Math.round(video.videoHeight * scale)
  const context = canvas.getContext('2d')
  // 画面镜像只是观看体验，送给模型的始终是原始（未镜像）图像
  context.drawImage(video, 0, 0, canvas.width, canvas.height)

  canvas.toBlob(async (blob) => {
    if (!blob) {
      isPredicting = false
      return
    }
    const form = new FormData()
    form.append('file', blob, 'frame.jpg')
    try {
      const { data } = await api.post('/predict', form, { params: { model: props.model } })
      if (isRecognizing) handleResult(data)
    } catch (error) {
      console.error('识别失败:', error)
      if (isRecognizing) statusText.value = '识别失败，请确认后端服务已启动'
    } finally {
      isPredicting = false
    }
  }, 'image/jpeg', 0.82)
}

const handleResult = (record) => {
  currentGesture.value = record.gesture_name
  currentConfidence.value = record.confidence
  emit('recognized', record)

  // 置信度太低不追加；同一手势连续出现也不重复追加，避免刷屏
  if (record.confidence < MIN_CONFIDENCE) return
  if (record.gesture_name === lastAppended) return

  lastAppended = record.gesture_name
  sentence.value += record.gesture_name
  recentGestures.value = [...recentGestures.value, record.gesture_name].slice(-8)
  if (speakEnabled.value) speak(record.gesture_name)
}

// ==================== 语音播报（浏览器内置 TTS） ====================

const speak = (text) => {
  if (!window.speechSynthesis || !text) return
  window.speechSynthesis.cancel()
  const utterance = new SpeechSynthesisUtterance(text)
  utterance.lang = 'zh-CN'
  utterance.rate = 1
  window.speechSynthesis.speak(utterance)
}

const speakSentence = () => speak(sentence.value)

// 组件销毁前释放摄像头和定时器
onBeforeUnmount(() => stopCamera())
</script>
