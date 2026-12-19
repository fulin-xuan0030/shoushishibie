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
            <canvas
              v-show="isCameraOn && handTrackingEnabled"
              ref="handCanvasRef"
              class="hand-overlay"
              aria-hidden="true"
            ></canvas>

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
              <div v-if="handTrackingEnabled" class="hud-hands">{{ handStatusText }}</div>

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

            <div class="form-check form-switch d-flex align-items-center ms-2">
              <input id="handSwitch" v-model="handTrackingEnabled" class="form-check-input" type="checkbox" :disabled="!isCameraOn || controlEnabled">
              <label class="form-check-label ms-2" for="handSwitch">手部框</label>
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

      <!-- ========== 本机电脑控制：默认关闭，仅允许白名单动作 ========== -->
      <section class="computer-control" aria-label="手势控制电脑">
        <div class="control-head">
          <div>
            <h6>手势控制电脑</h6>
            <p>控制运行 FastAPI 的本机；开启后会自动开始识别，不会发送任意按键。</p>
          </div>
          <div class="form-check form-switch d-flex align-items-center">
            <input
              id="computerControlSwitch"
              class="form-check-input"
              type="checkbox"
              :checked="controlEnabled"
              :disabled="!isCameraOn"
              @change="setControlEnabled($event.target.checked)"
            >
            <label class="form-check-label ms-2" for="computerControlSwitch">
              {{ controlEnabled ? '控制中' : '已关闭' }}
            </label>
          </div>
        </div>

        <div class="control-status" :class="{ active: controlEnabled }">
          <span class="status-dot" :class="{ 'is-ok': controlEnabled }"></span>
          <span>{{ controlStatus }}</span>
          <span v-if="lastControlText" class="last-control">最近执行：{{ lastControlText }}</span>
        </div>

        <div class="control-grid">
          <label v-for="item in gestureControls" :key="item.gesture" class="control-mapping">
            <span>{{ item.gesture }}</span>
            <select v-model="item.action" :aria-label="`${item.gesture}对应动作`" @change="resetControlTracking()">
              <option v-for="option in CONTROL_ACTIONS" :key="option.value" :value="option.value">
                {{ option.label }}
              </option>
            </select>
          </label>
        </div>
        <p class="control-hint">置信度 ≥ 80% · 连续稳定 3 次 · 动作冷却 2 秒；同一手势执行后需收回手或更换手势才能再次触发。</p>
      </section>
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
const handCanvasRef = ref(null)
const isCameraOn = ref(false)
const isCameraStarting = ref(false)
const isRecognizing = ref(false)
const speakEnabled = ref(true)
const mirrorEnabled = ref(true)
const handTrackingEnabled = ref(true)
const handStatusText = ref('手部检测待启动')
const sentence = ref('')
const currentGesture = ref('')
const currentConfidence = ref(0)
const statusText = ref('点击「开启摄像头」并授权后即可开始识别')
const recentGestures = ref([])
const fps = ref(0)
const controlEnabled = ref(false)
const controlStatus = ref('控制已关闭')
const lastControlText = ref('')
const gestureControls = ref([
  { gesture: '手掌', aliases: ['布'], action: 'play_pause' },
  { gesture: 'OK', aliases: [], action: 'enter' },
  { gesture: '竖大拇指', aliases: ['点赞'], action: 'volume_up' },
  { gesture: '比心', aliases: [], action: 'volume_down' },
  { gesture: '拳头', aliases: ['石头'], action: 'escape' }
])

// 抓帧、手部检测与电脑控制参数
const INTERVAL = 250
const CAPTURE_MAX_WIDTH = 640
const MIN_CONFIDENCE = 0.6
const VOTE_WINDOW = 3
const HAND_DETECT_INTERVAL = 90
const CONTROL_MIN_CONFIDENCE = 0.8
const CONTROL_STABLE_FRAMES = 3
const CONTROL_COOLDOWN = 2000
const CONTROL_ACTIONS = [
  { value: 'none', label: '不执行操作' },
  { value: 'play_pause', label: '播放 / 暂停（空格）' },
  { value: 'enter', label: '确认（Enter）' },
  { value: 'escape', label: '退出 / 取消（Esc）' },
  { value: 'next', label: '下一项（→）' },
  { value: 'previous', label: '上一项（←）' },
  { value: 'volume_up', label: '增加音量' },
  { value: 'volume_down', label: '降低音量' },
  { value: 'mute', label: '静音 / 取消静音' }
]

let stream = null
let timer = null
let isPredicting = false
let lastAppended = ''
let rafId = null
let frameCount = 0
let fpsStamp = 0
let handLandmarker = null
let handLoadPromise = null
let lastHandDetectionAt = 0
let lastVideoTime = -1
let lastHandLandmarks = null
let voteBuffer = []
let handCount = 0
let isUnmounted = false
let controlCandidate = ''
let controlStableCount = 0
let controlLatchedGesture = ''
let lastControlAt = 0
let controlBusy = false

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
  resetControlTracking()
  statusText.value = '已切换识别模型：' + modelName.value
})

watch(handTrackingEnabled, (enabled) => {
  clearHandOverlay()
  if (enabled && isCameraOn.value) {
    ensureHandLandmarker()
  } else if (!enabled) {
    handStatusText.value = '手部框已关闭'
  }
})

const resetControlTracking = (releaseLatch = true) => {
  controlCandidate = ''
  controlStableCount = 0
  voteBuffer = []
  if (releaseLatch) controlLatchedGesture = ''
}

// ==================== 浏览器端手部检测 ====================

const clearHandOverlay = () => {
  const canvas = handCanvasRef.value
  if (canvas) {
    const context = canvas.getContext('2d')
    context?.clearRect(0, 0, canvas.width, canvas.height)
  }
  handCount = 0
  resetControlTracking()
}

const ensureHandLandmarker = async () => {
  if (handLandmarker || handLoadPromise) return
  handStatusText.value = '手部模型加载中…'
  handLoadPromise = (async () => {
    const { FilesetResolver, HandLandmarker } = await import('@mediapipe/tasks-vision')
    const vision = await FilesetResolver.forVisionTasks('/mediapipe/wasm')
    const detector = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: '/models/hand_landmarker.task',
        delegate: 'GPU'
      },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.6,
      minHandPresenceConfidence: 0.6,
      minTrackingConfidence: 0.5
    })
    if (isUnmounted) {
      detector.close()
      return
    }
    handLandmarker = detector
    handStatusText.value = handTrackingEnabled.value ? '等待检测手部' : '手部框已关闭'
  })().catch((error) => {
    console.error('加载手部检测模型失败:', error)
    handStatusText.value = '手部检测加载失败，请重新开关手部框'
  }).finally(() => {
    handLoadPromise = null
  })
  return handLoadPromise
}

const drawHandBoxes = (hands) => {
  const canvas = handCanvasRef.value
  const video = videoRef.value
  if (!canvas || !video?.videoWidth) return
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
  }
  const context = canvas.getContext('2d')
  context.clearRect(0, 0, canvas.width, canvas.height)
  handCount = hands.length
  handStatusText.value = hands.length ? `检测到 ${hands.length} 只手` : '未检测到手部'

  if (!hands.length) {
    resetControlTracking()
    if (controlEnabled.value) controlStatus.value = '未检测到手，不会执行电脑操作'
    return
  }

  hands.forEach((landmarks, index) => {
    const xs = landmarks.map((point) => point.x * canvas.width)
    const ys = landmarks.map((point) => point.y * canvas.height)
    const padding = Math.max(8, canvas.width * 0.015)
    const left = Math.max(0, Math.min(...xs) - padding)
    const top = Math.max(0, Math.min(...ys) - padding)
    const right = Math.min(canvas.width, Math.max(...xs) + padding)
    const bottom = Math.min(canvas.height, Math.max(...ys) + padding)
    const color = index === 0 ? '#9fd8b8' : '#d3d5db'

    context.strokeStyle = color
    context.lineWidth = Math.max(2, canvas.width / 320)
    context.strokeRect(left, top, right - left, bottom - top)
    context.fillStyle = color
    const radius = Math.max(2, canvas.width / 360)
    landmarks.forEach((point) => {
      context.beginPath()
      context.arc(point.x * canvas.width, point.y * canvas.height, radius, 0, Math.PI * 2)
      context.fill()
    })
  })
}

const detectHands = (now) => {
  const video = videoRef.value
  if (!handLandmarker || !isCameraOn.value || !video || video.readyState < 2) return
  if (now - lastHandDetectionAt < HAND_DETECT_INTERVAL || video.currentTime === lastVideoTime) return
  lastHandDetectionAt = now
  lastVideoTime = video.currentTime
  try {
    const result = handLandmarker.detectForVideo(video, now)
    // 无论是否显示手部框，都保存关键点供抓帧时裁剪 ROI
    lastHandLandmarks = result.landmarks || []
    if (handTrackingEnabled.value) drawHandBoxes(lastHandLandmarks)
    else handCount = lastHandLandmarks.length
  } catch (error) {
    console.error('手部检测失败:', error)
    lastHandLandmarks = null
    clearHandOverlay()
    handStatusText.value = '手部检测暂不可用'
  }
}

// ==================== 摄像头控制 ====================

const measureFps = () => {
  frameCount += 1
  const now = performance.now()
  detectHands(now)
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
    if (handTrackingEnabled.value) ensureHandLandmarker()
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
  clearHandOverlay()
  handStatusText.value = handTrackingEnabled.value ? '手部检测待启动' : '手部框已关闭'
  controlEnabled.value = false
  controlStatus.value = '控制已关闭'
  statusText.value = '摄像头已关闭'
}

// ==================== 实时识别 ====================

const toggleRecognizing = () => {
  isRecognizing.value ? stopRecognizing() : startRecognizing()
}

const startRecognizing = () => {
  if (!isCameraOn.value) return
  isRecognizing.value = true
  // 识别依赖手部框裁剪 ROI，无论是否显示框都要加载检测器
  ensureHandLandmarker()
  statusText.value = '识别中：自动裁剪手部区域 · 每 0.25 秒抓帧（' + modelName.value + '）'
  timer = setInterval(captureAndPredict, INTERVAL)
  captureAndPredict()
}

const stopRecognizing = () => {
  isRecognizing.value = false
  if (timer) {
    clearInterval(timer)
    timer = null
  }
  resetControlTracking()
  if (controlEnabled.value) {
    controlEnabled.value = false
    controlStatus.value = '控制已关闭'
  }
  if (isCameraOn.value) statusText.value = '已停止识别'
}

// 按手部关键点裁剪正方形 ROI：图像里手占比越高，识别越准
// （实测手只占画面 25% 时，整帧直送 56%，裁剪 ROI 后 85%）
const cropHandRoi = (source) => {
  const landmarks = lastHandLandmarks?.[0]
  if (!landmarks?.length) return null
  const w = source.width, h = source.height
  const xs = landmarks.map((point) => point.x * w)
  const ys = landmarks.map((point) => point.y * h)
  const left = Math.min(...xs), right = Math.max(...xs)
  const top = Math.min(...ys), bottom = Math.max(...ys)
  const span = Math.max(right - left, bottom - top)
  if (span < 24) return null
  // 四周留 25% 余量，保证指尖/手腕不被切掉；裁成正方形匹配中心裁剪预处理
  const side = Math.min(Math.round(span * 1.5), Math.min(w, h))
  if (side < 32) return null
  const cx = (left + right) / 2, cy = (top + bottom) / 2
  const sx = Math.max(0, Math.min(w - side, Math.round(cx - side / 2)))
  const sy = Math.max(0, Math.min(h - side, Math.round(cy - side / 2)))
  const roi = document.createElement('canvas')
  roi.width = side
  roi.height = side
  roi.getContext('2d').drawImage(source, sx, sy, side, side, 0, 0, side, side)
  return roi
}

// 抓当前帧 → 裁剪手部 ROI → 编码 JPEG → POST /predict?model=xxx
const captureAndPredict = () => {
  const video = videoRef.value
  if (isPredicting || !isRecognizing || !video || !video.videoWidth) return
  isPredicting = true

  const fullFrame = document.createElement('canvas')
  const scale = Math.min(1, CAPTURE_MAX_WIDTH / video.videoWidth)
  fullFrame.width = Math.round(video.videoWidth * scale)
  fullFrame.height = Math.round(video.videoHeight * scale)
  // 画面镜像只是观看体验，送给模型的始终是原始（未镜像）图像
  fullFrame.getContext('2d').drawImage(video, 0, 0, fullFrame.width, fullFrame.height)
  const canvas = cropHandRoi(fullFrame) || fullFrame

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
  // 低置信度帧不更新 HUD，避免无手/半只手时的乱跳误导用户
  if (record.confidence >= 0.5) {
    currentGesture.value = record.gesture_name
    currentConfidence.value = record.confidence
  } else {
    currentGesture.value = ''
    currentConfidence.value = record.confidence
  }
  emit('recognized', record)
  if (controlEnabled.value) processGestureControl(record)

  // 多数投票：窗口内至少 2 帧高置信度同意才落文字，滤掉单帧抖动误判
  voteBuffer.push({ gesture: record.gesture_name, confidence: record.confidence })
  if (voteBuffer.length > VOTE_WINDOW) voteBuffer.shift()
  const valid = voteBuffer.filter((item) => item.confidence >= MIN_CONFIDENCE)
  if (valid.length < 2) return
  const tally = {}
  valid.forEach((item) => { tally[item.gesture] = (tally[item.gesture] || 0) + 1 })
  const [winner, votes] = Object.entries(tally).sort((a, b) => b[1] - a[1])[0]
  if (votes < 2 || winner === lastAppended) return

  lastAppended = winner
  sentence.value += winner
  recentGestures.value = [...recentGestures.value, winner].slice(-8)
  if (speakEnabled.value) speak(winner)
}

// ==================== 手势控制本机电脑 ====================

const setControlEnabled = (enabled) => {
  controlEnabled.value = enabled
  resetControlTracking()
  if (!enabled) {
    controlStatus.value = '控制已关闭'
    return
  }

  // 电脑控制必须同时有手部检测结果，避免无手画面的模型输出触发按键
  handTrackingEnabled.value = true
  ensureHandLandmarker()
  if (!isRecognizing.value) startRecognizing()
  controlStatus.value = handCount ? '等待稳定手势' : '请将手放入画面'
}

const getControlConfig = (gestureName) => gestureControls.value.find((item) =>
  item.gesture === gestureName || item.aliases.includes(gestureName)
)

const getActionLabel = (action) =>
  CONTROL_ACTIONS.find((option) => option.value === action)?.label || action

const processGestureControl = async (record) => {
  if (!controlEnabled.value || !isRecognizing.value) return
  if (!handLandmarker || !handTrackingEnabled.value || handCount === 0) {
    resetControlTracking()
    controlStatus.value = handTrackingEnabled.value ? '等待手部检测，不会执行电脑操作' : '请先开启手部框'
    return
  }

  const config = getControlConfig(record.gesture_name)
  if (record.confidence < CONTROL_MIN_CONFIDENCE) {
    // 低置信度只打断连续计数，不解除已执行手势的锁存，防止抖动造成二次按键
    resetControlTracking(false)
    controlStatus.value = '等待高置信度的已映射手势'
    return
  }
  if (!config?.action || config.action === 'none') {
    resetControlTracking()
    controlStatus.value = config?.action === 'none' ? `${record.gesture_name} 未绑定电脑操作` : '等待高置信度的已映射手势'
    return
  }

  if (controlLatchedGesture === record.gesture_name) {
    controlStatus.value = `${record.gesture_name} 已执行；请收回手或更换手势后再试`
    return
  }

  if (controlCandidate === record.gesture_name) {
    controlStableCount += 1
  } else {
    controlCandidate = record.gesture_name
    controlStableCount = 1
  }

  if (controlStableCount < CONTROL_STABLE_FRAMES) {
    controlStatus.value = `${record.gesture_name} 稳定确认中 ${controlStableCount}/${CONTROL_STABLE_FRAMES}`
    return
  }

  const now = Date.now()
  if (now - lastControlAt < CONTROL_COOLDOWN) {
    controlStatus.value = '动作冷却中，暂不重复执行'
    return
  }
  if (controlBusy) return

  controlBusy = true
  controlLatchedGesture = record.gesture_name
  lastControlAt = now
  const actionLabel = getActionLabel(config.action)
  try {
    await api.post('/control/actions', { action: config.action })
    lastControlText.value = `${record.gesture_name} → ${actionLabel}`
    controlStatus.value = `已执行：${actionLabel}`
  } catch (error) {
    controlLatchedGesture = ''
    controlStatus.value = '执行失败：' + (error.response?.data?.detail || '请确认本机后端和控制依赖正常')
  } finally {
    controlBusy = false
  }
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

// 组件销毁前释放摄像头、定时器和手部检测资源
onBeforeUnmount(() => {
  isUnmounted = true
  stopCamera()
  handLandmarker?.close()
  handLandmarker = null
})
</script>
