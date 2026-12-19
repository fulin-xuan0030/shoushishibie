<template>
  <div id="voice" class="card">
    <div class="card-body">
      <!-- ========== 标题与操作区 ========== -->
      <div class="section-head">
        <div class="section-main">
          <span class="section-num">02</span>
          <h5 class="section-title">对方说话 · 实时字幕</h5>
          <span v-if="isListening" class="listening-dot"></span>
        </div>

        <div class="d-flex align-items-center gap-2">
          <span class="section-note">{{ statusText }}</span>
          <button class="btn btn-sm btn-outline-secondary" :disabled="!finalText" @click="clearText">
            清空
          </button>
          <button
            class="btn btn-sm"
            :class="isListening ? 'btn-danger' : 'btn-primary'"
            @click="toggleListening"
          >
            {{ isListening ? '停止聆听' : '开始聆听' }}
          </button>
        </div>
      </div>

      <!-- ========== 字幕区：字号可调，听障用户看大字 ========== -->
      <div
        class="subtitle-box"
        :class="{ 'is-active': isListening }"
        :style="{ fontSize: fontSize + 'px' }"
      >
        <span>{{ finalText }}</span>
        <span class="interim">{{ interimText }}</span>
        <div v-if="!finalText && !interimText" class="subtitle-placeholder">
          点击「开始聆听」，对方说话的内容会实时显示成字幕……
        </div>
      </div>

      <!-- ========== 底部：支持提示 + 字号调节 ========== -->
      <div class="d-flex flex-wrap justify-content-between align-items-center mt-2 gap-2">
        <div class="text-muted small">{{ supportText }}</div>
        <div class="d-flex align-items-center gap-2">
          <span class="text-muted small">字号</span>
          <button class="btn btn-sm btn-outline-secondary" @click="changeFont(-2)">A-</button>
          <button class="btn btn-sm btn-outline-secondary" @click="changeFont(2)">A+</button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onBeforeUnmount } from 'vue'

// 浏览器内置语音识别：Chrome / Edge 支持（webkitSpeechRecognition）
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition
const supported = Boolean(SpeechRecognition)

const isListening = ref(false)
const finalText = ref('')
const interimText = ref('')
const statusText = ref('未开始')
const fontSize = ref(24)

let recognition = null

const supportText = computed(() =>
  supported
    ? '使用浏览器内置语音识别（中文），需要联网；识别结果只在本页显示，不上传后端'
    : '当前浏览器不支持语音识别，请改用 Chrome 或 Edge'
)

const changeFont = (delta) => {
  fontSize.value = Math.min(48, Math.max(18, fontSize.value + delta))
}

// 创建识别器（只创建一次，重复 start/stop 复用）
const ensureRecognition = () => {
  if (recognition) return recognition

  recognition = new SpeechRecognition()
  recognition.lang = 'zh-CN'          // 中文语音
  recognition.continuous = true       // 连续听，不说完一句就停
  recognition.interimResults = true   // 边说边出字幕
  recognition.maxAlternatives = 1

  // 拿到识别结果：isFinal 的追加到正文，未定稿的作为临时字幕
  recognition.onresult = (event) => {
    let interim = ''
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const result = event.results[i]
      if (result.isFinal) {
        finalText.value += result[0].transcript
      } else {
        interim += result[0].transcript
      }
    }
    interimText.value = interim
  }

  // 出错处理：权限被拒要明确告诉用户
  recognition.onerror = (event) => {
    if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
      statusText.value = '麦克风权限被拒绝，请点地址栏左侧的麦克风图标允许后重试'
      stopListening()
    } else if (event.error === 'no-speech') {
      statusText.value = '没听到声音，继续聆听中……'
    } else {
      statusText.value = '语音识别出错：' + event.error
    }
  }

  // Chrome 静音一段时间会自动结束，这里自动续上，做到「一直听」
  recognition.onend = () => {
    if (!isListening.value) return
    try {
      recognition.start()
    } catch (error) {
      console.error('重启语音识别失败:', error)
    }
  }

  return recognition
}

const toggleListening = () => {
  isListening.value ? stopListening() : startListening()
}

const startListening = () => {
  if (!supported) {
    statusText.value = '当前浏览器不支持语音识别'
    return
  }
  try {
    ensureRecognition().start()
    isListening.value = true
    statusText.value = '正在聆听对方说话……'
  } catch (error) {
    statusText.value = '启动失败：' + (error.message || '未知错误')
  }
}

const stopListening = () => {
  isListening.value = false
  interimText.value = ''
  if (recognition) recognition.stop()
  statusText.value = '已停止聆听'
}

const clearText = () => {
  finalText.value = ''
  interimText.value = ''
}

// 离开页面时停止识别，避免麦克风一直占用
onBeforeUnmount(() => stopListening())
</script>
