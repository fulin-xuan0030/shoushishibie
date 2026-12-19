<template>
  <header class="frame">
    <a class="logo" href="#top" aria-label="手语识别系统">
      <svg viewBox="0 0 40 60" fill="none" stroke="currentColor" stroke-width="1.2" aria-hidden="true">
        <circle cx="20" cy="30" r="13" stroke-dasharray="62 12 3 12" />
        <circle cx="20" cy="30" r="6" stroke-opacity=".55" />
        <path d="M20 20v-8M20 48v-8" stroke-opacity=".45" />
      </svg>
      <span>Sign<br>Voice</span>
    </a>
    <div class="hair"></div>
    <nav class="nav">
      <a href="#sign">01 · 手语翻译<em>Sign → Speech</em></a>
      <a href="#voice">02 · 语音字幕<em>Speech → Text</em></a>
      <a href="#records">03 · 我的记录<em>My Records</em></a>
    </nav>
    <div class="frame-status account-status">
      <span class="status-dot" :class="connected ? 'is-ok' : 'is-bad'"></span>
      <span>{{ authState.user?.username }}</span>
      <button class="text-button" @click="showPassword = true">改密</button>
      <button class="text-button" @click="logout">退出</button>
    </div>
  </header>

  <main id="top" class="app-shell">
    <section class="hero">
      <span class="kicker">用户端 · 实时识别</span>
      <h1 class="display"><span class="line">让手语</span><span class="line">被听见</span></h1>
      <p class="lede">摄像头把手语实时转成文字并朗读，对方开口时实时转成大字幕。识别记录只属于当前账号。</p>
      <div class="meta-row"><span>摄像头识别手势</span><span>双手实时框选</span><span>手势控制电脑</span><span>文字实时拼接</span><span>语音播报</span><span>语音转大字幕</span><span>个人记录可修正</span></div>
      <div class="model-bar">
        <span class="status-dot" :class="connected ? 'is-ok' : 'is-bad'"></span>
        <span class="model-status">{{ connected ? '后端已连接' : '后端未连接' }}</span>
        <span class="model-divider"></span>
        <label class="model-label" for="modelSelect">识别模型</label>
        <select id="modelSelect" v-model="model" class="model-select">
          <option v-for="item in models" :key="item.key" :value="item.key" :disabled="!item.available">
            {{ item.name }}{{ item.available ? '' : '（权重缺失）' }}
          </option>
        </select>
        <router-link v-if="authState.user?.role === 'admin'" class="admin-entry" to="/admin">管理端 →</router-link>
      </div>
    </section>

    <CameraTranslator :model="model" @recognized="onRecognized" />
    <VoiceSubtitle />
    <RecordList ref="recordListRef" />
    <footer class="app-footer"><span>Hand Talk · User Portal</span><span>个人识别记录仅本人与管理员可见</span></footer>
  </main>

  <div v-if="showPassword" class="modal-backdrop-custom" @click.self="showPassword = false"></div>
  <div v-if="showPassword" class="modal d-block" tabindex="-1" role="dialog">
    <div class="modal-dialog modal-dialog-centered"><div class="modal-content">
      <div class="modal-header"><h5 class="modal-title">修改密码</h5><button class="btn-close" @click="showPassword = false"></button></div>
      <div class="modal-body"><form @submit.prevent="changePassword">
        <label class="form-label">原密码</label><input v-model="passwordForm.old_password" type="password" class="form-control" required>
        <label class="form-label mt-3">新密码</label><input v-model="passwordForm.new_password" type="password" class="form-control" minlength="6" required>
        <div v-if="passwordMessage" class="form-message">{{ passwordMessage }}</div>
        <button class="btn btn-primary mt-3" type="submit">保存新密码</button>
      </form></div>
    </div></div>
  </div>
</template>

<script setup>
import { onMounted, reactive, ref } from 'vue'
import { useRouter } from 'vue-router'
import CameraTranslator from '../components/CameraTranslator.vue'
import VoiceSubtitle from '../components/VoiceSubtitle.vue'
import RecordList from '../components/RecordList.vue'
import api from '../api'
import { authState, clearSession } from '../auth'

const router = useRouter()
const recordListRef = ref(null)
const models = ref([])
const model = ref('resnet18')
const connected = ref(false)
const showPassword = ref(false)
const passwordMessage = ref('')
const passwordForm = reactive({ old_password: '', new_password: '' })

const loadModels = async () => {
  try {
    const { data } = await api.get('/models')
    models.value = data.models
    model.value = data.default || data.models[0]?.key || 'resnet18'
    connected.value = true
  } catch {
    connected.value = false
  }
}
const onRecognized = () => recordListRef.value?.fetchRecords()
const logout = () => { clearSession(); router.push('/login') }
const changePassword = async () => {
  passwordMessage.value = ''
  try {
    await api.post('/auth/change-password', passwordForm)
    passwordMessage.value = '密码修改成功'
    passwordForm.old_password = ''
    passwordForm.new_password = ''
  } catch (error) {
    passwordMessage.value = error.response?.data?.detail || '修改失败'
  }
}
onMounted(loadModels)
</script>
