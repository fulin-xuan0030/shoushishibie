<template>
  <main class="auth-page">
    <section class="auth-intro">
      <div class="brand-mark">Sign<span>Voice</span></div>
      <span class="kicker">无障碍沟通 · 账号体系</span>
      <h1>{{ adminEntry ? '管理端登录' : '让手语被听见' }}</h1>
      <p>{{ adminEntry ? '统一管理识别记录、用户权限、运行统计与默认模型。' : '登录后使用手语翻译、语音字幕，并管理自己的识别记录。' }}</p>
      <div class="portal-switch">
        <router-link :class="{ active: !adminEntry }" :to="{ path: '/login', query: { redirect: '/user' } }">用户端</router-link>
        <router-link :class="{ active: adminEntry }" :to="{ path: '/login', query: { redirect: '/admin' } }">管理端</router-link>
      </div>
    </section>
    <section class="auth-panel">
      <div class="auth-tabs"><button :class="{ active: mode === 'login' }" @click="mode = 'login'">登录</button><button v-if="!adminEntry" :class="{ active: mode === 'register' }" @click="mode = 'register'">注册</button></div>
      <h2>{{ mode === 'login' ? '欢迎回来' : '创建用户账号' }}</h2>
      <p class="auth-hint">{{ mode === 'login' ? '使用账号密码进入系统' : '注册后自动登录，管理员账号由管理端创建' }}</p>
      <form @submit.prevent="submit">
        <label class="form-label" for="username">用户名</label>
        <input id="username" v-model.trim="form.username" class="form-control" minlength="3" maxlength="30" autocomplete="username" required placeholder="至少 3 个字符">
        <label class="form-label mt-3" for="password">密码</label>
        <input id="password" v-model="form.password" class="form-control" type="password" minlength="6" maxlength="72" :autocomplete="mode === 'login' ? 'current-password' : 'new-password'" required placeholder="至少 6 个字符">
        <div v-if="error" class="form-message error">{{ error }}</div>
        <button class="btn btn-primary auth-submit" type="submit" :disabled="loading">{{ loading ? '请稍候…' : (mode === 'login' ? '登 录' : '注册并登录') }}</button>
      </form>
      <div class="auth-security">账号权限由后端验证 · 识别记录按用户隔离</div>
    </section>
  </main>
</template>

<script setup>
import { computed, reactive, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import api from '../api'
import { portalFor, setSession } from '../auth'
const route = useRoute()
const router = useRouter()
const mode = ref('login')
const loading = ref(false)
const error = ref('')
const form = reactive({ username: '', password: '' })
const adminEntry = computed(() => route.query.redirect === '/admin')
const submit = async () => {
  loading.value = true
  error.value = ''
  try {
    const { data } = await api.post(mode.value === 'login' ? '/auth/login' : '/auth/register', form)
    setSession(data)
    const requested = typeof route.query.redirect === 'string' && route.query.redirect.startsWith('/') ? route.query.redirect : portalFor(data.user)
    router.push(requested === '/admin' && data.user.role !== 'admin' ? '/user' : requested)
  } catch (err) {
    const detail = err.response?.data?.detail
    error.value = typeof detail === 'string' ? detail : '操作失败，请检查输入和后端服务'
  } finally { loading.value = false }
}
</script>
