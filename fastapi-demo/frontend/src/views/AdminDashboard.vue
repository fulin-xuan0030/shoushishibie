<template>
  <div class="admin-layout">
    <aside class="admin-sidebar">
      <div class="brand-mark">Sign<span>Voice</span></div>
      <div class="admin-caption">管理控制台</div>
      <nav class="admin-nav">
        <button v-for="item in tabs" :key="item.key" :class="{ active: tab === item.key }" @click="switchTab(item.key)">
          <span>{{ item.num }}</span>{{ item.label }}
        </button>
      </nav>
      <div class="admin-sidebar-foot">权限受后端保护<br>数据更新于 {{ updatedAt || '—' }}</div>
    </aside>

    <main class="admin-main">
      <header class="admin-topbar">
        <div><span class="kicker">Administration</span><h1>{{ currentTab.label }}</h1></div>
        <div class="admin-account">
          <router-link to="/user">用户端</router-link>
          <span>{{ authState.user?.username }} · 管理员</span>
          <button class="text-button" @click="logout">退出</button>
        </div>
      </header>

      <div v-if="message" class="admin-message">{{ message }}</div>

      <section v-if="tab === 'overview'" class="admin-section">
        <div class="stat-grid">
          <article><span>累计识别</span><strong>{{ stats.total_records ?? '—' }}</strong><small>全部识别记录</small></article>
          <article><span>今日识别</span><strong>{{ stats.today_records ?? '—' }}</strong><small>今日新增记录</small></article>
          <article><span>注册用户</span><strong>{{ stats.total_users ?? '—' }}</strong><small>含管理员账号</small></article>
          <article><span>启用账号</span><strong>{{ stats.active_users ?? '—' }}</strong><small>当前可登录账号</small></article>
        </div>
        <div class="dashboard-grid">
          <div class="card"><div class="card-body"><div class="panel-title">近 7 日识别趋势 <button class="text-button" @click="loadStats">刷新</button></div>
            <div class="daily-chart">
              <div v-for="day in stats.daily || []" :key="day.date" class="daily-column">
                <span>{{ day.count }}</span><div class="bar-track"><i :style="{ height: barHeight(day.count) }"></i></div><small>{{ day.date.slice(5) }}</small>
              </div>
            </div>
          </div></div>
          <div class="card"><div class="card-body"><div class="panel-title">常用手势</div>
            <div v-for="item in stats.gestures || []" :key="item[0]" class="rank-row"><span>{{ item[0] }}</span><div><i :style="{ width: rankWidth(item[1], stats.gestures) }"></i></div><strong>{{ item[1] }}</strong></div>
            <div v-if="!stats.gestures?.length" class="empty-state">暂无识别数据</div>
          </div></div>
        </div>
        <div class="card"><div class="card-body"><div class="panel-title">模型使用分布</div><div class="model-pills"><span v-for="item in stats.models || []" :key="item[0]">{{ modelName(item[0]) }} <strong>{{ item[1] }}</strong></span></div></div></div>
      </section>

      <section v-else-if="tab === 'hardcases'" class="admin-section"><HardCaseReview /></section>

      <section v-else-if="tab === 'experiments'" class="admin-section"><TrainingExperiments /></section>

      <section v-else-if="tab === 'records'" class="admin-section"><RecordList admin /></section>

      <section v-else-if="tab === 'users'" class="admin-section">
        <div class="card"><div class="card-body"><div class="panel-title">创建账号</div>
          <form class="create-user-form" @submit.prevent="createUser">
            <input v-model.trim="newUser.username" class="form-control" placeholder="用户名（至少 3 个字符）" minlength="3" required>
            <input v-model="newUser.password" class="form-control" type="password" placeholder="初始密码（至少 6 个字符）" minlength="6" required>
            <select v-model="newUser.role" class="form-select"><option value="user">普通用户</option><option value="admin">管理员</option></select>
            <button class="btn btn-primary" type="submit">创建账号</button>
          </form>
        </div></div>
        <div class="card"><div class="card-body"><div class="panel-title">账号列表 <button class="text-button" @click="loadUsers">刷新</button></div>
          <div class="table-responsive"><table class="table align-middle"><thead><tr><th>ID</th><th>用户名</th><th>角色</th><th>状态</th><th>最近登录</th><th>创建时间</th><th>操作</th></tr></thead>
            <tbody><tr v-for="user in users" :key="user.id"><td>{{ user.id }}</td><td>{{ user.username }}</td>
              <td><select class="form-select form-select-sm" :value="user.role" :disabled="user.id === authState.user?.id" @change="updateUser(user, { role: $event.target.value })"><option value="user">普通用户</option><option value="admin">管理员</option></select></td>
              <td><button class="status-badge" :class="{ off: !user.is_active }" :disabled="user.id === authState.user?.id" @click="updateUser(user, { is_active: !user.is_active })">{{ user.is_active ? '启用中' : '已停用' }}</button></td>
              <td>{{ formatTime(user.last_login_at) }}</td><td>{{ formatTime(user.created_at) }}</td>
              <td><div class="table-actions"><button class="btn btn-sm btn-outline-secondary" @click="resetPassword(user)">重置密码</button><button class="btn btn-sm btn-danger" :disabled="user.id === authState.user?.id" @click="deleteUser(user)">删除</button></div></td>
            </tr></tbody></table></div>
        </div></div>
      </section>

      <section v-else class="admin-section">
        <div class="card model-config-card"><div class="card-body"><div class="panel-title">系统默认识别模型</div>
          <p class="section-description">新打开的用户端将使用此默认模型。用户仍可在本次会话中切换其他已就绪模型。</p>
          <div class="model-options"><label v-for="item in models" :key="item.key" :class="{ selected: defaultModel === item.key, disabled: !item.available }">
            <input v-model="defaultModel" type="radio" :value="item.key" :disabled="!item.available"><span>{{ item.name }}</span><small>{{ item.available ? '权重已就绪' : '权重缺失' }}</small>
          </label></div>
          <button class="btn btn-primary mt-4" :disabled="!defaultModel" @click="saveModel">保存默认模型</button>
        </div></div>
      </section>
    </main>
  </div>
</template>

<script setup>
import { computed, onMounted, reactive, ref } from 'vue'
import { useRouter } from 'vue-router'
import api from '../api'
import { authState, clearSession } from '../auth'
import RecordList from '../components/RecordList.vue'
import HardCaseReview from '../components/HardCaseReview.vue'
import TrainingExperiments from '../components/TrainingExperiments.vue'

const router = useRouter()
const tabs = [{ key: 'overview', label: '统计看板', num: '01' }, { key: 'hardcases', label: '难例回流', num: '02' }, { key: 'experiments', label: '训练实验', num: '03' }, { key: 'records', label: '识别记录', num: '04' }, { key: 'users', label: '用户管理', num: '05' }, { key: 'models', label: '模型配置', num: '06' }]
const tab = ref('overview')
const stats = ref({})
const users = ref([])
const models = ref([])
const defaultModel = ref('')
const message = ref('')
const updatedAt = ref('')
const newUser = reactive({ username: '', password: '', role: 'user' })
const currentTab = computed(() => tabs.find(item => item.key === tab.value))
const modelNames = { resnet18: 'ResNet18', csl_number: '中国数字手语', alexnet: 'AlexNet', mobilenetv3: 'MobileNetV3', 历史记录: '历史记录' }

const showMessage = (text) => { message.value = text; setTimeout(() => { message.value = '' }, 3000) }
const errorText = (error) => error.response?.data?.detail || '操作失败，请重试'
const loadStats = async () => { const { data } = await api.get('/admin/stats'); stats.value = data; updatedAt.value = new Date().toLocaleTimeString('zh-CN', { hour12: false }) }
const loadUsers = async () => { const { data } = await api.get('/admin/users'); users.value = data }
const loadModels = async () => { const { data } = await api.get('/models'); models.value = data.models; defaultModel.value = data.default }
const switchTab = async (key) => { tab.value = key; message.value = ''; try { if (key === 'overview') await loadStats(); if (key === 'users') await loadUsers(); if (key === 'models') await loadModels() } catch (error) { showMessage(errorText(error)) } }
const createUser = async () => { try { await api.post('/admin/users', newUser); Object.assign(newUser, { username: '', password: '', role: 'user' }); await loadUsers(); showMessage('账号创建成功') } catch (error) { showMessage(errorText(error)) } }
const updateUser = async (user, data) => { try { await api.put(`/admin/users/${user.id}`, data); await loadUsers(); showMessage('账号已更新') } catch (error) { showMessage(errorText(error)); await loadUsers() } }
const resetPassword = async (user) => { const password = prompt(`为 ${user.username} 设置新密码（至少 6 个字符）`); if (!password) return; try { await api.post(`/admin/users/${user.id}/reset-password`, { new_password: password }); showMessage('密码已重置') } catch (error) { showMessage(errorText(error)) } }
const deleteUser = async (user) => { if (!confirm(`确定删除 ${user.username} 吗？该用户的识别记录也会删除。`)) return; try { await api.delete(`/admin/users/${user.id}`); await loadUsers(); showMessage('账号已删除') } catch (error) { showMessage(errorText(error)) } }
const saveModel = async () => { try { await api.put('/admin/model', { default_model: defaultModel.value }); showMessage('默认模型已保存') } catch (error) { showMessage(errorText(error)) } }
const logout = () => { clearSession(); router.push('/login') }
const formatTime = value => value ? value.replace('T', ' ').slice(0, 19) : '从未登录'
const modelName = key => modelNames[key] || key
const barHeight = count => `${Math.max(4, count / Math.max(1, ...(stats.value.daily || []).map(day => day.count)) * 100)}%`
const rankWidth = (count, items = []) => `${count / Math.max(1, ...items.map(item => item[1])) * 100}%`

onMounted(async () => {
  try { await Promise.all([loadStats(), loadUsers(), loadModels()]) } catch (error) { showMessage(errorText(error)) }
})
</script>
