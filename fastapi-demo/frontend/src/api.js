import axios from 'axios'

// 统一的 Axios 实例：/api 由 Vite 代理转发到 FastAPI（http://localhost:8000）
// 识别一帧图片后端要跑一次模型推理，超时时间给宽一点
const api = axios.create({
  baseURL: '/api',
  timeout: 20000
})

api.interceptors.request.use((config) => {
  const token = localStorage.getItem('sign_token')
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})

api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401 && !error.config.url.startsWith('/auth/login')) {
      localStorage.removeItem('sign_token')
      localStorage.removeItem('sign_user')
      window.dispatchEvent(new Event('auth-expired'))
    }
    return Promise.reject(error)
  }
)

export default api
