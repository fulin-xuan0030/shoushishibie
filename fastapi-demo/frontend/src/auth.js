import { reactive } from 'vue'
import api from './api'

const readUser = () => {
  try {
    return JSON.parse(localStorage.getItem('sign_user'))
  } catch {
    return null
  }
}

export const authState = reactive({
  user: readUser(),
  ready: false
})

export const setSession = (data) => {
  localStorage.setItem('sign_token', data.access_token)
  localStorage.setItem('sign_user', JSON.stringify(data.user))
  authState.user = data.user
}

export const clearSession = () => {
  localStorage.removeItem('sign_token')
  localStorage.removeItem('sign_user')
  authState.user = null
}

export const restoreSession = async () => {
  if (!localStorage.getItem('sign_token')) {
    clearSession()
    authState.ready = true
    return
  }
  try {
    const { data } = await api.get('/auth/me')
    authState.user = data
    localStorage.setItem('sign_user', JSON.stringify(data))
  } catch {
    clearSession()
  } finally {
    authState.ready = true
  }
}

export const portalFor = (user) => user?.role === 'admin' ? '/admin' : '/user'
