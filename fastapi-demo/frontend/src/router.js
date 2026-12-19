import { createRouter, createWebHistory } from 'vue-router'
import { authState, portalFor, restoreSession } from './auth'
import AuthPage from './views/LoginView.vue'
import UserHome from './views/UserHome.vue'
import AdminDashboard from './views/AdminDashboard.vue'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: () => portalFor(authState.user) },
    { path: '/login', component: AuthPage, meta: { public: true } },
    { path: '/user', component: UserHome },
    { path: '/admin', component: AdminDashboard, meta: { admin: true } },
    { path: '/:pathMatch(.*)*', redirect: '/' }
  ]
})

router.beforeEach(async (to) => {
  if (!authState.ready) await restoreSession()
  if (to.meta.public) {
    return authState.user ? portalFor(authState.user) : true
  }
  if (!authState.user) return { path: '/login', query: { redirect: to.fullPath } }
  if (to.meta.admin && authState.user.role !== 'admin') return '/user'
  return true
})

export default router
