import { useQuery, useQueryClient } from '@tanstack/react-query'
import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { api, type User, type Workspace } from './api'

type Ctx = {
  user: User
  workspaces: Workspace[]
  workspace: Workspace
  setWorkspaceId: (id: string) => void
}

const SessionCtx = createContext<Ctx | null>(null)
const KEY = 'kerniq.workspace'

export function SessionProvider({ user, children }: { user: User; children: ReactNode }) {
  const { data: workspaces = [] } = useQuery({ queryKey: ['workspaces'], queryFn: api.workspaces })
  const [id, setId] = useState(() => localStorage.getItem(KEY))
  const workspace = workspaces.find((w) => w.id === id) ?? workspaces[0]
  useEffect(() => {
    if (workspace) localStorage.setItem(KEY, workspace.id)
  }, [workspace])
  if (!workspace) return null
  return (
    <SessionCtx.Provider value={{ user, workspaces, workspace, setWorkspaceId: setId }}>{children}</SessionCtx.Provider>
  )
}

export function useSession() {
  const ctx = useContext(SessionCtx)
  if (!ctx) throw new Error('useSession outside SessionProvider')
  return ctx
}

export function useSignOut() {
  const qc = useQueryClient()
  return async () => {
    await api.logout()
    qc.clear()
    window.location.href = '/login'
  }
}
