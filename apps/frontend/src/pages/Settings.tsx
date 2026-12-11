import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Building2, KeyRound, ScrollText, Server, ShieldCheck, Users, X } from 'lucide-react'
import type { ReactNode } from 'react'
import { useState } from 'react'
import { AccountActions, AuditPanel, SecurityPanel, TokensPanel } from '@/components/AccountSettings'
import { NavLink, Navigate, useParams } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { Button } from '@/components/ui/button'
import { Field, Input } from '@/components/ui/input'
import { Badge, ErrorText, Panel } from '@/components/ui/misc'
import { api, type Role } from '@/lib/api'
import { useSession } from '@/lib/session'
import { cn } from '@/lib/utils'

type Section = { id: string; label: string; icon: ReactNode; title: string; description: string; admin?: boolean }
const GROUPS: { label: string; sections: Section[] }[] = [
  { label: 'Account', sections: [
    { id: 'security', label: 'Sign-in and security', icon: <ShieldCheck />, title: 'Sign-in and security', description: 'Your password and two-factor sign-in.' },
    { id: 'tokens', label: 'API tokens', icon: <KeyRound />, title: 'API tokens', description: 'Personal tokens for scripts that call the Kerniq REST API.' },
  ] },
  { label: 'Workspace', sections: [
    { id: 'workspace', label: 'General', icon: <Building2 />, title: 'Workspace', description: 'The name everyone in this workspace sees.' },
    { id: 'members', label: 'Members', icon: <Users />, title: 'Members', description: 'Who can open this workspace, and what they can change.' },
  ] },
  { label: 'Server', sections: [
    { id: 'accounts', label: 'Accounts', icon: <Server />, title: 'Server accounts', description: 'Everyone with an account on this Kerniq server. Only admins see this.', admin: true },
    { id: 'audit', label: 'Audit log', icon: <ScrollText />, title: 'Audit log', description: 'Sign-ins and every change, newest first. Only admins see this.', admin: true },
  ] },
]

export function SettingsPage() {
  const { workspace, user } = useSession()
  const { section } = useParams()
  const groups = GROUPS.map((g) => ({ ...g, sections: g.sections.filter((s) => !s.admin || user.is_admin) })).filter((g) => g.sections.length)
  const current = groups.flatMap((g) => g.sections).find((s) => s.id === section)
  if (!current) return <Navigate to="/settings/security" replace />  // also /settings itself
  return (
    <>
      <PageHeader title="Settings" crumbs={workspace.name} />
      <div className="flex gap-10 px-8 py-6 max-md:flex-col max-md:gap-5 max-md:px-4">
        <nav aria-label="Settings" className="w-56 shrink-0 self-start md:sticky md:top-6 max-md:w-full max-md:overflow-x-auto">
          <div className="flex flex-col gap-5 max-md:flex-row max-md:gap-4">
            {groups.map((g) => (
              <div key={g.label} className="max-md:flex max-md:items-center max-md:gap-1">
                <p className="mb-1.5 px-2.5 text-[11px] font-medium text-faint max-md:hidden">{g.label}</p>
                <ul className="space-y-0.5 max-md:flex max-md:gap-1 max-md:space-y-0">
                  {g.sections.map((s) => (
                    <li key={s.id}>
                      <NavLink
                        to={`/settings/${s.id}`}
                        className={({ isActive }) => cn(
                          'flex h-8 items-center gap-2.5 whitespace-nowrap rounded-md px-2.5 text-[13px] [&_svg]:size-4 [&_svg]:shrink-0',
                          isActive ? 'bg-hover font-medium text-fg [&_svg]:text-accent' : 'text-dim hover:bg-hover/60 hover:text-fg',
                        )}
                      >
                        {s.icon}{s.label}
                      </NavLink>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </nav>
        <div className="min-w-0 max-w-3xl flex-1 space-y-5">
          <header>
            <h2 className="text-lg font-semibold tracking-[-0.01em]">{current.title}</h2>
            <p className="mt-0.5 text-[13px] text-dim">{current.description}</p>
          </header>
          {current.id === 'security' && <SecurityPanel user={user} />}
          {current.id === 'tokens' && <TokensPanel />}
          {current.id === 'workspace' && <WorkspaceSection />}
          {current.id === 'members' && <MembersSection />}
          {current.id === 'accounts' && <AccountsSection />}
          {current.id === 'audit' && <AuditPanel />}
        </div>
      </div>
    </>
  )
}

function WorkspaceSection() {
  const { workspace } = useSession()
  const qc = useQueryClient()
  const canManage = workspace.role === 'owner' || workspace.role === 'admin'
  const [wsName, setWsName] = useState(workspace.name)
  const rename = useMutation({ mutationFn: () => api.updateWorkspace(workspace.id, { name: wsName }), onSuccess: () => qc.invalidateQueries({ queryKey: ['workspaces'] }) })
  return (
    <Panel title="Workspace">
          <form className="flex items-end gap-3 p-4" onSubmit={(e) => { e.preventDefault(); rename.mutate() }}>
            <div className="flex-1"><Field label="Name"><Input value={wsName} onChange={(e) => setWsName(e.target.value)} disabled={!canManage} required /></Field></div>
            {canManage && <Button variant="primary" disabled={rename.isPending || wsName === workspace.name}>Rename</Button>}
          </form>
          <div className="px-4 pb-4"><ErrorText error={rename.error} /></div>
        </Panel>

  )
}

function MembersSection() {
  const { workspace } = useSession()
  const qc = useQueryClient()
  const canManage = workspace.role === 'owner' || workspace.role === 'admin'
  const [invite, setInvite] = useState({ email: '', role: 'member' as Role })
  const members = useQuery({ queryKey: ['members', workspace.id], queryFn: () => api.members(workspace.id) })
  const add = useMutation({ mutationFn: () => api.addMember(workspace.id, invite), onSuccess: () => { setInvite({ email: '', role: 'member' }); qc.invalidateQueries({ queryKey: ['members'] }) } })
  const setRole = useMutation({ mutationFn: (v: { uid: string; role: Role }) => api.setRole(workspace.id, v.uid, v.role), onSuccess: () => qc.invalidateQueries({ queryKey: ['members'] }) })
  const remove = useMutation({ mutationFn: (uid: string) => api.removeMember(workspace.id, uid), onSuccess: () => qc.invalidateQueries({ queryKey: ['members'] }) })
  return (
    <Panel>
          <ul className="divide-y divide-line">
            {members.data?.map((m) => (
              <li key={m.user.id} className="flex items-center gap-3 px-4 py-2.5">
                <span className="grid size-7 place-items-center rounded-full bg-hover text-xs font-semibold">{m.user.name.slice(0, 1).toUpperCase()}</span>
                <span className="min-w-0 flex-1"><span className="block font-medium">{m.user.name}</span><span className="block text-xs text-faint">{m.user.email}</span></span>
                {canManage && m.role !== 'owner' ? (
                  <select aria-label={`Role of ${m.user.name}`} value={m.role} onChange={(e) => setRole.mutate({ uid: m.user.id, role: e.target.value as Role })}
                    className="h-7 rounded-md border border-line bg-canvas px-2 text-[12px]">
                    <option value="admin">Admin</option><option value="member">Member</option><option value="viewer">Viewer</option>
                  </select>
                ) : <Badge>{m.role}</Badge>}
                {canManage && m.role !== 'owner' && (
                  <Button size="icon" variant="ghost" aria-label={`Remove ${m.user.name}`} onClick={() => remove.mutate(m.user.id)}><X /></Button>
                )}
              </li>
            ))}
          </ul>
          {canManage && (
            <form className="flex items-end gap-2 border-t border-line p-4" onSubmit={(e) => { e.preventDefault(); add.mutate() }}>
              <div className="flex-1"><Field label="Add someone with an account on this server"><Input type="email" placeholder="name@company.com" value={invite.email} onChange={(e) => setInvite({ ...invite, email: e.target.value })} required /></Field></div>
              <select aria-label="Role" value={invite.role} onChange={(e) => setInvite({ ...invite, role: e.target.value as Role })} className="h-8 rounded-md border border-line bg-canvas px-2 text-[13px]">
                <option value="member">Member</option><option value="admin">Admin</option><option value="viewer">Viewer (read only)</option>
              </select>
              <Button variant="primary" disabled={add.isPending}>Add member</Button>
            </form>
          )}
          <div className="px-4 pb-3"><ErrorText error={add.error ?? remove.error ?? setRole.error} /></div>
        </Panel>

  )
}

function AccountsSection() {
  const { user } = useSession()
  const qc = useQueryClient()
  const [newUser, setNewUser] = useState({ name: '', email: '', password: '' })
  const users = useQuery({ queryKey: ['users'], queryFn: api.users })
  const create = useMutation({ mutationFn: () => api.createUser(newUser), onSuccess: () => { setNewUser({ name: '', email: '', password: '' }); qc.invalidateQueries({ queryKey: ['users'] }) } })
  return (
    <Panel>
            <ul className="divide-y divide-line">
              {users.data?.map((u) => (
                <li key={u.id} className="flex items-center justify-between px-4 py-2">
                  <span>{u.name} <span className="text-xs text-faint">{u.email}</span></span>
                  <span className="flex items-center gap-2">{u.is_admin && <Badge>admin</Badge>}{u.id !== user.id && <AccountActions u={u} />}</span>
                </li>
              ))}
            </ul>
            <form className="grid grid-cols-[1fr_1fr_1fr_auto] items-end gap-2 border-t border-line p-4" onSubmit={(e) => { e.preventDefault(); create.mutate() }}>
              <Field label="Name"><Input value={newUser.name} onChange={(e) => setNewUser({ ...newUser, name: e.target.value })} required /></Field>
              <Field label="Email"><Input type="email" value={newUser.email} onChange={(e) => setNewUser({ ...newUser, email: e.target.value })} required /></Field>
              <Field label="Temporary password"><Input type="password" minLength={8} value={newUser.password} onChange={(e) => setNewUser({ ...newUser, password: e.target.value })} required /></Field>
              <Button variant="primary" disabled={create.isPending}>Create account</Button>
            </form>
            <div className="px-4 pb-3"><ErrorText error={create.error} /></div>
          </Panel>
  )
}
