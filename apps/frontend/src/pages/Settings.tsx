import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { X } from 'lucide-react'
import { useState } from 'react'
import { AccountActions, AuditPanel, SecurityPanel, TokensPanel } from '@/components/AccountSettings'
import { PageHeader } from '@/components/AppShell'
import { Button } from '@/components/ui/button'
import { Field, Input } from '@/components/ui/input'
import { Badge, ErrorText, Panel } from '@/components/ui/misc'
import { api, type Role } from '@/lib/api'
import { useSession } from '@/lib/session'

export function SettingsPage() {
  const { workspace, user } = useSession()
  const qc = useQueryClient()
  const canManage = workspace.role === 'owner' || workspace.role === 'admin'
  const [wsName, setWsName] = useState(workspace.name)
  const [invite, setInvite] = useState({ email: '', role: 'member' as Role })
  const [newUser, setNewUser] = useState({ name: '', email: '', password: '' })

  const members = useQuery({ queryKey: ['members', workspace.id], queryFn: () => api.members(workspace.id) })
  const users = useQuery({ queryKey: ['users'], queryFn: api.users, enabled: user.is_admin })
  const rename = useMutation({ mutationFn: () => api.updateWorkspace(workspace.id, { name: wsName }), onSuccess: () => qc.invalidateQueries({ queryKey: ['workspaces'] }) })
  const add = useMutation({ mutationFn: () => api.addMember(workspace.id, invite), onSuccess: () => { setInvite({ email: '', role: 'member' }); qc.invalidateQueries({ queryKey: ['members'] }) } })
  const setRole = useMutation({ mutationFn: (v: { uid: string; role: Role }) => api.setRole(workspace.id, v.uid, v.role), onSuccess: () => qc.invalidateQueries({ queryKey: ['members'] }) })
  const remove = useMutation({ mutationFn: (uid: string) => api.removeMember(workspace.id, uid), onSuccess: () => qc.invalidateQueries({ queryKey: ['members'] }) })
  const create = useMutation({ mutationFn: () => api.createUser(newUser), onSuccess: () => { setNewUser({ name: '', email: '', password: '' }); qc.invalidateQueries({ queryKey: ['users'] }) } })

  return (
    <>
      <PageHeader title="Settings" crumbs={workspace.name} />
      <div className="max-w-3xl space-y-6 px-8 py-6">
        <SecurityPanel user={user} />
        <TokensPanel />
        <Panel title="Workspace">
          <form className="flex items-end gap-3 p-4" onSubmit={(e) => { e.preventDefault(); rename.mutate() }}>
            <div className="flex-1"><Field label="Name"><Input value={wsName} onChange={(e) => setWsName(e.target.value)} disabled={!canManage} required /></Field></div>
            {canManage && <Button variant="primary" disabled={rename.isPending || wsName === workspace.name}>Rename</Button>}
          </form>
          <div className="px-4 pb-4"><ErrorText error={rename.error} /></div>
        </Panel>

        <Panel title="Members">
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

        {user.is_admin && (
          <Panel title="Server accounts" action={<span className="text-[11px] text-faint">Only admins see this</span>}>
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
        )}
        {user.is_admin && <AuditPanel />}
      </div>
    </>
  )
}
