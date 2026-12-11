import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Copy, KeyRound, ShieldCheck, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Button } from '@/components/ui/button'
import { Field, Input, Select } from '@/components/ui/input'
import { Badge, ErrorText, Panel } from '@/components/ui/misc'
import { api, type User } from '@/lib/api'
import { timeAgo } from '@/lib/utils'

function CopyBox({ value, label }: { value: string; label: string }) {
  const [done, setDone] = useState(false)
  return (
    <div className="flex items-center gap-2 rounded-md border border-line bg-canvas px-3 py-2">
      <code className="min-w-0 flex-1 break-all font-mono text-[12px]">{value}</code>
      <Button size="icon" variant="ghost" type="button" aria-label={`Copy ${label}`}
        onClick={() => navigator.clipboard.writeText(value).then(() => { setDone(true); setTimeout(() => setDone(false), 1500) })}>
        {done ? <span className="text-[11px] text-ok">Copied</span> : <Copy />}
      </Button>
    </div>
  )
}

/** Password and two-factor sign-in for the signed-in person. */
export function SecurityPanel({ user }: { user: User }) {
  const qc = useQueryClient()
  const [pw, setPw] = useState({ current_password: '', new_password: '' })
  const change = useMutation({ mutationFn: () => api.changePassword(pw), onSuccess: () => setPw({ current_password: '', new_password: '' }) })
  const setup = useMutation({ mutationFn: api.setupTwoFactor })
  const [code, setCode] = useState('')
  const enable = useMutation({ mutationFn: () => api.enableTwoFactor(code), onSuccess: () => { setCode(''); qc.invalidateQueries({ queryKey: ['me'] }) } })
  const [offPw, setOffPw] = useState('')
  const disable = useMutation({ mutationFn: () => api.disableTwoFactor(offPw), onSuccess: () => { setOffPw(''); setup.reset(); enable.reset(); qc.invalidateQueries({ queryKey: ['me'] }) } })
  return (
    <Panel title="Your sign-in" action={user.totp_enabled ? <Badge><ShieldCheck className="mr-1 inline size-3" />Two-factor on</Badge> : undefined}>
      <form className="grid items-end gap-2 p-4 md:grid-cols-[1fr_1fr_auto]" onSubmit={(e) => { e.preventDefault(); change.mutate() }}>
        <Field label="Current password"><Input type="password" autoComplete="current-password" value={pw.current_password} onChange={(e) => setPw({ ...pw, current_password: e.target.value })} required /></Field>
        <Field label="New password"><Input type="password" autoComplete="new-password" minLength={8} value={pw.new_password} onChange={(e) => setPw({ ...pw, new_password: e.target.value })} required /></Field>
        <Button disabled={change.isPending}>Change password</Button>
      </form>
      <div className="px-4 pb-3">
        <ErrorText error={change.error} />
        {change.isSuccess && <p className="text-xs text-ok">Password changed. Your other sessions are signed out.</p>}
      </div>
      <div className="space-y-3 border-t border-line p-4">
        <p className="text-[13px] font-medium">Two-factor sign-in</p>
        {enable.data ? (
          <div className="space-y-2">
            <p className="text-xs text-dim">Two-factor sign-in is on. Save these recovery codes somewhere safe. Each works once if you lose your phone, and they are not shown again.</p>
            <CopyBox label="recovery codes" value={enable.data.recovery_codes.join('  ')} />
          </div>
        ) : user.totp_enabled ? (
          <form className="flex flex-wrap items-end gap-2" onSubmit={(e) => { e.preventDefault(); disable.mutate() }}>
            <p className="w-full text-xs text-dim">Sign-in asks for a code from your authenticator app. To turn it off, confirm your password.</p>
            <div className="w-64"><Field label="Password"><Input type="password" value={offPw} onChange={(e) => setOffPw(e.target.value)} required /></Field></div>
            <Button variant="danger" disabled={disable.isPending}>Turn off</Button>
          </form>
        ) : setup.data ? (
          <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); enable.mutate() }}>
            <p className="text-xs text-dim">In your authenticator app (1Password, Google Authenticator, Authy…), add an account with this key, or paste the link if the app takes one. Then type the 6-digit code it shows.</p>
            <CopyBox label="key" value={setup.data.secret} />
            <CopyBox label="setup link" value={setup.data.uri} />
            <div className="flex items-end gap-2">
              <div className="w-40"><Field label="Code"><Input inputMode="numeric" autoComplete="one-time-code" value={code} onChange={(e) => setCode(e.target.value)} required /></Field></div>
              <Button variant="primary" disabled={enable.isPending}>Turn on</Button>
            </div>
          </form>
        ) : (
          <div className="flex items-center justify-between gap-3">
            <p className="text-xs text-dim">Ask for a code from an authenticator app as well as your password.</p>
            <Button onClick={() => setup.mutate()} disabled={setup.isPending}><ShieldCheck />Set up</Button>
          </div>
        )}
        <ErrorText error={setup.error ?? enable.error ?? disable.error} />
      </div>
    </Panel>
  )
}

/** Personal tokens for scripts and notebooks that call the REST API. */
export function TokensPanel() {
  const qc = useQueryClient()
  const tokens = useQuery({ queryKey: ['tokens'], queryFn: api.tokens })
  const [name, setName] = useState('')
  const [days, setDays] = useState('90')
  const create = useMutation({ mutationFn: () => api.createToken({ name, expires_days: days ? +days : null }), onSuccess: () => { setName(''); qc.invalidateQueries({ queryKey: ['tokens'] }) } })
  const del = useMutation({ mutationFn: api.deleteToken, onSuccess: () => qc.invalidateQueries({ queryKey: ['tokens'] }) })
  return (
    <Panel title="API tokens" action={<KeyRound className="size-3.5 text-faint" />}>
      <p className="px-4 pt-3 text-xs text-dim">A token lets a script use the REST API as you, with your access. Send it as <code className="font-mono">Authorization: Bearer kq_…</code>. API docs are at <a className="text-accent hover:underline" href="/api/docs">/api/docs</a>.</p>
      {create.data?.token && (
        <div className="space-y-1 px-4 pt-3">
          <p className="text-xs text-dim">Copy “{create.data.name}” now. It is not shown again.</p>
          <CopyBox label="token" value={create.data.token} />
        </div>
      )}
      <ul className="mt-2 divide-y divide-line">
        {tokens.data?.map((t) => (
          <li key={t.id} className="flex items-center gap-3 px-4 py-2 text-[13px]">
            <span className="min-w-0 flex-1">{t.name} <code className="ml-1 font-mono text-[11px] text-faint">{t.prefix}…</code></span>
            <span className="text-[11px] text-faint">{t.last_used_at ? `used ${timeAgo(t.last_used_at)}` : 'never used'}</span>
            <span className="text-[11px] text-faint">{t.expires_at ? `expires ${new Date(t.expires_at).toLocaleDateString()}` : 'no expiry'}</span>
            <Button size="icon" variant="ghost" aria-label={`Delete ${t.name}`} onClick={() => del.mutate(t.id)}><Trash2 /></Button>
          </li>
        ))}
        {tokens.data?.length === 0 && <li className="px-4 py-2 text-xs text-faint">No tokens yet.</li>}
      </ul>
      <form className="flex flex-wrap items-end gap-2 border-t border-line p-4" onSubmit={(e) => { e.preventDefault(); create.mutate() }}>
        <div className="min-w-48 flex-1"><Field label="Name"><Input placeholder="Training notebook" value={name} onChange={(e) => setName(e.target.value)} required maxLength={120} /></Field></div>
        <Field label="Expires">
          <Select value={days} onChange={(e) => setDays(e.target.value)}><option value="30">In 30 days</option><option value="90">In 90 days</option><option value="365">In a year</option><option value="">Never</option></Select>
        </Field>
        <Button variant="primary" disabled={create.isPending}>Create token</Button>
      </form>
      <div className="px-4 pb-3"><ErrorText error={create.error ?? del.error} /></div>
    </Panel>
  )
}

/** For admins: reset links and two-factor resets for other accounts. */
export function AccountActions({ u }: { u: User }) {
  const link = useMutation({ mutationFn: () => api.resetLink(u.id) })
  const off = useMutation({ mutationFn: () => api.resetTwoFactor(u.id) })
  return (
    <div className="flex flex-col items-end gap-1">
      <div className="flex gap-1">
        <Button size="sm" variant="ghost" onClick={() => link.mutate()} disabled={link.isPending}>Reset link</Button>
        {u.totp_enabled && !off.isSuccess && <Button size="sm" variant="ghost" onClick={() => off.mutate()} disabled={off.isPending}>Turn off two-factor</Button>}
      </div>
      {link.data && <div className="w-96"><CopyBox label="reset link" value={link.data.link} /><p className="mt-1 text-[11px] text-faint">Works once, for {link.data.expires_hours} hours. Send it to {u.name} yourself.</p></div>}
      {off.isSuccess && <p className="text-[11px] text-faint">Two-factor is off for {u.name}.</p>}
      <ErrorText error={link.error ?? off.error} />
    </div>
  )
}

/** For admins: who changed what, newest first. */
export function AuditPanel() {
  const [actor, setActor] = useState('')
  const [action, setAction] = useState('')
  const q = useInfiniteQuery({
    queryKey: ['audit', actor, action],
    queryFn: ({ pageParam }) => api.audit({ before: pageParam, actor, action }),
    initialPageParam: undefined as string | undefined,
    getNextPageParam: (last) => (last.length === 100 ? last.at(-1)!.created_at : undefined),
  })
  const rows = q.data?.pages.flat() ?? []
  return (
    <Panel title="Audit log" action={<span className="text-[11px] text-faint">Changes and sign-ins on this server</span>}>
      <div className="flex flex-wrap gap-2 p-4 pb-2">
        <Input className="w-56" placeholder="Filter by email" value={actor} onChange={(e) => setActor(e.target.value)} aria-label="Filter by email" />
        <Input className="w-56" placeholder="Filter by action, e.g. login" value={action} onChange={(e) => setAction(e.target.value)} aria-label="Filter by action" />
      </div>
      <div className="max-h-[480px] overflow-auto">
        <table className="w-full text-[12px]">
          <thead className="sticky top-0 bg-panel text-left text-faint"><tr>{['When', 'Who', 'What', 'Result', 'From'].map((h) => <th key={h} className="px-4 py-2 font-medium">{h}</th>)}</tr></thead>
          <tbody className="divide-y divide-line">
            {rows.map((e) => (
              <tr key={e.id}>
                <td className="whitespace-nowrap px-4 py-1.5 text-dim" title={new Date(e.created_at).toLocaleString()}>{timeAgo(e.created_at)}</td>
                <td className="px-4 py-1.5">{e.actor || '—'}{e.via === 'token' && <Badge className="ml-1">token</Badge>}</td>
                <td className="px-4 py-1.5 font-mono text-[11px]" title={e.path}>{e.action}</td>
                <td className={`tabular px-4 py-1.5 ${e.status >= 400 ? 'text-bad' : 'text-dim'}`}>{e.status}</td>
                <td className="px-4 py-1.5 text-faint">{e.ip}</td>
              </tr>
            ))}
            {!q.isLoading && rows.length === 0 && <tr><td colSpan={5} className="px-4 py-3 text-faint">Nothing matches.</td></tr>}
          </tbody>
        </table>
      </div>
      {q.hasNextPage && <div className="border-t border-line p-3"><Button size="sm" onClick={() => q.fetchNextPage()} disabled={q.isFetchingNextPage}>Show older</Button></div>}
      <div className="px-4 pb-3"><ErrorText error={q.error} /></div>
    </Panel>
  )
}
