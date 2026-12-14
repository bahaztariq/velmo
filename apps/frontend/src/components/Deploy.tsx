import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, ChevronDown, Copy, Download, KeyRound, Power, Rocket, Send, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'
import { DeployMonitor } from '@/components/DeployMonitor'
import { Button } from '@/components/ui/button'
import { Input, Textarea } from '@/components/ui/input'
import { Badge, ErrorText, Panel } from '@/components/ui/misc'
import { api, type DeploymentT, type Experiment } from '@/lib/api'
import { cn, timeAgo } from '@/lib/utils'

export function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [done, setDone] = useState(false)
  return (
    <Button type="button" size="sm" variant="ghost" onClick={() => { navigator.clipboard.writeText(text); setDone(true); setTimeout(() => setDone(false), 1500) }}>
      {done ? <Check /> : <Copy />}{done ? 'Copied' : label}
    </Button>
  )
}

function Snippet({ dep }: { dep: DeploymentT }) {
  const [lang, setLang] = useState<'curl' | 'python' | 'javascript'>('curl')
  const q = useQuery({ queryKey: ['snippets', dep.id], queryFn: () => api.snippets(dep.id) })
  if (!q.data) return null
  const code = q.data[lang]
  return (
    <div className="space-y-2">
      <div className="flex items-center gap-1" role="tablist" aria-label="Client language">
        {(['curl', 'python', 'javascript'] as const).map((l) => (
          <button type="button" role="tab" aria-selected={lang === l} key={l} onClick={() => setLang(l)} className={cn('h-6 rounded px-2 text-[11px]', lang === l ? 'bg-hover text-fg' : 'text-dim hover:text-fg')}>{l === 'javascript' ? 'JavaScript' : l === 'python' ? 'Python' : 'curl'}</button>
        ))}
        <span className="ml-auto"><CopyButton text={code} /></span>
      </div>
      <pre className="overflow-auto rounded-md border border-line p-3 font-mono text-[11px] leading-4">{code}</pre>
      <p className="text-[11px] text-faint">Set KERNIQ_URL to this server's address ({window.location.origin}) and KERNIQ_KEY to the deployment's key.</p>
    </div>
  )
}

/** Sends one request to the live endpoint with the key, exactly as a client would. The key stays in this browser tab. */
function TestRequest({ dep, freshKey }: { dep: DeploymentT; freshKey?: string }) {
  const s = useQuery({ queryKey: ['snippets', dep.id], queryFn: () => api.snippets(dep.id) })
  const [key, setKey] = useState(freshKey ?? '')
  const [body, setBody] = useState<string | null>(null)
  const payload = body ?? (s.data ? JSON.stringify(JSON.parse(s.data.payload), null, 2) : '')
  const send = useMutation({ mutationFn: () => api.serve(dep.id, key.trim(), JSON.parse(payload)) })
  return (
    <form className="space-y-2 rounded-md border border-line p-3" onSubmit={(e) => { e.preventDefault(); send.mutate() }}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[12px] font-medium">Send a test request</span>
        <span className="text-[11px] text-faint">Counts as a real request in monitoring.</span>
      </div>
      <div className="grid gap-3 lg:grid-cols-2">
        <div className="space-y-2">
          <label className="block text-[11px] text-dim">API key
            <Input type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value)} placeholder={`${dep.key_prefix}…`} className="mt-1 font-mono" />
          </label>
          <label className="block text-[11px] text-dim">Request body
            <Textarea spellCheck={false} value={payload} onChange={(e) => setBody(e.target.value)} className="mt-1 min-h-28 font-mono text-xs" />
          </label>
          <Button type="submit" size="sm" variant="primary" disabled={!key.trim() || send.isPending || dep.status !== 'active'}><Send />{send.isPending ? 'Sending…' : 'Send'}</Button>
          {dep.status !== 'active' && <p className="text-[11px] text-sun">Start the deployment to test it.</p>}
        </div>
        <div className="min-w-0 space-y-1">
          <p className="text-[11px] text-dim">Response</p>
          <ErrorText error={send.error} />
          <pre className="min-h-28 overflow-auto rounded-md bg-hover/60 p-3 font-mono text-[11px] leading-4">{send.data ? JSON.stringify(send.data, null, 2) : <span className="text-faint">Nothing sent yet.</span>}</pre>
        </div>
      </div>
    </form>
  )
}

function NewKey({ dep }: { dep: DeploymentT }) {
  if (!dep.api_key) return null
  return (
    <div className="space-y-1.5 rounded-md border border-sun/40 bg-sun/5 p-3">
      <p className="text-[12px] font-medium">API key for {dep.name}</p>
      <div className="flex items-center gap-2"><code className="flex-1 truncate font-mono text-[12px]">{dep.api_key}</code><CopyButton text={dep.api_key} /></div>
      <p className="text-[11px] text-sun">Copy it now. Only a fingerprint is stored, so it can't be shown again; make a new key if it's lost.</p>
    </div>
  )
}

/** One endpoint: status, URL, actions, and (expanded) monitoring, client code and a live test. */
export function DeploymentCard({ dep, run, fresh, onFresh, defaultOpen = false }: { dep: DeploymentT; run?: Experiment; fresh?: DeploymentT | null; onFresh: (d: DeploymentT) => void; defaultOpen?: boolean }) {
  const qc = useQueryClient()
  const [open, setOpen] = useState(defaultOpen)
  const refresh = () => qc.invalidateQueries({ queryKey: ['deployments', dep.project_id] })
  const toggle = useMutation({ mutationFn: () => api.setDeploymentStatus(dep.id, dep.status === 'active' ? 'stopped' : 'active'), onSuccess: refresh })
  const rotate = useMutation({ mutationFn: () => api.rotateKey(dep.id), onSuccess: (d) => { onFresh(d); refresh() } })
  const remove = useMutation({ mutationFn: () => api.deleteDeployment(dep.id), onSuccess: refresh })
  const url = `${window.location.origin}/api/serve/${dep.id}/predict`
  const key = fresh?.id === dep.id ? fresh : null
  return (
    <section className="rounded-2xl border border-line bg-panel">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 px-4 py-3">
        <button type="button" onClick={() => setOpen(!open)} aria-expanded={open} className="flex min-w-0 items-center gap-2 rounded text-left outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring">
          <ChevronDown className={cn('size-4 shrink-0 text-dim transition-transform motion-reduce:transition-none', !open && '-rotate-90')} aria-hidden />
          <span className="truncate text-[13px] font-medium">{dep.name}</span>
        </button>
        <Badge color={dep.status === 'active' ? 'var(--color-ok)' : undefined}>{dep.status === 'active' ? 'Live' : 'Stopped'}</Badge>
        {run && <Link to={`/experiments/${run.id}`} className="truncate text-[12px] text-dim hover:text-fg hover:underline">from {run.name}</Link>}
        <span className="text-[12px] text-faint">{dep.requests.toLocaleString()} requests{dep.last_used_at ? `, last ${timeAgo(dep.last_used_at)}` : ''}</span>
        <span className="ml-auto flex flex-wrap gap-1">
          <Button size="sm" variant="ghost" type="button" onClick={() => toggle.mutate()}><Power />{dep.status === 'active' ? 'Stop' : 'Start'}</Button>
          <Button size="sm" variant="ghost" type="button" onClick={() => { if (confirm('Make a new key? The old key stops working right away.')) rotate.mutate() }}><KeyRound />New key</Button>
          <a href={api.bundleUrl(dep.id)} className="inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-[12px] text-dim hover:bg-hover hover:text-fg"><Download className="size-3.5" />Server bundle</a>
          <Button size="icon" variant="ghost" type="button" aria-label={`Delete ${dep.name}`} onClick={() => { if (confirm(`Delete ${dep.name}? Its endpoint stops working.`)) remove.mutate() }}><Trash2 /></Button>
        </span>
      </div>
      <div className="flex items-center gap-2 border-t border-line px-4 py-2">
        <span className="shrink-0 rounded bg-hover px-1.5 py-0.5 font-mono text-[11px] text-dim">POST</span>
        <code className="min-w-0 flex-1 truncate font-mono text-[12px]" title={url}>{url}</code>
        <CopyButton text={url} label="Copy URL" />
      </div>
      <ErrorText error={toggle.error ?? rotate.error ?? remove.error} />
      {key && <div className="px-4 pb-3"><NewKey dep={key} /></div>}
      {open && (
        <div className="space-y-3 border-t border-line p-4">
          <TestRequest dep={dep} freshKey={key?.api_key} />
          <Snippet dep={dep} />
          <DeployMonitor dep={dep} />
        </div>
      )}
    </section>
  )
}

export function DeployPanel({ exp }: { exp: Experiment }) {
  const qc = useQueryClient()
  const [name, setName] = useState('')
  const [fresh, setFresh] = useState<DeploymentT | null>(null)
  const list = useQuery({ queryKey: ['deployments', exp.project_id], queryFn: () => api.deployments(exp.project_id) })
  const mine = list.data?.filter((d) => d.experiment_id === exp.id) ?? []
  const create = useMutation({ mutationFn: () => api.deploy(exp.id, name || exp.name), onSuccess: (d) => { setFresh(d); setName(''); qc.invalidateQueries({ queryKey: ['deployments', exp.project_id] }) } })
  return (
    <Panel title="Deploy as an API" action={<Link to={`/projects/${exp.project_id}/deploy`} className="text-[12px] text-accent hover:underline">All endpoints in this project</Link>}>
      <div className="space-y-4 p-4">
        <p className="text-xs text-dim">Each deployment gets a REST endpoint and its own API key. Requests are answered by the engine worker that trained the model. Download the server bundle to run it on another machine with Docker.</p>
        <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); create.mutate() }}>
          <Input value={name} onChange={(e) => setName(e.target.value)} placeholder={exp.name} className="max-w-64" aria-label="Endpoint name" />
          <Button variant="primary" disabled={create.isPending}><Rocket />Deploy</Button>
        </form>
        <ErrorText error={create.error} />
        {mine.map((d) => <DeploymentCard key={d.id} dep={d} run={exp} fresh={fresh} onFresh={setFresh} defaultOpen={mine.length === 1} />)}
      </div>
    </Panel>
  )
}
