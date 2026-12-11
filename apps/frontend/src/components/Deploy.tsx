import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, Copy, Download, KeyRound, Power, Rocket, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { DeployMonitor } from '@/components/DeployMonitor'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Badge, ErrorText, Panel } from '@/components/ui/misc'
import { api, type DeploymentT, type Experiment } from '@/lib/api'
import { cn, timeAgo } from '@/lib/utils'

function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [done, setDone] = useState(false)
  return (
    <Button size="sm" variant="ghost" onClick={() => { navigator.clipboard.writeText(text); setDone(true); setTimeout(() => setDone(false), 1500) }}>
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
      <div className="flex items-center gap-1">
        {(['curl', 'python', 'javascript'] as const).map((l) => (
          <button key={l} onClick={() => setLang(l)} className={cn('h-6 rounded px-2 text-[11px]', lang === l ? 'bg-hover text-fg' : 'text-dim hover:text-fg')}>{l === 'javascript' ? 'JavaScript' : l === 'python' ? 'Python' : 'curl'}</button>
        ))}
        <span className="ml-auto"><CopyButton text={code} /></span>
      </div>
      <pre className="overflow-auto rounded-md border border-line p-3 font-mono text-[11px] leading-4">{code}</pre>
      <p className="text-[11px] text-faint">Set KERNIQ_URL to this server's address (for example {window.location.origin}) and KERNIQ_KEY to the deployment's key.</p>
    </div>
  )
}

export function DeployPanel({ exp }: { exp: Experiment }) {
  const qc = useQueryClient()
  const [name, setName] = useState('')
  const [fresh, setFresh] = useState<DeploymentT | null>(null)
  const list = useQuery({ queryKey: ['deployments', exp.project_id], queryFn: () => api.deployments(exp.project_id) })
  const mine = list.data?.filter((d) => d.experiment_id === exp.id) ?? []
  const refresh = () => qc.invalidateQueries({ queryKey: ['deployments', exp.project_id] })
  const create = useMutation({ mutationFn: () => api.deploy(exp.id, name || exp.name), onSuccess: (d) => { setFresh(d); setName(''); refresh() } })
  const toggle = useMutation({ mutationFn: (d: DeploymentT) => api.setDeploymentStatus(d.id, d.status === 'active' ? 'stopped' : 'active'), onSuccess: refresh })
  const rotate = useMutation({ mutationFn: (d: DeploymentT) => api.rotateKey(d.id), onSuccess: (d) => { setFresh(d); refresh() } })
  const remove = useMutation({ mutationFn: (d: DeploymentT) => api.deleteDeployment(d.id), onSuccess: refresh })
  return (
    <Panel title="Deploy as an API">
      <div className="space-y-4 p-4">
        <p className="text-xs text-dim">Each deployment gets a REST endpoint and its own API key. Requests are answered by the engine worker that trained the model. Download the server bundle to run it on another machine with Docker.</p>
        <div className="flex gap-2">
          <Input value={name} onChange={(e) => setName(e.target.value)} placeholder={exp.name} className="max-w-64" />
          <Button variant="primary" onClick={() => create.mutate()} disabled={create.isPending}><Rocket />Deploy</Button>
        </div>
        {fresh?.api_key && (
          <div className="space-y-1.5 rounded-md border border-line p-3">
            <p className="text-[12px] font-medium">API key for {fresh.name}</p>
            <div className="flex items-center gap-2"><code className="flex-1 truncate font-mono text-[12px]">{fresh.api_key}</code><CopyButton text={fresh.api_key} /></div>
            <p className="text-[11px] text-sun">Copy it now. Only a fingerprint is stored, so it can't be shown again; rotate it if it's lost.</p>
          </div>
        )}
        <ErrorText error={create.error ?? toggle.error ?? rotate.error ?? remove.error} />
        {mine.map((d) => (
          <div key={d.id} className="space-y-3 border-t border-line pt-4">
            <div className="flex flex-wrap items-center gap-2 text-[12px]">
              <span className="font-medium">{d.name}</span>
              <Badge color={d.status === 'active' ? 'var(--color-ok)' : undefined}>{d.status}</Badge>
              <span className="text-faint">key {d.key_prefix}…</span>
              <span className="text-faint">{d.requests.toLocaleString()} requests{d.last_used_at ? `, last ${timeAgo(d.last_used_at)}` : ''}</span>
              <span className="ml-auto flex gap-1">
                <Button size="sm" variant="ghost" onClick={() => toggle.mutate(d)}><Power />{d.status === 'active' ? 'Stop' : 'Start'}</Button>
                <Button size="sm" variant="ghost" onClick={() => { if (confirm('Make a new key? The old key stops working right away.')) rotate.mutate(d) }}><KeyRound />New key</Button>
                <a href={api.bundleUrl(d.id)} className="inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-[12px] text-dim hover:bg-hover hover:text-fg"><Download className="size-3.5" />Server bundle</a>
                <Button size="icon" variant="ghost" aria-label="Delete deployment" onClick={() => { if (confirm(`Delete ${d.name}? Its endpoint stops working.`)) remove.mutate(d) }}><Trash2 /></Button>
              </span>
            </div>
            <DeployMonitor dep={d} />
            <Snippet dep={d} />
          </div>
        ))}
      </div>
    </Panel>
  )
}
