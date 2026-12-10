import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertCircle, CheckCircle2, FolderInput, Loader2, RotateCcw, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { HubPicker } from '@/components/HubPicker'
import { Button } from '@/components/ui/button'
import { Field, Input, Select } from '@/components/ui/input'
import { Badge, Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, type CachedModel, type HubItem } from '@/lib/api'
import { formatBytes } from '@/lib/utils'

export function formatParams(n?: number | null) {
  if (!n) return '—'
  if (n < 1e6) return n.toLocaleString()
  return n >= 1e9 ? `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)}B` : `${Math.round(n / 1e6)}M`
}

const busy = (m: CachedModel) => m.status === 'queued' || m.status === 'running'

export function useCachedModels() {
  return useQuery({
    queryKey: ['cached-models'], queryFn: api.models,
    refetchInterval: (q) => (q.state.data?.some(busy) ? 2000 : false),
  })
}

function StatusIcon({ m }: { m: CachedModel }) {
  if (busy(m)) return <Loader2 className="size-3.5 animate-spin text-sky" aria-label={m.status} />
  if (m.status === 'failed') return <AlertCircle className="size-3.5 text-bad" aria-label="Failed" />
  return <CheckCircle2 className="size-3.5 text-ok" aria-label="Ready" />
}

/** Add base models: search Hugging Face, type a repo id, or import a folder from ~/.kerniq/models/local. */
export function AddBaseModel() {
  const qc = useQueryClient()
  const [item, setItem] = useState<HubItem | null>(null)
  const [revision, setRevision] = useState('')
  const [folder, setFolder] = useState('')
  const folders = useQuery({ queryKey: ['local-folders'], queryFn: api.localFolders })
  const done = () => { setItem(null); qc.invalidateQueries({ queryKey: ['cached-models'] }) }
  const download = useMutation({ mutationFn: () => api.downloadModel(item!.id, revision), onSuccess: done })
  const local = useMutation({ mutationFn: () => api.importLocalModel(folder), onSuccess: () => { setFolder(''); done() } })
  return (
    <div className="grid gap-5 p-4 lg:grid-cols-2">
      <div className="space-y-3">
        <Field label="From Hugging Face" hint="Search, paste a link, or type an id like Qwen/Qwen2.5-0.5B-Instruct. Gated models need a token in Settings.">
          <HubPicker kind="models" value={item} onChange={setItem} placeholder="Search models" />
        </Field>
        <div className="flex items-end gap-2">
          <Field label="Revision (optional)"><Input value={revision} onChange={(e) => setRevision(e.target.value)} placeholder="main" className="w-40" /></Field>
          <Button variant="primary" disabled={!item || item.source !== 'huggingface' || download.isPending} onClick={() => download.mutate()}>Download</Button>
        </div>
        {item && item.source !== 'huggingface' && <p className="text-xs text-sun">Fine-tuning downloads Hugging Face models. Pick one marked HF.</p>}
        <ErrorText error={download.error} />
      </div>
      <div className="space-y-3">
        <Field label="From this computer" hint={<>Copy a model folder (with config.json) into <code className="font-mono">{folders.data?.host_hint ?? '~/.kerniq/models/local'}</code>, then pick it here.</>}>
          <Select value={folder} onChange={(e) => setFolder(e.target.value)} className="w-full">
            <option value="">{folders.data?.folders.length ? 'Choose a folder' : 'No model folders found yet'}</option>
            {folders.data?.folders.map((f) => <option key={f} value={f}>{f}</option>)}
          </Select>
        </Field>
        <div className="flex gap-2">
          <Button disabled={!folder || local.isPending} onClick={() => local.mutate()}><FolderInput />Import</Button>
          <Button variant="ghost" onClick={() => folders.refetch()}>Refresh list</Button>
        </div>
        <ErrorText error={local.error} />
      </div>
    </div>
  )
}

export function BaseModelList() {
  const qc = useQueryClient()
  const q = useCachedModels()
  const refresh = () => qc.invalidateQueries({ queryKey: ['cached-models'] })
  const retry = useMutation({ mutationFn: api.retryModel, onSuccess: refresh })
  const remove = useMutation({ mutationFn: api.deleteModel, onSuccess: refresh })
  if (q.isSuccess && !q.data.length) return <Empty title="No base models yet">Download one from Hugging Face or import a local folder to start fine-tuning.</Empty>
  return (
    <>
      <ErrorText error={retry.error ?? remove.error} />
      <table className="w-full text-[12px]">
        <thead className="text-left text-faint">
          <tr className="border-b border-line">{['Model', 'Architecture', 'Parameters', 'Context', 'Size', 'Status', ''].map((h) => <th key={h} className="px-4 py-2 font-medium">{h}</th>)}</tr>
        </thead>
        <tbody className="divide-y divide-line">
          {q.data?.map((m) => (
            <tr key={m.id}>
              <td className="px-4 py-2"><span className="font-medium">{m.ref}</span>{m.revision && <span className="ml-1 text-faint">@{m.revision}</span>} <Badge>{m.source === 'huggingface' ? 'HF' : m.source}</Badge></td>
              <td className="px-4 py-2 text-dim">{m.meta.architectures?.join(', ') ?? '—'}</td>
              <td className="tabular px-4 py-2">{formatParams(m.meta.params)}</td>
              <td className="tabular px-4 py-2">{m.meta.context_length?.toLocaleString() ?? '—'}</td>
              <td className="tabular px-4 py-2">{m.size_bytes ? formatBytes(m.size_bytes) : '—'}</td>
              <td className="px-4 py-2"><span className="flex items-center gap-1.5"><StatusIcon m={m} /><span className={m.status === 'failed' ? 'text-bad' : 'text-dim'}>{m.message || m.status}</span></span></td>
              <td className="px-4 py-2 text-right">
                {m.status === 'failed' && <Button size="icon" variant="ghost" aria-label="Retry" onClick={() => retry.mutate(m.id)}><RotateCcw /></Button>}
                {!busy(m) && <Button size="icon" variant="ghost" aria-label="Remove" title={m.source === 'local' ? 'Removes it from the list; your folder stays' : 'Deletes the downloaded files'}
                  onClick={() => { if (confirm(`Remove ${m.ref}?`)) remove.mutate(m.id) }}><Trash2 /></Button>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}

export function BaseModelsPanel() {
  return (
    <div className="space-y-4">
      <Panel title="Add a base model"><AddBaseModel /></Panel>
      <Panel title="Base models on this server"><BaseModelList /></Panel>
    </div>
  )
}
