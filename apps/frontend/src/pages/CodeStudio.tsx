import { python } from '@codemirror/lang-python'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import CodeMirror from '@uiw/react-codemirror'
import { FileCode2, Play, Plus, Save, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { StatusPill } from '@/components/RunStatus'
import { ScriptOutput } from '@/components/ScriptOutput'
import { Button } from '@/components/ui/button'
import { Field, Input, Select } from '@/components/ui/input'
import { Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, type Script } from '@/lib/api'
import { useSession } from '@/lib/session'
import { cn, timeAgo } from '@/lib/utils'

function useDark() {
  return typeof document !== 'undefined' && document.documentElement.classList.contains('dark')
}

function Editor({ script, projectId }: { script: Script; projectId: string }) {
  const qc = useQueryClient()
  const [draft, setDraft] = useState(script)
  const [runId, setRunId] = useState<string | null>(null)
  const cat = useQuery({ queryKey: ['code-catalog'], queryFn: api.codeCatalog })
  const datasets = useQuery({ queryKey: ['datasets', projectId], queryFn: () => api.datasets(projectId) })
  const workers = useQuery({ queryKey: ['workers'], queryFn: api.workers, refetchInterval: 15000 })
  const runs = useQuery({ queryKey: ['script-runs', script.id], queryFn: () => api.scriptRuns(script.id), refetchInterval: 4000 })
  const dirty = JSON.stringify(draft) !== JSON.stringify(script)
  const save = useMutation({
    mutationFn: () => api.updateScript(script.id, draft),
    onSuccess: (s) => { qc.setQueryData(['scripts', projectId], (old: Script[] | undefined) => old?.map((x) => (x.id === s.id ? s : x))); setDraft(s) },
  })
  const run = useMutation({
    mutationFn: async () => { if (dirty) await save.mutateAsync(); return api.runScript(script.id) },
    onSuccess: (e) => { setRunId(e.id); qc.invalidateQueries({ queryKey: ['script-runs', script.id] }) },
  })
  const remove = useMutation({ mutationFn: () => api.deleteScript(script.id), onSuccess: () => qc.invalidateQueries({ queryKey: ['scripts', projectId] }) })
  const env = cat.data?.environments[draft.environment]
  const online = workers.data?.reachable && Object.values(workers.data.workers).some((qs) => env && qs.includes(env.queue))
  const shown = runId ?? runs.data?.[0]?.id ?? null
  const set = <K extends keyof Script>(k: K, v: Script[K]) => setDraft((d) => ({ ...d, [k]: v }))
  return (
    <div className="min-w-0 space-y-4">
      <Panel>
        <div className="flex flex-wrap items-end gap-3 border-b border-line p-3">
          <Field label="Name"><Input value={draft.name} onChange={(e) => set('name', e.target.value)} className="w-56" /></Field>
          <Field label="Environment">
            <Select value={draft.environment} onChange={(e) => set('environment', e.target.value)} className="w-40">
              {Object.keys(cat.data?.environments ?? {}).map((k) => <option key={k} value={k}>{k}</option>)}
            </Select>
          </Field>
          <Field label="Time limit (s)"><Input type="number" value={draft.timeout_s} onChange={(e) => set('timeout_s', Number(e.target.value))} className="w-24" /></Field>
          <Field label="Memory limit (GB)"><Input type="number" step={0.5} value={draft.memory_gb} onChange={(e) => set('memory_gb', Number(e.target.value))} className="w-24" /></Field>
          <div className="ml-auto flex gap-2">
            <Button variant="ghost" size="icon" aria-label="Delete script" onClick={() => { if (confirm(`Delete ${script.name}? Its past runs stay.`)) remove.mutate() }}><Trash2 /></Button>
            <Button onClick={() => save.mutate()} disabled={!dirty || save.isPending}><Save />{dirty ? 'Save' : 'Saved'}</Button>
            <Button variant="primary" onClick={() => run.mutate()} disabled={run.isPending}><Play />Run</Button>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-line px-3 py-2 text-[12px]">
          <span className="text-dim">Datasets</span>
          {datasets.data?.length ? datasets.data.map((d) => (
            <label key={d.id} className="flex items-center gap-1.5">
              <input type="checkbox" checked={draft.dataset_ids.includes(d.id)}
                onChange={(e) => set('dataset_ids', e.target.checked ? [...draft.dataset_ids, d.id] : draft.dataset_ids.filter((x) => x !== d.id))} />
              {d.name}
            </label>
          )) : <span className="text-faint">None in this project</span>}
        </div>
        <div className="flex flex-wrap items-center gap-2 border-b border-line px-3 py-2 text-[12px]">
          <label htmlFor={`pk-${script.id}`} className="text-dim">Extra packages</label>
          <PackagesInput id={`pk-${script.id}`} value={draft.packages ?? []} onChange={(v) => set('packages', v)} />
          <span className="text-faint">Separate with spaces. Prebuilt wheels from PyPI, installed before the run and cached for the next one.</span>
        </div>
        <CodeMirror value={draft.code} onChange={(v) => set('code', v)} extensions={[python()]} theme={useDark() ? 'dark' : 'light'}
          minHeight="380px" maxHeight="560px" basicSetup={{ tabSize: 4 }} className="text-[13px]" />
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line px-3 py-2 text-[11px] text-faint">
          <span>{env?.label}</span>
          <span className={online ? 'text-ok' : 'text-sun'}>{workers.data ? (online ? `${draft.environment} worker online` : `No ${draft.environment} worker online; runs wait in the queue`) : ''}</span>
        </div>
        <div className="px-3 pb-3"><ErrorText error={save.error ?? run.error ?? remove.error} /></div>
      </Panel>
      {shown && <ScriptOutput runId={shown} />}
      {!!runs.data?.length && (
        <Panel title="Runs">
          <ul className="divide-y divide-line">
            {runs.data.map((r) => (
              <li key={r.id} className={cn('flex items-center gap-3 px-4 py-2 text-[12px]', r.id === shown && 'bg-hover')}>
                <button className="flex-1 text-left hover:underline" onClick={() => setRunId(r.id)}>{timeAgo(r.created_at)}</button>
                <span className="text-dim">{r.algorithm}</span>
                {r.metrics?.duration_s != null && <span className="tabular text-dim">{r.metrics.duration_s}s</span>}
                <StatusPill status={r.status} />
                <Link to={`/experiments/${r.id}`} className="text-dim hover:text-fg">Details</Link>
              </li>
            ))}
          </ul>
        </Panel>
      )}
    </div>
  )
}

export function CodeStudioPage() {
  const { workspace } = useSession()
  const qc = useQueryClient()
  const [params, setParams] = useSearchParams()
  const projects = useQuery({ queryKey: ['projects', workspace.id, false], queryFn: () => api.projects(workspace.id) })
  const projectId = params.get('project') ?? projects.data?.[0]?.id ?? ''
  const scripts = useQuery({ queryKey: ['scripts', projectId], queryFn: () => api.scripts(projectId), enabled: !!projectId })
  const cat = useQuery({ queryKey: ['code-catalog'], queryFn: api.codeCatalog })
  const [template, setTemplate] = useState('explore')
  const selected = scripts.data?.find((s) => s.id === params.get('script')) ?? scripts.data?.[0]
  const create = useMutation({
    mutationFn: () => {
      const t = cat.data!.templates[template]
      return api.createScript(projectId, { name: t.label, code: t.code, environment: t.environment, dataset_ids: [] })
    },
    onSuccess: (s) => { qc.invalidateQueries({ queryKey: ['scripts', projectId] }); setParams({ project: projectId, script: s.id }) },
  })
  return (
    <>
      <PageHeader title="Code Studio" />
      <div className="grid gap-4 px-8 py-6 lg:grid-cols-[260px_1fr]">
        <div className="space-y-4">
          <Field label="Project">
            <Select value={projectId} onChange={(e) => setParams({ project: e.target.value })} className="w-full">
              {projects.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </Select>
          </Field>
          <Panel title="Scripts">
            <ul className="divide-y divide-line">
              {scripts.data?.map((s) => (
                <li key={s.id}>
                  <button onClick={() => setParams({ project: projectId, script: s.id })}
                    className={cn('flex w-full items-center gap-2 px-4 py-2 text-left text-[12px] hover:bg-hover', s.id === selected?.id && 'bg-hover font-medium')}>
                    <FileCode2 className="size-3.5 shrink-0 text-faint" /><span className="flex-1 truncate">{s.name}</span><span className="text-[10px] text-faint">{s.environment}</span>
                  </button>
                </li>
              ))}
            </ul>
            <div className="space-y-2 border-t border-line p-3">
              <Select value={template} onChange={(e) => setTemplate(e.target.value)} className="w-full" aria-label="Template">
                {Object.entries(cat.data?.templates ?? {}).map(([k, t]) => <option key={k} value={k}>{t.label}</option>)}
              </Select>
              <Button className="w-full" onClick={() => create.mutate()} disabled={!projectId || !cat.data || create.isPending}><Plus />New script</Button>
              <ErrorText error={create.error} />
            </div>
          </Panel>
          <p className="text-[11px] leading-4 text-faint">
            Scripts run on an engine worker, never on the web server, with their own time and memory limits and without the server's passwords.
            In a script, <code className="font-mono">import kerniq</code> gives you <code className="font-mono">load_dataset()</code>, <code className="font-mono">log_metric()</code> and <code className="font-mono">output_path()</code>.
          </p>
        </div>
        {selected ? <Editor key={selected.id} script={selected} projectId={projectId} />
          : <Panel><Empty icon={<FileCode2 />} title={projectId ? 'No scripts in this project yet' : 'Create a project first'}>Pick a template on the left and choose New script.</Empty></Panel>}
      </div>
    </>
  )
}

/** Requirements separated by spaces or new lines; keeps what is typed while it is being typed. */
function PackagesInput({ id, value, onChange }: { id: string; value: string[]; onChange: (v: string[]) => void }) {
  const [text, setText] = useState(value.join(' '))
  useEffect(() => { if (text.split(/\s+/).filter(Boolean).join(' ') !== value.join(' ')) setText(value.join(' ')) }, [value.join(' ')]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <Input id={id} className="h-7 min-w-64 flex-1 font-mono text-[12px]" placeholder="tabulate==0.9.0 scikit-image>=0.24,<0.26" value={text}
      onChange={(e) => { setText(e.target.value); onChange(e.target.value.split(/\s+/).filter(Boolean)) }} />
  )
}
